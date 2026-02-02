import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, to_edge_index, to_undirected
from torch_sparse import SparseTensor


def pyg_random_walk(seeds, graph, length, restart_prob=0.8):
    edge_index = graph.edge_index
    node_num = graph.y.shape[0]
    start_nodes = seeds
    graph_num = start_nodes.shape[0]

    value = torch.arange(edge_index.size(1))

    if type(edge_index) == SparseTensor:
        adj_t = edge_index
    else:
        adj_t = SparseTensor(
            row=edge_index[0],
            col=edge_index[1],
            value=value,
            sparse_sizes=(node_num, node_num),
        ).t()

    current_nodes = start_nodes.clone()

    history = start_nodes.clone().unsqueeze(0)
    signs = torch.ones(graph_num, dtype=torch.bool).unsqueeze(0)
    for _ in range(length):
        seed = torch.rand([graph_num])
        nei = adj_t.sample(1, current_nodes).squeeze(1)  # Only squeeze dim=1, keep dim=0
        sign = seed < restart_prob
        nei[sign] = start_nodes[sign]
        history = torch.cat((history, nei.unsqueeze(0)), dim=0)
        signs = torch.cat((signs, sign.unsqueeze(0)), dim=0)
        current_nodes = nei
    history = history.T
    signs = signs.T


    node_list = []
    edge_list = []
    for i in range(graph_num):
        path = history[i]
        sign = signs[i]
        node_idx = path.unique()
        node_list.append(node_idx)

        sources = path[:-1].numpy().tolist()
        targets = path[1:].numpy().tolist()
        sub_edges = torch.IntTensor([sources, targets]).long()
        sub_edges = sub_edges.T[~sign[1:]].T
        if sub_edges.shape[1] != 0:
            sub_edges = to_undirected(sub_edges)
        edge_list.append(sub_edges)
    return node_list, edge_list


def ego_graphs_sampler(node_idx, data, hop=2, sparse=False):
    ego_graphs = []
    if sparse:
        edge_index, _ = to_edge_index(data.edge_index)
    else:
        edge_index = data.edge_index
    for idx in node_idx.numpy().tolist():
        subset, sub_edge_index, mapping, _ = k_hop_subgraph(
            [idx], hop, edge_index, relabel_nodes=False
        )
        sub_x = data.x[subset]

        g = Data(
            x=sub_x,
            edge_index=sub_edge_index,
            root_n_index=mapping,
            y=data.y[idx],
            original_idx=subset,
        )
        g["center_idx"] = idx
        g["neig_idx"] = subset
        ego_graphs.append(g)
    return ego_graphs
