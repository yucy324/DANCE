import torch
import json
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T


def parse_target_data(name, data, sub_graph_path):
    transform = T.AddRandomWalkPE(walk_length=32, attr_name='pe')
    json_data = []
    with open(f'./target_data/{name}.json', 'r') as fcc_file:
        fcc_data = json.load(fcc_file)
        json_data = fcc_data

    collected_graph_data = []
    for id, jd in enumerate(json_data):
        if id % 100 == 0:
            print(f'id/procesed: {id}/{len(json_data)}')
        assert id == jd['id']
        edges = torch.tensor(jd['graph'])
        if edges.shape[1] == 0:
            edges = torch.tensor([[id], [id]])
        node_idx = torch.unique(edges)
        node_idx_map = {j: i for i, j in enumerate(node_idx.numpy().tolist())}
        sources_idx = list(map(node_idx_map.get, edges[0].numpy().tolist()))
        target_idx = list(map(node_idx_map.get, edges[1].numpy().tolist()))
        edge_index = torch.IntTensor([sources_idx, target_idx]).long()
        graph = Data(
            edge_index=edge_index,
            x=data.x[node_idx],
            y=data.y[jd['id']],
            root_n_index=node_idx_map[jd['id']],
            node_id=torch.tensor([jd['id']], dtype=torch.long)
        )
        graph = transform(graph)
        collected_graph_data.append(graph)

    torch.save(collected_graph_data, sub_graph_path)
    return collected_graph_data


def split_dataloader(data, graphs, batch_size):
    train_idx = data.train_mask.nonzero().squeeze()
    val_idx = data.val_mask.nonzero().squeeze()
    test_idx = data.test_mask.nonzero().squeeze()
    train_dataset = [graphs[idx] for idx in train_idx]
    val_dataset = [graphs[idx] for idx in val_idx]
    test_dataset = [graphs[idx] for idx in test_idx]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, val_loader, test_loader

