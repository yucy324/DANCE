import numpy as np
import torch
import random
from torch_geometric.utils import to_undirected
from pathlib import Path


def get_raw_text_cora(use_text=False, seed=0):
    """Load cora dataset from processed_data/cora.pt with train/val/test split."""
    root = Path(__file__).resolve().parents[2]
    path = root / "processed_data" / "cora.pt"
    if path.exists():
        data = torch.load(path, map_location='cpu', weights_only=False)
        edge_index = to_undirected(data.edge_index)
        data.edge_index = edge_index
        data.num_nodes = data.y.shape[0]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # split data
        node_id = np.arange(data.num_nodes)
        np.random.shuffle(node_id)

        data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
        data.val_id = np.sort(
            node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
        data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])

        data.train_mask = torch.tensor(
            [x in data.train_id for x in range(data.num_nodes)])
        data.val_mask = torch.tensor(
            [x in data.val_id for x in range(data.num_nodes)])
        data.test_mask = torch.tensor(
            [x in data.test_id for x in range(data.num_nodes)])
        return data, data.raw_texts
