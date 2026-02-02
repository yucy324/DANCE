import torch
from torch_geometric.data import Data
from pathlib import Path

from data.gentle_augmentation import GraphAugmentor


def _default_rw_seeds(num_views: int) -> list[int]:
    base = [111, 222, 333, 444, 555]
    if num_views <= len(base):
        return base[:num_views]
    extra = [(i + 1) * 111 for i in range(len(base), num_views)]
    return base + extra


def _extract_test_node_ids(data):
    """Extract test node IDs from data.test_mask."""
    if not hasattr(data, "test_mask"):
        raise ValueError("data has no test_mask attribute")
    return data.test_mask.nonzero().view(-1).long()


def build_test_multiview_subgraphs(
    dataset_name,
    data,
    target_graph,
    num_views: int = 5,
    rw_seeds=None,
    cache_path=None,
    aug_type: str = "mixed",
):
    node_ids = _extract_test_node_ids(data)
    rw_seeds = rw_seeds or _default_rw_seeds(int(num_views))

    augmentor = GraphAugmentor()

    views_by_node = [[] for _ in range(node_ids.numel())]
    view_seeds = [int(s) for s in rw_seeds[: int(num_views)]]
    node_ids_list = node_ids.tolist()

    for i, node_id in enumerate(node_ids_list):
        if i % 100 == 0:
            print(f"[{dataset_name}] building multiview {i}/{len(node_ids_list)}")

        base_g = target_graph[int(node_id)]
        if base_g is None:
            raise ValueError(f"target_graph[{node_id}] is None")
        for j, s in enumerate(view_seeds):
            seed = int(s) + int(node_id) * 1000 + int(j)
            views_by_node[i].append(augmentor.augment(base_g, aug_type=aug_type, seed=seed))

    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset_name": dataset_name,
                "node_ids": node_ids,
                "views_by_node": views_by_node,
                "num_views": int(num_views),
                "aug_type": str(aug_type),
                "view_seeds": view_seeds,
            },
            cache_path,
        )

    return node_ids, views_by_node

