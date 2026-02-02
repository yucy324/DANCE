from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from data.load import load_data
from data.sampling import ego_graphs_sampler, pyg_random_walk
from utils.args import Arguments


def main() -> int:
    config = Arguments().parse_args()
    dataset_name = config.target_data

    # Load dataset-specific configuration from YAML
    dataset_config_path = Path("configs") / f"{dataset_name}.yaml"
    if dataset_config_path.exists():
        with open(dataset_config_path, 'r', encoding='utf-8') as f:
            dataset_config = yaml.safe_load(f)

        for key, value in dataset_config.items():
            if hasattr(config, key) and getattr(config, key) is None:
                setattr(config, key, value)
                print(f"[config] {dataset_name}.{key} = {value}")
    else:
        print(f"[warning] Config file not found: {dataset_config_path}")

    data, _, _, _ = load_data(dataset_name, seed=0)
    node_ids = torch.arange(data.y.shape[0])

    print(f"[info] Generating subgraphs for {len(node_ids)} nodes...")

    graphs = None
    all_edges = None
    sampler = getattr(config, "sampler", "khop")

    if sampler == "rw":
        walk_steps = getattr(config, "walk_steps", 64)
        restart = getattr(config, "restart", 0.5)
        _, all_edges = pyg_random_walk(
            node_ids, data, length=walk_steps, restart_prob=restart
        )
    elif sampler == "khop":
        k = getattr(config, "k", 3)
        graphs = ego_graphs_sampler(node_ids, data, hop=k)
    else:
        raise ValueError(f"Unsupported sampler: {sampler!r}")

    item_list: list[dict] = []
    for i, seed in enumerate(node_ids.tolist()):
        item: dict = {"id": seed, "summary": ""}
        if sampler == "rw":
            item["graph"] = all_edges[i].tolist()
        else:
            item["graph"] = graphs[i].edge_index.tolist()
        item_list.append(item)

    out_path = Path("target_data") / f"{dataset_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(item_list, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"✓ Target subgraphs generated: {out_path}")
    print(f"  Nodes: {len(item_list)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
