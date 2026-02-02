import os

import time
from pathlib import Path

import torch
import yaml
from torch_geometric import seed_everything

from utils.args import Arguments
from utils.main_pipeline import run_single_dataset
from utils.logging_utils import dump_json, utc_now_iso


def main():
    config = Arguments().parse_args()

    attn_kwargs = {"dropout": 0.0}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logs_dir = Path("logs")
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-seed{config.seed}"

    started_at_utc = utc_now_iso()
    args_dict = vars(config).copy()

    results: dict = {"datasets": {}}

    target_datasets = config.target_data.split("+")
    for dataset_name in target_datasets:
        dataset_config_path = Path("configs") / f"{dataset_name}.yaml"
        if dataset_config_path.exists():
            with open(dataset_config_path, 'r', encoding='utf-8') as f:
                dataset_config = yaml.safe_load(f)

            for key, value in dataset_config.items():
                if hasattr(config, key) and getattr(config, key) is None:
                    setattr(config, key, value)
        else:
            print(f"[warning] Config file not found: {dataset_config_path}")

        t0 = time.time()
        print(f"[run] dataset={dataset_name}")

        correct, total = run_single_dataset(dataset_name, config, device, attn_kwargs)
        acc = (correct / total) if total > 0 else None
        print(f"[{dataset_name}] final test acc: {acc}")

        dataset_result = {
            "correct": int(correct),
            "total": int(total),
            "acc": acc,
            "seconds": float(time.time() - t0),
        }
        results["datasets"][dataset_name] = dataset_result

    finished_at_utc = utc_now_iso()
    out_path = logs_dir / f"run-{run_id}.json"
    dump_json(
        out_path,
        {
            "args": args_dict,
            "results": {
                "run_id": run_id,
                "started_at_utc": started_at_utc,
                "finished_at_utc": finished_at_utc,
                "datasets": results["datasets"],
            },
        },
    )
    print(f"[run] results_json={out_path}")


if __name__ == "__main__":
    main()