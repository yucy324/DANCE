import os
from pathlib import Path
import torch
from transformers import AutoTokenizer

from models.graphclip import GraphCLIP
from utils.multiview import build_test_multiview_subgraphs
from utils.process import parse_target_data
from utils.tta_core import _l2_normalize, configure_trainable_params


# Template for class text prompts
MAIN_TEMPLATE = {
    "cora": "this paper has a topic on {c}",
    "citeseer": "good paper of {c} ",
    "pubmed": "it belongs to {c} research area",
    "arxiv_2023": "it belongs to {c} research area",
    "wikics": "it belongs to {c} research area",
    "photo": "this product belongs to {c}",
    "computer": "this is {c} category",
    "history": "this book belongs to {c}",
    "instagram": "{c}",
    "reddit": "{c}",
}


def build_model_and_tokenizer(config, device, attn_kwargs):
    model = GraphCLIP(
        384,
        1024,
        12,
        attn_kwargs,
        text_model=config.lm_type,
        hf_cache_dir=config.hf_cache_dir,
    )
    model.load_state_dict(
        torch.load(f"./checkpoints/{config.ckpt}.pt", map_location="cpu"),
        strict=False,
    )
    model.to(device)
    model._tta_trainable_graph = str(getattr(config, "trainable_graph", "mlp"))
    configure_trainable_params(model)
    return model


def load_or_generate_target_graph(dataset_name, data):
    sub_graph_path = f"./target_data/{dataset_name}_subgraphs_data_list.pt"
    if os.path.exists(sub_graph_path):
        print(f"Loading {dataset_name} subgraphs from cache")
        return torch.load(sub_graph_path, weights_only=False)

    print(f"Generating {dataset_name} subgraphs")
    sub_graph_data = parse_target_data(dataset_name, data, sub_graph_path)
    return sub_graph_data


def load_or_generate_test_multiview_subgraphs(dataset_name, data, target_graph, config):
    rw_seed_base = int(getattr(config, "seed", 0))
    num_views = int(config.num_views)
    rw_seeds = [rw_seed_base + (i + 1) * 111 for i in range(num_views)]

    multiview_cache_path = (
        f"./target_data/{dataset_name}/test_multiview_gentle_M{config.num_views}.pt"
    )

    if os.path.exists(multiview_cache_path):
        print(f"Loading {dataset_name} multiview cache (seed={rw_seed_base})")
        multiview_cache = torch.load(multiview_cache_path, weights_only=False)
        return multiview_cache["node_ids"], multiview_cache["views_by_node"]

    print(f"Generating {dataset_name} multiview subgraphs (seed={rw_seed_base})")

    node_ids, views_by_node = build_test_multiview_subgraphs(
        dataset_name,
        data,
        target_graph,
        num_views=config.num_views,
        rw_seeds=rw_seeds,
        cache_path=multiview_cache_path,
    )

    return node_ids, views_by_node


def load_fine_grained_description_embeddings(dataset_name, device):
    repo_root = Path(__file__).resolve().parents[1]
    desc_emb_path = repo_root / "data" / "Fine-grained description.embeddings.pt"
    description_embedding = torch.load(desc_emb_path, map_location="cpu", weights_only=False)

    for item in description_embedding["datasets"]:
        if item["dataset"] != dataset_name:
            continue

        coarse_desc_embs = item["coarse"]["embeddings"].to(device)
        fine_desc_embs = []
        fine_desc_id = []
        for fine_item in item["fine"]["categories"]:
            fine_desc_embs.append(fine_item["embeddings"].to(device))
            fine_desc_id.extend([fine_item["id"]] * fine_item["embeddings"].shape[0])
        fine_desc_embs = torch.cat(fine_desc_embs, dim=0).to(device)
        fine_desc_id = torch.tensor(fine_desc_id, dtype=torch.long, device=device)
        return coarse_desc_embs, fine_desc_embs, fine_desc_id

    raise KeyError(f"Dataset '{dataset_name}' not found in {desc_emb_path}")


@torch.no_grad()
def encode_class_text_embeddings(classes, c_descs, dataset_name, model, tokenizer, device):
    model.eval()

    if c_descs is None:
        c_descs = [""] * len(classes)
    if len(c_descs) != len(classes):
        raise ValueError("classes and c_descs length mismatch")

    text_inputs = [MAIN_TEMPLATE[dataset_name].format(c=c) for c in classes]
    text_inputs = [ti + desc for ti, desc in zip(text_inputs, c_descs)]
    batch_t = tokenizer(
        text_inputs, truncation=True, padding=True, return_tensors="pt", max_length=512
    ).to(device)
    text_embs = model.encode_text(
        batch_t["input_ids"],
        batch_t.get("token_type_ids"),
        batch_t["attention_mask"],
    )
    text_embs = _l2_normalize(text_embs)
    return text_embs.detach().cpu()