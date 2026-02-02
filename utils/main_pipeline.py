
import torch
from torch_geometric import seed_everything
from transformers import AutoTokenizer

from data.load import load_data
from utils.process import split_dataloader

from utils.tta_core import run_tta_and_eval
from utils.loaders import (
    build_model_and_tokenizer,
    load_or_generate_target_graph,
    load_or_generate_test_multiview_subgraphs,
    load_fine_grained_description_embeddings,
    encode_class_text_embeddings,
)


def run_single_dataset(dataset_name, config, device, attn_kwargs):
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    model = build_model_and_tokenizer(config, device, attn_kwargs)

    data, _, classes, c_descs = load_data(dataset_name, seed=int(getattr(config, "seed", 0)))
    target_graph = load_or_generate_target_graph(dataset_name, data)
    _, _, target_test_loader = split_dataloader(
        data, target_graph, config.batch_size
    )

    text_embs = encode_class_text_embeddings(
        classes, c_descs, dataset_name, model, tokenizer, device
    )

    num_classes = len(classes) if classes is not None else int(data.y.max().item()) + 1

    _, test_multiview_subgraphs = load_or_generate_test_multiview_subgraphs(
        dataset_name, data, target_graph, config
    )

    coarse_desc_embs, fine_desc_embs, fine_desc_id = load_fine_grained_description_embeddings(
        dataset_name, device
    )

    correct, total = run_tta_and_eval(
        dataset_name=dataset_name,
        config=config,
        device=device,
        model=model,
        target_test_loader=target_test_loader,
        test_multiview_subgraphs=test_multiview_subgraphs,
        text_embs=text_embs,
        num_classes=num_classes,
        coarse_desc_embs=coarse_desc_embs,
        fine_desc_embs=fine_desc_embs,
        fine_desc_id=fine_desc_id,
    )

    return correct, total
