import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PyGDataLoader

from utils.retrieval import refine_with_multiview_retrieval


def _l2_normalize(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp(min=eps)


def configure_trainable_params(model):
    for p in model.parameters():
        p.requires_grad = False

    model.freeze_text()
    model.text_model.eval()

    if getattr(model, "graph_model", None) is not None:
        trainable_graph = getattr(model, "_tta_trainable_graph", "mlp")
        if trainable_graph in {"mlp", "mlp+pe_norm"} and hasattr(model.graph_model, "mlp"):
            for p in model.graph_model.mlp.parameters():
                p.requires_grad = True
        if trainable_graph in {"pe_norm", "mlp+pe_norm"} and hasattr(model.graph_model, "pe_norm"):
            for p in model.graph_model.pe_norm.parameters():
                p.requires_grad = True

        if hasattr(model.graph_model, "pe_norm"):
            model.graph_model.pe_norm.eval()


def _set_model_mode_for_tta(model, train: bool):
    model.train(train)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def run_tta_and_eval(
    dataset_name,
    config,
    device,
    model,
    target_test_loader,
    test_multiview_subgraphs,
    text_embs,
    num_classes,
    coarse_desc_embs=None,
    fine_desc_embs=None,
    fine_desc_id=None,
):
    adapt_train_mode = bool(getattr(config, "tta_train_mode", False))

    memory_bank = {
        "graphs": {},
        "graph_embs": {},
        "entropy": {},
        "y_set": set()
    }
    test_offset = 0

    _set_model_mode_for_tta(model, train=adapt_train_mode)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    correct = 0
    total = 0
    memory_ready_logged = False

    for batch_idx, batch in enumerate(target_test_loader):
        if batch_idx % 50 == 0 or batch_idx == len(target_test_loader) - 1:
            print(f"[{dataset_name}] batch={batch_idx}/{len(target_test_loader)}")
        batch = batch.to(device)

        batch_graph_embs, _ = model.encode_graph(batch)
        batch_graph_embs = _l2_normalize(batch_graph_embs)

        batch_size = int(getattr(batch, "num_graphs", 0) or 0)
        if batch_size <= 0:
            batch_size = int(batch.batch.max().item()) + 1

        m = int(config.num_views)
        pos = torch.arange(test_offset, test_offset + batch_size, dtype=torch.long)
        test_offset += batch_size

        graphs_flat = [
            test_multiview_subgraphs[int(p)][j] for p in pos.tolist() for j in range(m)
        ]
        view_loader = PyGDataLoader(
            graphs_flat, batch_size=config.batch_size, shuffle=False
        )
        view_embs_list = []
        for view_batch in view_loader:
            view_batch = view_batch.to(device)
            v, _ = model.encode_graph(view_batch)
            v = _l2_normalize(v)
            view_embs_list.append(v)
        view_embs = torch.cat(view_embs_list, dim=0).view(
            -1, m, batch_graph_embs.size(-1)
        )

        logits = 100.0 * (view_embs @ text_embs.to(device).T)
        probs = logits.softmax(dim=-1)
        var_unbiased = view_embs.size(1) > 1
        var_per_class = probs.var(dim=1, unbiased=var_unbiased)
        hat_sigma2 = var_per_class.sum(dim=-1)
        w = torch.exp(-hat_sigma2.detach())

        memory_ready = len(memory_bank["y_set"]) == num_classes
        if memory_ready and not memory_ready_logged:
            memory_ready_logged = True
            print(f"[{dataset_name}] Memory bank ready with {len(memory_bank['graphs'])} samples")

        z_refined = batch_graph_embs
        if memory_ready:
            if len(memory_bank["graph_embs"]) > 0:
                class_ids_sorted = sorted(memory_bank["graph_embs"].keys())
                mem_z = torch.stack([memory_bank["graph_embs"][cid] for cid in class_ids_sorted], dim=0).to(device)
            else:
                mem_z = torch.empty((0, batch_graph_embs.size(-1)), device=device)
            z_refined = refine_with_multiview_retrieval(
                z_node=batch_graph_embs,
                view_embs=view_embs,
                fine_desc_embs=fine_desc_embs,
                fine_desc_id=fine_desc_id,
                coarse_desc_embs=coarse_desc_embs,
                memory_bank_z=mem_z,
                k_d=config.k_d,
                k_s=config.k_s,
                alpha=config.alpha,
                percentile=config.percentile,
            )
            z_refined = _l2_normalize(z_refined)

        if hasattr(model, "logit_scale"):
            scale_refined = float(model.logit_scale.detach().exp().item())
        else:
            scale_refined = 14.3
        logits_refined = scale_refined * (z_refined @ text_embs.to(device).T)
        pseudo_y = logits_refined.argmax(dim=-1)

        # Compute Loss
        sigma2_reg = hat_sigma2.detach()
        p_ref = logits_refined.softmax(dim=-1)

        entropy = -(p_ref * torch.log(p_ref + 1e-12)).sum(dim=-1)
        cond_ent = (2 * w * entropy).mean()

        p_marg = p_ref.mean(dim=0)
        marg_ent = -(p_marg * torch.log(p_marg + 1e-12)).sum()

        consistency_loss = hat_sigma2.mean()

        loss_batch = cond_ent - float(getattr(config, "im_lambda", 1.0)) * marg_ent
        loss_batch = loss_batch + consistency_loss + 0.5 * torch.log(sigma2_reg + 1e-6).sum()

        # Memory Bank Loss
        loss_memory = torch.tensor(0.0, device=device)
        if len(memory_bank["graphs"]) > 0:
            class_ids_sorted = sorted(memory_bank["graphs"].keys())
            mem_graphs = [memory_bank["graphs"][cid] for cid in class_ids_sorted]
            mem_labels = torch.tensor(class_ids_sorted, dtype=torch.long, device=device)

            mem_loader = PyGDataLoader(
                mem_graphs, batch_size=min(config.batch_size, len(mem_graphs)), shuffle=False
            )

            logits_mem_list = []
            for mem_batch in mem_loader:
                mem_batch = mem_batch.to(device)
                mem_embs, _ = model.encode_graph(mem_batch)
                mem_embs = _l2_normalize(mem_embs)
                logits_mem_list.append(100 * (mem_embs @ text_embs.to(device).T))
            logits_mem = torch.cat(logits_mem_list, dim=0)
            loss_memory = F.cross_entropy(logits_mem, mem_labels, reduction="mean")

        # Backward Pass
        loss_total = loss_batch + loss_memory
        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        optimizer.step()

        # Evaluation
        with torch.no_grad():
            _set_model_mode_for_tta(model, train=False)
            eval_embs, _ = model.encode_graph(batch)
            eval_embs = _l2_normalize(eval_embs)
            logits_eval = 100.0 * (eval_embs @ text_embs.to(device).T)
            pred = logits_eval.argmax(dim=-1)
            correct += torch.sum(pred == batch.y).item()
            total += int(batch.y.numel())
            _set_model_mode_for_tta(model, train=adapt_train_mode)

        # Update Memory Bank
        preds_view = probs.argmax(dim=-1)
        counts = F.one_hot(preds_view, num_classes=num_classes).sum(dim=1)
        max_counts, dominant = counts.max(dim=-1)
        vote_rate = max_counts.float() / float(m)

        p_ref = logits_refined.softmax(dim=-1)
        entropy = -(p_ref * torch.log(p_ref + 1e-12)).sum(dim=-1)

        text_sim = batch_graph_embs @ text_embs.to(device).T
        pred_text_sim = text_sim.gather(1, dominant.unsqueeze(1)).squeeze(1)
        top2_sim = text_sim.topk(2, dim=-1).values
        margin = top2_sim[:, 0] - top2_sim[:, 1]

        if memory_ready:
            keep = (vote_rate >= config.tau_vote) & (hat_sigma2 < config.tau_var) & (entropy < config.tau_ent)
        else:
            keep = torch.ones(batch_size, dtype=torch.bool, device=device)

        quality_score = pred_text_sim + margin

        if torch.any(keep):
            keep_idx_t = keep.nonzero().view(-1).detach().cpu()
            keep_idx = keep_idx_t.tolist()
            batch_graph_list = [target_test_loader.dataset[int(p)] for p in pos.tolist()]

            if "quality_score" not in memory_bank:
                memory_bank["quality_score"] = {}

            for idx in keep_idx:
                class_id = int(dominant[idx].item())
                sample_quality = float(quality_score[idx].item())
                sample_entropy = float(entropy[idx].item())

                should_update = False
                if class_id not in memory_bank["quality_score"]:
                    should_update = True
                elif sample_quality > memory_bank["quality_score"][class_id] and sample_entropy < memory_bank["entropy"].get(class_id, float('inf')):
                    should_update = True

                if should_update:
                    memory_bank["graphs"][class_id] = batch_graph_list[idx]
                    memory_bank["graph_embs"][class_id] = batch_graph_embs[idx].detach().cpu()
                    memory_bank["quality_score"][class_id] = sample_quality
                    memory_bank["entropy"][class_id] = sample_entropy
                    memory_bank["y_set"].add(class_id)

    return correct, total