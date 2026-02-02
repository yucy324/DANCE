import torch


def refine_with_multiview_retrieval(
    z_node: torch.Tensor,
    view_embs: torch.Tensor,
    fine_desc_embs: torch.Tensor,
    fine_desc_id: torch.Tensor,
    coarse_desc_embs: torch.Tensor,
    memory_bank_z: torch.Tensor,
    *,
    k_d: int = 10,
    k_s: int = 2,
    alpha: float = 0.5,
    percentile: float = 0.75,
):
    bsz, m, dim = view_embs.shape
    if z_node.shape != (bsz, dim):
        raise ValueError("z_node shape must match view_embs [B, D]")

    device = view_embs.device
    if fine_desc_embs.device != device:
        fine_desc_embs = fine_desc_embs.to(device)
    if coarse_desc_embs.device != device:
        coarse_desc_embs = coarse_desc_embs.to(device)
    if fine_desc_id.device != device:
        fine_desc_id = fine_desc_id.to(device)
    if memory_bank_z.device != device:
        memory_bank_z = memory_bank_z.to(device)

    # Percentile score over M views, select Top-K_D descriptions
    sims = torch.matmul(view_embs, fine_desc_embs.t())  # [B, M, N_desc]
    score = torch.quantile(sims, q=percentile, dim=1)  # [B, N_desc]
    k_d = min(int(k_d), score.size(-1))
    topk = torch.topk(score, k=k_d, dim=-1)
    topk_idx = topk.indices  # [B, K_D]

    # Build class weights from the Top-K_D category ids by frequency
    category_id = fine_desc_id[topk_idx]  # [B, K_D]
    if category_id.dtype != torch.long:
        category_id = category_id.long()

    num_classes = coarse_desc_embs.size(0)
    category_id = category_id.clamp(0, num_classes - 1)

    counts = torch.zeros(bsz, num_classes, device=device, dtype=torch.float32)
    ones = torch.ones_like(category_id, dtype=torch.float32, device=device)
    counts.scatter_add_(1, category_id, ones)
    weights = counts / float(k_d)
    query = torch.matmul(weights, coarse_desc_embs)  # [B, D]

    # Retrieve Top-K_S neighbors from memory bank with query prototype
    if memory_bank_z.numel() == 0:
        return z_node
    sim_mem = torch.matmul(query, memory_bank_z.t())  # [B, N_mem]
    k_s = min(int(k_s), sim_mem.size(-1))
    mem_idx = torch.topk(sim_mem, k=k_s, dim=-1).indices  # [B, K_S]
    mem_sel = memory_bank_z.index_select(0, mem_idx.reshape(-1)).view(bsz, k_s, dim)
    neigh = mem_sel.mean(dim=1)  # [B, D]

    # Feature refinement (smoothing)
    z_refined = float(alpha) * z_node + (1.0 - float(alpha)) * neigh
    return z_refined

