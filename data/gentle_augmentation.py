from __future__ import annotations

import copy
from typing import List, Optional

import torch


def _restore_rng_state(cpu_state, cuda_states):
    if cpu_state is not None:
        torch.random.set_rng_state(cpu_state)
    if cuda_states is not None:
        for i, st in enumerate(cuda_states):
            torch.cuda.set_rng_state(st, device=i)


class GraphAugmentor:
    """
    Feature-only augmentation for PyG `Data` objects (structure preserved).

    Supported aug_type:
    - feature_noise: add Gaussian noise
    - feature_dropout: element-wise dropout (set to 0)
    - feature_masking: channel-wise masking (drop entire feature dims)
    - feature_scaling: multiplicative jitter (per-channel)
    - feature_mixup: mix node features by shuffling nodes within the subgraph
    - diffusion: smooth features along existing edges (does not change edges)
    - mixed: probabilistic combination of the above

    Note:
    - Edge-based augmentations (edge_dropout/edge_rewiring/edge_add) are intentionally removed
      to avoid PE mismatch. If you need them, you must recompute PE after changing edges.
    """

    def __init__(
        self,
        aug_ratio: float = 0.1,
        feat_noise_std: float = 0.01,
        feat_drop_ratio: float = 0.1,
        feat_mask_ratio: float = 0.1,
        feat_scale_std: float = 0.1,
        mixup_alpha: float = 0.2,
        diffusion_alpha: float = 0.1,
        diffusion_steps: int = 2,
        deterministic_mixed: bool = False,
        # Backward-compat placeholders (ignored):
        edge_add_ratio: float | None = None,
        edge_drop_ratio: float | None = None,
    ) -> None:
        self.aug_ratio = float(aug_ratio)
        self.feat_noise_std = float(feat_noise_std)
        self.feat_drop_ratio = float(feat_drop_ratio)
        self.feat_mask_ratio = float(feat_mask_ratio)
        self.feat_scale_std = float(feat_scale_std)
        self.mixup_alpha = float(mixup_alpha)
        self.diffusion_alpha = float(diffusion_alpha)
        self.diffusion_steps = int(diffusion_steps)
        self.deterministic_mixed = bool(deterministic_mixed)

    def augment(self, data, aug_type: str = "mixed", seed: Optional[int] = None):
        cpu_state = None
        cuda_states = None
        if seed is not None:
            cpu_state = torch.random.get_rng_state()
            if torch.cuda.is_available():
                cuda_states = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        try:
            augmented = copy.deepcopy(data)

            if aug_type in {"edge_dropout", "edge_rewiring"}:
                raise ValueError(
                    f"{aug_type} was removed to keep `edge_index` unchanged (so PE stays valid)."
                )

            if aug_type == "feature_noise":
                return self._feature_noise(augmented)
            if aug_type == "feature_dropout":
                return self._feature_dropout(augmented)
            if aug_type == "feature_masking":
                return self._feature_masking(augmented)
            if aug_type == "feature_scaling":
                return self._feature_scaling(augmented)
            if aug_type == "feature_mixup":
                return self._feature_mixup(augmented)
            if aug_type == "diffusion":
                return self._diffusion(augmented)
            if aug_type == "mixed":
                return self._mixed(augmented)

            raise ValueError(f"Unknown aug_type: {aug_type}")
        finally:
            _restore_rng_state(cpu_state, cuda_states)

    def _has_x(self, data) -> bool:
        return hasattr(data, "x") and data.x is not None and torch.is_tensor(data.x) and data.x.numel() > 0

    def _feature_noise(self, data):
        if not self._has_x(data):
            return data
        std = self.feat_noise_std * self.aug_ratio
        if std <= 0:
            return data
        data.x = data.x + torch.randn_like(data.x) * std
        return data

    def _feature_dropout(self, data):
        if not self._has_x(data):
            return data
        p = self.feat_drop_ratio * self.aug_ratio
        if p <= 0:
            return data
        keep = (torch.rand_like(data.x) > p).to(data.x.dtype)
        data.x = data.x * keep
        return data

    def _feature_masking(self, data):
        if not self._has_x(data):
            return data
        p = self.feat_mask_ratio * self.aug_ratio
        if p <= 0:
            return data
        d = int(data.x.size(-1))
        k = int(round(d * p))
        if k <= 0:
            return data
        mask_dims = torch.randperm(d, device=data.x.device)[:k]
        x = data.x.clone()
        x[:, mask_dims] = 0
        data.x = x
        return data

    def _feature_scaling(self, data):
        if not self._has_x(data):
            return data
        std = self.feat_scale_std * self.aug_ratio
        if std <= 0:
            return data
        scale = torch.randn(data.x.size(-1), device=data.x.device, dtype=data.x.dtype) * std + 1.0
        data.x = data.x * scale
        return data

    def _feature_mixup(self, data):
        if not self._has_x(data):
            return data
        if int(data.x.size(0)) <= 1:
            return data
        alpha = self.mixup_alpha * self.aug_ratio
        if alpha <= 0:
            return data
        lam = torch.distributions.Beta(alpha, alpha).sample().to(data.x.device).to(data.x.dtype)
        perm = torch.randperm(data.x.size(0), device=data.x.device)
        data.x = lam * data.x + (1.0 - lam) * data.x[perm]
        return data

    def _diffusion(self, data):
        return DiffusionAugmentor(alpha=self.diffusion_alpha * self.aug_ratio, steps=self.diffusion_steps).augment(
            data
        )

    def _mixed(self, data):
        if self.deterministic_mixed:
            data = self._feature_noise(data)
            data = self._feature_scaling(data)
            data = self._feature_dropout(data)
            data = self._feature_masking(data)
            return data

        # Probabilistic combination (seed-controlled via caller)
        if torch.rand(1).item() > 0.30:
            data = self._feature_noise(data)
        if torch.rand(1).item() > 0.40:
            data = self._feature_scaling(data)
        if torch.rand(1).item() > 0.50:
            data = self._feature_dropout(data)
        if torch.rand(1).item() > 0.60:
            data = self._feature_masking(data)
        if torch.rand(1).item() > 0.70:
            data = self._feature_mixup(data)
        if torch.rand(1).item() > 0.85:
            data = self._diffusion(data)
        return data


class DiffusionAugmentor:
    """
    Feature diffusion / smoothing over existing edges (does not modify edge_index).
    """

    def __init__(self, alpha: float = 0.1, steps: int = 2) -> None:
        self.alpha = float(alpha)
        self.steps = int(steps)

    def augment(self, data, seed: Optional[int] = None):
        _ = seed  # deterministic; kept for API consistency
        augmented = copy.deepcopy(data)
        if not (hasattr(augmented, "x") and augmented.x is not None and torch.is_tensor(augmented.x)):
            return augmented
        if not (hasattr(augmented, "edge_index") and augmented.edge_index is not None and torch.is_tensor(augmented.edge_index)):
            return augmented

        x = augmented.x
        edge_index = augmented.edge_index
        if x.numel() == 0 or edge_index.numel() == 0:
            return augmented

        alpha = float(self.alpha)
        if alpha <= 0 or self.steps <= 0:
            return augmented

        src, dst = edge_index[0], edge_index[1]
        num_nodes = int(x.size(0))
        deg = torch.bincount(dst, minlength=num_nodes).float()
        deg_inv = torch.zeros_like(deg)
        nz = deg > 0
        deg_inv[nz] = 1.0 / deg[nz]

        for _ in range(int(self.steps)):
            neighbor_sum = torch.zeros_like(x)
            neighbor_sum.index_add_(0, dst, x[src])
            neighbor_avg = neighbor_sum * deg_inv.unsqueeze(1)
            x = (1.0 - alpha) * x + alpha * neighbor_avg

        augmented.x = x
        return augmented