"""Neural signed-distance field used by SDF-GS Refine.

Architecture from the thesis: 8 hidden layers of width 256, Softplus with
beta = 100, and a single linear scalar output. No skip connections are used:
the previous implementation's skip path is not part of the described network.

Initialization is the IGR geometric initialization with radius ``r = 0.5``
(Gropp et al. 2020): hidden weights He-normal, final weights very small with
mean ``sqrt(pi) / sqrt(fan_in)``, final bias ``-r``. With a near-ReLU
activation this gives ``f(x) ~= |x| - r`` at initialization, i.e. a sphere.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SDFNetwork(nn.Module):
    def __init__(self, hidden_layers: int = 8, hidden_width: int = 256,
                 softplus_beta: float = 100.0, radius_init: float = 0.5,
                 geometric_init: bool = True, out_dim: int = 1) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1")
        if hidden_width < 1:
            raise ValueError("hidden_width must be >= 1")
        if softplus_beta <= 0:
            raise ValueError("softplus_beta must be positive")
        self.hidden_layers = int(hidden_layers)
        self.hidden_width = int(hidden_width)
        self.softplus_beta = float(softplus_beta)
        self.radius_init = float(radius_init)
        self.out_dim = int(out_dim)
        self.geometric_init = bool(geometric_init)

        dims = [3] + [self.hidden_width] * self.hidden_layers + [self.out_dim]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self._init_weights()

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def _init_weights(self) -> None:
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            fan_in, fan_out = layer.weight.shape[1], layer.weight.shape[0]
            if i == n - 1:
                if self.geometric_init:
                    # Official IGR final layer: tiny spread around a positive mean
                    # so the initial field is approximately |x| - radius.
                    nn.init.normal_(layer.weight,
                                    mean=math.sqrt(math.pi) / math.sqrt(fan_in),
                                    std=1e-5)
                    nn.init.constant_(layer.bias, -self.radius_init)
                else:
                    nn.init.normal_(layer.weight, 0.0, 1.0 / math.sqrt(fan_in))
                    nn.init.zeros_(layer.bias)
            else:
                if self.geometric_init:
                    # Official IGR uses fan_out, not fan_in, for hidden layers.
                    # Using fan_in makes the first layer expand a 3-vector to a
                    # unit-norm 256-vector and destroys the sphere property.
                    nn.init.normal_(layer.weight, 0.0,
                                    math.sqrt(2.0) / math.sqrt(fan_out))
                else:
                    nn.init.normal_(layer.weight, 0.0, 1.0 / math.sqrt(fan_in))
                nn.init.zeros_(layer.bias)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError(f"expected (N,3) input, got {tuple(x.shape)}")
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = F.softplus(h, beta=self.softplus_beta)
        if self.out_dim == 1:
            return h[:, 0]
        return h

    def gradient(self, x: torch.Tensor,
                 create_graph: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(f(x), df/dx)`` with autograd, keeping the graph by default."""
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        f = self.forward(x)
        grad = torch.autograd.grad(
            outputs=f,
            inputs=x,
            grad_outputs=torch.ones_like(f),
            create_graph=create_graph,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return f, grad

    def eikonal_gradient(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Alias used in the loss code."""
        return self.gradient(x, create_graph=True)

    # ------------------------------------------------------------------ #
    # Saving / loading
    # ------------------------------------------------------------------ #
    def config_dict(self) -> Dict[str, float | int | bool]:
        return {
            "hidden_layers": self.hidden_layers,
            "hidden_width": self.hidden_width,
            "softplus_beta": self.softplus_beta,
            "radius_init": self.radius_init,
            "out_dim": self.out_dim,
            "geometric_init": self.geometric_init,
        }

    def save(self, path: str | Path, extra: Optional[dict] = None) -> Path:
        from .io_utils import atomic_torch_save
        path = Path(path)
        payload = {
            "state_dict": self.state_dict(),
            "config": self.config_dict(),
        }
        if extra:
            payload.update(extra)
        atomic_torch_save(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu",
             strict: bool = True) -> "SDFNetwork":
        payload = torch.load(str(path), map_location=device, weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(f"'{path}' is not an SDF checkpoint")
        cfg = payload.get("config", {})
        net = cls(**{k: cfg[k] for k in cfg if k in {
            "hidden_layers", "hidden_width", "softplus_beta", "radius_init",
            "out_dim", "geometric_init"}})
        missing, unexpected = net.load_state_dict(payload["state_dict"], strict=strict)
        if strict and (missing or unexpected):
            raise RuntimeError(f"checkpoint mismatch: missing={missing}, "
                               f"unexpected={unexpected}")
        net.to(device)
        net.eval()
        return net

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_sdf(cfg, device: str = "cpu") -> SDFNetwork:
    """Build an SDF network from an ``SDFConfig``."""
    net = SDFNetwork(
        hidden_layers=cfg.hidden_layers,
        hidden_width=cfg.hidden_width,
        softplus_beta=cfg.softplus_beta,
        radius_init=cfg.radius_init,
    )
    return net.to(device)


# --------------------------------------------------------------------------- #
# ArgonHigh Hybrid Multi-Resolution Grid + HashGrid + Residual MLP SDF
# --------------------------------------------------------------------------- #
from typing import Iterable
import numpy as np
from scipy.spatial import cKDTree


class ProgressiveFourierEncoding(nn.Module):
    """Fourier positional encoding with progressive Barf/Neuralangelo annealing."""

    def __init__(self, n_freqs: int = 6):
        super().__init__()
        self.n_freqs = int(n_freqs)
        freqs = (2.0 ** torch.arange(self.n_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)
        self.register_buffer("anneal_weights", torch.ones(self.n_freqs, dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        return 3 + 6 * self.n_freqs

    def set_anneal_progress(self, progress: float) -> None:
        alpha = max(0.0, min(1.0, float(progress) / 0.6)) * self.n_freqs
        k = torch.arange(self.n_freqs, device=self.freqs.device, dtype=torch.float32)
        w = (1.0 - torch.cos(math.pi * torch.clamp(alpha - k, 0.0, 1.0))) * 0.5
        if self.n_freqs >= 2:
            w[:2] = 1.0
        self.anneal_weights.copy_(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scaled = x.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        weighted = scaled * self.anneal_weights.view(1, 1, -1)
        s = torch.sin(weighted).reshape(x.shape[0], -1)
        c = torch.cos(weighted).reshape(x.shape[0], -1)
        return torch.cat([x, s, c], dim=-1)


class MultiResolutionHashEncoding(nn.Module):
    """Pure-PyTorch multi-resolution 3D hash grid (Instant-NGP / Neuralangelo style)."""

    PRIMES = (1, 2654435761, 805459861)

    def __init__(
        self,
        resolutions: Tuple[int, ...] = (128, 256, 384, 512, 768),
        table_size: int = 262144,
        feat_dim: int = 2,
    ) -> None:
        super().__init__()
        self.resolutions = tuple(int(r) for r in resolutions)
        self.table_size = int(table_size)
        self.feat_dim = int(feat_dim)
        self.n_levels = len(self.resolutions)

        self.embeddings = nn.Parameter(
            torch.empty(self.n_levels * self.table_size, self.feat_dim, dtype=torch.float32)
        )
        nn.init.uniform_(self.embeddings, -1e-4, 1e-4)

        res_tensor = torch.tensor(self.resolutions, dtype=torch.float32).view(self.n_levels, 1, 1)
        corner_offsets = torch.tensor(
            [[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)],
            dtype=torch.int64,
        )
        level_offsets = (torch.arange(self.n_levels, dtype=torch.int64) * self.table_size).view(
            self.n_levels, 1, 1
        )
        level_weights = torch.ones(self.n_levels, dtype=torch.float32)

        self.register_buffer("res_tensor", res_tensor)
        self.register_buffer("corner_offsets", corner_offsets)
        self.register_buffer("level_offsets", level_offsets)
        self.register_buffer("level_weights", level_weights)

    @property
    def out_dim(self) -> int:
        return self.n_levels * self.feat_dim

    def set_anneal_progress(self, progress: float) -> None:
        alpha = max(0.0, min(1.0, float(progress) / 0.7)) * self.n_levels
        k = torch.arange(self.n_levels, device=self.level_weights.device, dtype=torch.float32)
        w = (1.0 - torch.cos(math.pi * torch.clamp(alpha - k, 0.0, 1.0))) * 0.5
        if self.n_levels >= 1:
            w[0] = 1.0
        self.level_weights.copy_(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.clamp((x + 1.0) * 0.5, 0.0, 1.0)
        p0_prime, p1_prime, p2_prime = self.PRIMES
        feats = []
        n_pts = x.shape[0]
        for lvl in range(self.n_levels):
            res = float(self.res_tensor[lvl].item())
            res_int = int(res)
            pos = u * (res - 1.0)
            p0 = torch.floor(pos).to(torch.int64)
            w = pos - p0.float()
            off = int(self.level_offsets[lvl].item())
            f_lvl = x.new_zeros((n_pts, self.feat_dim))
            for ci in range(8):
                c_off = self.corner_offsets[ci]
                cc = torch.clamp(p0 + c_off, 0, res_int - 1)
                h = ((cc[:, 0] * p0_prime) ^ (cc[:, 1] * p1_prime) ^ (cc[:, 2] * p2_prime)) % self.table_size
                wx = torch.where(c_off[0] == 0, 1.0 - w[:, 0], w[:, 0])
                wy = torch.where(c_off[1] == 0, 1.0 - w[:, 1], w[:, 1])
                wz = torch.where(c_off[2] == 0, 1.0 - w[:, 2], w[:, 2])
                f_lvl = f_lvl + (wx * wy * wz).unsqueeze(-1) * self.embeddings[off + h]
            f_lvl = f_lvl * self.level_weights[lvl]
            feats.append(f_lvl)
        return torch.cat(feats, dim=-1)


class HybridSDFNetwork(nn.Module):
    """Multi-Resolution 3D IMLS Grid + Optional HashGrid + Progressive Residual MLP."""

    def __init__(
        self,
        coarse_res: int = 64,
        fine_res: int = 224,
        hidden_dim: int = 160,
        num_layers: int = 5,
        n_freqs: int = 6,
        beta: float = 100.0,
        residual_scale: float = 0.22,
        use_hash_grid: bool = True,
        hash_resolutions: Tuple[int, ...] = (128, 256, 384, 512, 768),
        hash_table_size: int = 262144,
        hash_feat_dim: int = 2,
    ) -> None:
        super().__init__()
        self.coarse_res = int(coarse_res)
        self.fine_res = int(fine_res)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.residual_scale = float(residual_scale)
        self.use_hash_grid = bool(use_hash_grid)

        self.coarse_grid = nn.Parameter(
            torch.zeros((1, 1, self.coarse_res, self.coarse_res, self.coarse_res), dtype=torch.float32)
        )
        self.fine_grid = nn.Parameter(
            torch.zeros((1, 1, self.fine_res, self.fine_res, self.fine_res), dtype=torch.float32)
        )
        self.register_buffer(
            "coarse_anchor",
            torch.zeros((1, 1, self.coarse_res, self.coarse_res, self.coarse_res), dtype=torch.float32),
        )

        self.pe = ProgressiveFourierEncoding(n_freqs=n_freqs)
        in_dim = self.pe.out_dim + 2
        if self.use_hash_grid:
            self.hash_enc: Optional[MultiResolutionHashEncoding] = MultiResolutionHashEncoding(
                resolutions=tuple(int(r) for r in hash_resolutions),
                table_size=int(hash_table_size),
                feat_dim=int(hash_feat_dim),
            )
            in_dim += self.hash_enc.out_dim
        else:
            self.hash_enc = None

        layers = []
        cur_dim = in_dim
        for _ in range(self.num_layers):
            lin = nn.Linear(cur_dim, self.hidden_dim)
            nn.init.xavier_uniform_(lin.weight, gain=0.5)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(nn.Softplus(beta=beta))
            cur_dim = self.hidden_dim

        head = nn.Linear(self.hidden_dim, 1)
        nn.init.normal_(head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.mlp = nn.Sequential(*layers)

    @torch.no_grad()
    def initialize_grids_from_imls(
        self,
        coarse_sdf_np: np.ndarray,
        fine_sdf_np: np.ndarray,
    ) -> None:
        dev = self.coarse_grid.device
        c_t = torch.from_numpy(coarse_sdf_np).to(device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        f_t = torch.from_numpy(fine_sdf_np).to(device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        c_up = F.interpolate(
            c_t, size=(self.fine_res, self.fine_res, self.fine_res), mode="trilinear", align_corners=True
        )
        self.coarse_grid.copy_(c_t)
        self.coarse_anchor.copy_(c_t)
        self.fine_grid.copy_(f_t - c_up)

    def set_anneal_progress(self, progress: float) -> None:
        self.pe.set_anneal_progress(progress)
        if self.hash_enc is not None:
            self.hash_enc.set_anneal_progress(progress)

    def _sample_grids(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coords = x.flip(-1).view(1, -1, 1, 1, 3)
        c_val = F.grid_sample(
            self.coarse_grid, coords, mode="bilinear", padding_mode="border", align_corners=True
        ).view(-1, 1)
        f_val = F.grid_sample(
            self.fine_grid, coords, mode="bilinear", padding_mode="border", align_corners=True
        ).view(-1, 1)
        return c_val, f_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_val, f_val = self._sample_grids(x)
        pe_feat = self.pe(x)
        if self.hash_enc is not None:
            h_feat = self.hash_enc(x)
            mlp_in = torch.cat([pe_feat, h_feat, c_val, f_val], dim=-1)
        else:
            mlp_in = torch.cat([pe_feat, c_val, f_val], dim=-1)
        res = self.residual_scale * torch.tanh(self.mlp(mlp_in))
        return (c_val + f_val + res).squeeze(-1)

    def forward_with_fd_grad_and_laplacian(
        self,
        x: torch.Tensor,
        eps: float = 0.004,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_pts = x.shape[0]
        offsets = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [eps, 0.0, 0.0],
                [-eps, 0.0, 0.0],
                [0.0, eps, 0.0],
                [0.0, -eps, 0.0],
                [0.0, 0.0, eps],
                [0.0, 0.0, -eps],
            ],
            dtype=x.dtype,
            device=x.device,
        )
        x_all = (x.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 3)
        f_all = self.forward(x_all).view(n_pts, 7)

        f0 = f_all[:, 0]
        fx_p, fx_m = f_all[:, 1], f_all[:, 2]
        fy_p, fy_m = f_all[:, 3], f_all[:, 4]
        fz_p, fz_m = f_all[:, 5], f_all[:, 6]

        inv_2eps = 0.5 / eps
        grad = torch.stack(
            [(fx_p - fx_m) * inv_2eps, (fy_p - fy_m) * inv_2eps, (fz_p - fz_m) * inv_2eps],
            dim=-1,
        )
        laplacian = (fx_p + fx_m + fy_p + fy_m + fz_p + fz_m - 6.0 * f0) / (eps * eps)
        return f0, grad, laplacian

    @torch.no_grad()
    def evaluate_chunked(self, pts_np: np.ndarray, chunk_size: int = 65536) -> np.ndarray:
        """Evaluate SDF in chunks on NumPy coordinates."""
        dev = self.coarse_grid.device
        out = np.empty((len(pts_np),), dtype=np.float32)
        for s in range(0, len(pts_np), chunk_size):
            e = min(len(pts_np), s + chunk_size)
            xb = torch.from_numpy(np.asarray(pts_np[s:e], dtype=np.float32)).to(dev)
            out[s:e] = self.forward(xb).cpu().numpy()
        return out


class _LegacyMultiResGrid(nn.Module):
    def __init__(self, resolutions: Iterable[int] = (16, 32, 64, 128), n_feats: int = 4):
        super().__init__()
        self.resolutions = list(resolutions)
        self.n_feats = int(n_feats)
        self.grids = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.n_feats, r, r, r)) for r in self.resolutions]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid_coords = x.clamp(-1.0, 1.0).view(1, -1, 1, 1, 3)
        feats = []
        for g in self.grids:
            f_lvl = F.grid_sample(g, grid_coords, mode="bilinear", padding_mode="border", align_corners=True)
            feats.append(f_lvl.view(self.n_feats, -1).t())
        return torch.cat(feats, dim=-1)


class LegacyPyramidSDFNetwork(nn.Module):
    """Backward-compatible loader for pre-existing 4-level feature-pyramid checkpoints."""

    def __init__(self, d_hidden: int = 256, n_layers: int = 8, skip_in: Tuple[int, ...] = (4,)):
        super().__init__()
        self.skip_in = set(skip_in)
        self.grid_enc = _LegacyMultiResGrid()
        d_encoded = 3 + 16
        dims = [d_encoded] + [d_hidden] * n_layers + [1]
        self.n_layers = len(dims)
        self.mlp = nn.ModuleList()
        for l in range(self.n_layers - 1):
            in_dim = dims[l] + (d_encoded if l in self.skip_in else 0)
            lin = nn.Linear(in_dim, dims[l + 1])
            setattr(self, f"lin{l}", lin)
            self.mlp.append(lin)
        self.activation = nn.Softplus(beta=100.0)
        self.coarse_res = 64
        self.fine_res = 128
        self.hidden_dim = d_hidden
        self.num_layers = n_layers
        self.pe = ProgressiveFourierEncoding(n_freqs=6)

    @property
    def coarse_grid(self) -> nn.Parameter:
        return self.grid_enc.grids[2]

    @property
    def fine_grid(self) -> nn.Parameter:
        return self.grid_enc.grids[3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g_feat = self.grid_enc(x)
        x_in = torch.cat([x, g_feat], dim=-1)
        h = x_in
        for l in range(self.n_layers - 1):
            if l in self.skip_in:
                h = torch.cat([h, x_in], dim=-1) / math.sqrt(2.0)
            lin = getattr(self, f"lin{l}")
            h = lin(h)
            if l < self.n_layers - 2:
                h = self.activation(h)
        return h.squeeze(-1)

    def forward_with_fd_grad_and_laplacian(
        self, x: torch.Tensor, eps: float = 0.004
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_pts = x.shape[0]
        offsets = torch.tensor(
            [[0, 0, 0], [eps, 0, 0], [-eps, 0, 0], [0, eps, 0], [0, -eps, 0], [0, 0, eps], [0, 0, -eps]],
            dtype=x.dtype,
            device=x.device,
        )
        x_all = (x.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 3)
        f_all = self.forward(x_all).view(n_pts, 7)
        f0 = f_all[:, 0]
        inv_2eps = 0.5 / eps
        grad = torch.stack(
            [
                (f_all[:, 1] - f_all[:, 2]) * inv_2eps,
                (f_all[:, 3] - f_all[:, 4]) * inv_2eps,
                (f_all[:, 5] - f_all[:, 6]) * inv_2eps,
            ],
            dim=-1,
        )
        lap = (f_all[:, 1] + f_all[:, 2] + f_all[:, 3] + f_all[:, 4] + f_all[:, 5] + f_all[:, 6] - 6.0 * f0) / (
            eps * eps
        )
        return f0, grad, lap


def load_sdf_network_from_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """Load HybridSDFNetwork (HashGrid or Grid-only) or LegacyPyramidSDFNetwork cleanly."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SDF checkpoint not found: {ckpt_path}")
    dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = ckpt["model_state_dict"]

    if "coarse_grid" in sd:
        has_hash = bool(ckpt.get("use_hash_grid", "hash_enc.embeddings" in sd))
        net = HybridSDFNetwork(
            coarse_res=int(ckpt.get("coarse_res", sd["coarse_grid"].shape[-1])),
            fine_res=int(ckpt.get("fine_res", sd["fine_grid"].shape[-1])),
            hidden_dim=int(ckpt.get("hidden_dim", 160)),
            num_layers=int(ckpt.get("num_layers", 5)),
            n_freqs=int(ckpt.get("n_freqs", 6)),
            residual_scale=float(ckpt.get("residual_scale", 0.22)),
            use_hash_grid=has_hash,
            hash_resolutions=tuple(ckpt.get("hash_resolutions", (128, 256, 384, 512, 768))),
            hash_table_size=int(ckpt.get("hash_table_size", 262144)),
            hash_feat_dim=int(ckpt.get("hash_feat_dim", 2)),
        ).to(dev)
        net.load_state_dict(sd, strict=True)
    else:
        net = LegacyPyramidSDFNetwork().to(dev)
        net.load_state_dict(sd, strict=False)
    net.eval()
    return net


def build_imls_grids(
    pts_norm: np.ndarray,
    normals_norm: np.ndarray,
    coarse_res: int = 64,
    fine_res: int = 160,
    imls_knn: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct initial coarse_res^3 and narrow-band fine_res^3 IMLS signed distance grids."""
    tree = cKDTree(pts_norm)

    lin_c = np.linspace(-1.0, 1.0, coarse_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(lin_c, lin_c, lin_c, indexing="ij")
    q_c = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    dists_c, idx_c = tree.query(q_c, k=imls_knn, workers=-1)
    sigma_c = np.maximum(dists_c[:, 2:3], 1e-4)
    w_c = np.exp(-0.5 * (dists_c / sigma_c) ** 2).astype(np.float32)
    w_c /= np.sum(w_c, axis=-1, keepdims=True) + 1e-12

    p_nn_c = pts_norm[idx_c]
    n_nn_c = normals_norm[idx_c]
    proj_c = np.sum((q_c[:, None, :] - p_nn_c) * n_nn_c, axis=-1)
    sdf_coarse = np.sum(w_c * proj_c, axis=-1).reshape(coarse_res, coarse_res, coarse_res).astype(np.float32)

    c_tensor = torch.from_numpy(sdf_coarse).unsqueeze(0).unsqueeze(0)
    f_up = (
        F.interpolate(c_tensor, size=(fine_res, fine_res, fine_res), mode="trilinear", align_corners=True)[0, 0]
        .numpy()
        .astype(np.float32)
    )

    lin_f = np.linspace(-1.0, 1.0, fine_res, dtype=np.float32)
    narrow_mask = np.abs(f_up) <= 0.08
    nz_i, nz_j, nz_k = np.where(narrow_mask)
    q_f = np.stack([lin_f[nz_i], lin_f[nz_j], lin_f[nz_k]], axis=-1)

    chunk = 60000
    sdf_f_vals = np.empty((len(q_f),), dtype=np.float32)
    for s in range(0, len(q_f), chunk):
        e = min(len(q_f), s + chunk)
        qc = q_f[s:e]
        d_f, ix_f = tree.query(qc, k=imls_knn, workers=-1)
        sig_f = np.maximum(d_f[:, 2:3], 1e-4)
        wf = np.exp(-0.5 * (d_f / sig_f) ** 2).astype(np.float32)
        wf /= np.sum(wf, axis=-1, keepdims=True) + 1e-12
        pf = pts_norm[ix_f]
        nf = normals_norm[ix_f]
        prf = np.sum((qc[:, None, :] - pf) * nf, axis=-1)
        sdf_f_vals[s:e] = np.sum(wf * prf, axis=-1)

    f_up[nz_i, nz_j, nz_k] = sdf_f_vals
    return sdf_coarse, f_up
