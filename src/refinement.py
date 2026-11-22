"""
Stage 2 Anchor-Regularized Joint SDF-Gaussian Refinement (`refinement.py`).

Preserves ArgonHigh `refine_joint_sdf_gaussians` while staying compatible
with the unified `GaussianModel` and `HybridSDFNetwork` modules.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .gaussian import GaussianModel, quat_to_rotmat_torch
from .optimize import set_random_seed
from .sampling import SupervisionDataset
from .sdf import HybridSDFNetwork


def refine_joint_sdf_gaussians(
    sdf_net: HybridSDFNetwork,
    gaussian_model: GaussianModel,
    dataset: SupervisionDataset,
    checkpoint_dir: str | Path,
    log_dir: str | Path,
    iterations: int = 800,
    batch_gaussians: int = 16384,
    batch_surface: int = 8192,
    lr_sdf: float = 1e-4,
    lr_gauss_xyz: float = 2e-4,
    lr_gauss_rot: float = 5e-4,
    lr_gauss_scale: float = 1e-4,
    surface_band_norm: float = 0.035,
    max_xyz_drift_norm: float = 0.008,
    w_pull_sdf: float = 10.0,
    w_align_normal: float = 2.0,
    w_flat_scale: float = 0.5,
    w_trust_anchor: float = 25.0,
    log_every: int = 100,
    save_every: int = 200,
    resume: bool = False,
    resume_from: Optional[str | Path] = None,
    seed: int = 42,
) -> Tuple[HybridSDFNetwork, GaussianModel, List[Dict[str, float]]]:
    """Execute Stage 2 Coupled SDF-Gaussian Refinement with trust-region protection."""
    set_random_seed(seed)
    dev = sdf_net.coarse_grid.device
    checkpoint_dir = Path(checkpoint_dir)
    log_dir = Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    center_t = torch.from_numpy(dataset.center).to(dev)
    scale_norm = float(dataset.scale_norm)

    xyz_world_0 = gaussian_model.positions.detach().clone().to(dev)
    xyz_norm_0 = (xyz_world_0 - center_t.unsqueeze(0)) / scale_norm
    scales_0 = gaussian_model.scales.detach().clone().to(dev)
    quats_0 = gaussian_model.quats.detach().clone().to(dev)
    opacity_0 = gaussian_model.opacity.detach().clone().to(dev)

    with torch.no_grad():
        in_box = torch.all(torch.abs(xyz_norm_0) <= 0.95, dim=-1)
        sdf_init = torch.full((xyz_norm_0.shape[0],), 1.0, device=dev)
        box_idx = torch.where(in_box)[0]
        for s in range(0, box_idx.numel(), 32768):
            b_i = box_idx[s : s + 32768]
            sdf_init[b_i] = torch.abs(sdf_net(xyz_norm_0[b_i]))
        active_mask = in_box & (sdf_init <= surface_band_norm) & (opacity_0 >= 0.10)
        active_idx = torch.where(active_mask)[0]

    print(
        f"[Stage 2] Active surface-band Gaussians for coupled refinement: "
        f"{active_idx.numel():,} / {xyz_norm_0.shape[0]:,} (band={surface_band_norm})",
        flush=True,
    )
    if active_idx.numel() == 0:
        return sdf_net, gaussian_model, []

    n_act = active_idx.numel()
    delta_xyz = torch.zeros((n_act, 3), dtype=torch.float32, device=dev, requires_grad=True)
    delta_log_s = torch.zeros((n_act, 3), dtype=torch.float32, device=dev, requires_grad=True)
    delta_quat = torch.zeros((n_act, 4), dtype=torch.float32, device=dev, requires_grad=True)

    xyz_act_0 = xyz_norm_0[active_idx]
    s_act_0 = scales_0[active_idx]
    q_act_0 = quats_0[active_idx]
    op_act_0 = opacity_0[active_idx]
    min_axis_0 = torch.argmin(s_act_0, dim=-1)

    pts_surf_t = torch.from_numpy(dataset.pts_norm).to(dev)
    nrm_surf_t = torch.from_numpy(dataset.normals_norm).to(dev)
    q_band_t = torch.from_numpy(dataset.q_band_norm).to(dev)
    sdf_band_t = torch.from_numpy(dataset.sdf_band_norm).to(dev)

    optimizer = torch.optim.AdamW(
        [
            {"params": sdf_net.mlp.parameters(), "lr": lr_sdf, "weight_decay": 1e-5},
            {"params": [sdf_net.fine_grid], "lr": lr_sdf * 0.5, "weight_decay": 0.0},
            {"params": [delta_xyz], "lr": lr_gauss_xyz, "weight_decay": 0.0},
            {"params": [delta_quat], "lr": lr_gauss_rot, "weight_decay": 0.0},
            {"params": [delta_log_s], "lr": lr_gauss_scale, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(iterations, 1), eta_min=lr_sdf * 0.1
    )

    start_iter = 1
    history: List[Dict[str, float]] = []
    resume_ckpt: Optional[Path] = None
    if resume_from is not None and Path(resume_from).exists():
        resume_ckpt = Path(resume_from)
    elif resume and (checkpoint_dir / "sdf_stage2_latest.pt").exists():
        resume_ckpt = checkpoint_dir / "sdf_stage2_latest.pt"

    if resume_ckpt is not None:
        ckpt_data = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        sdf_net.load_state_dict(ckpt_data["model_state_dict"])
        if "delta_xyz" in ckpt_data and ckpt_data["delta_xyz"].shape == delta_xyz.shape:
            with torch.no_grad():
                delta_xyz.copy_(ckpt_data["delta_xyz"].to(dev))
                delta_log_s.copy_(ckpt_data["delta_log_s"].to(dev))
                delta_quat.copy_(ckpt_data["delta_quat"].to(dev))
        if "optimizer_state_dict" in ckpt_data:
            optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt_data:
            scheduler.load_state_dict(ckpt_data["scheduler_state_dict"])
        start_iter = int(ckpt_data.get("iteration", 0)) + 1
        history = list(ckpt_data.get("history", []))

    t0 = time.time()
    for it in range(start_iter, iterations + 1):
        idx_g = torch.randint(0, n_act, (min(batch_gaussians, n_act),), device=dev)
        idx_s = torch.randint(0, pts_surf_t.shape[0], (batch_surface,), device=dev)
        idx_b = torch.randint(0, q_band_t.shape[0], (batch_surface,), device=dev)

        d_xyz = max_xyz_drift_norm * torch.tanh(delta_xyz[idx_g])
        xyz_g = xyz_act_0[idx_g] + d_xyz
        d_ls = 0.25 * torch.tanh(delta_log_s[idx_g])
        s_g = s_act_0[idx_g] * torch.exp(d_ls)
        q_g = F.normalize(q_act_0[idx_g] + 0.15 * torch.tanh(delta_quat[idx_g]), dim=-1)
        R_g = quat_to_rotmat_torch(q_g)
        b_arange = torch.arange(idx_g.shape[0], device=dev)
        n_g = R_g[b_arange, :, min_axis_0[idx_g]]

        f_g, grad_g, _ = sdf_net.forward_with_fd_grad_and_laplacian(xyz_g, eps=0.0035)
        n_sdf_g = F.normalize(grad_g, dim=-1)

        w_op = op_act_0[idx_g]
        loss_pull = torch.mean(w_op * torch.abs(f_g))
        cos_align = torch.abs(torch.sum(n_g * n_sdf_g, dim=-1))
        loss_align = torch.mean(w_op * (1.0 - cos_align))

        s_min_g = s_g[b_arange, min_axis_0[idx_g]]
        s_max_g = torch.max(s_g, dim=-1).values
        loss_flat = torch.mean(s_min_g / (s_max_g.detach() + 1e-6))

        loss_anchor = (
            torch.mean(d_xyz ** 2)
            + 0.2 * torch.mean(d_ls ** 2)
            + 0.2 * torch.mean((q_g - q_act_0[idx_g]) ** 2)
        )

        x_s = pts_surf_t[idx_s]
        n_s = nrm_surf_t[idx_s]
        f_s, grad_s, lap_s = sdf_net.forward_with_fd_grad_and_laplacian(x_s, eps=0.0035)
        n_pred_s = F.normalize(grad_s, dim=-1)

        loss_sdf_surf = torch.mean(torch.abs(f_s)) + 0.2 * torch.mean(1.0 - torch.sum(n_pred_s * n_s, dim=-1))
        loss_sdf_band = F.smooth_l1_loss(sdf_net(q_band_t[idx_b]), sdf_band_t[idx_b], beta=0.003)
        loss_eik = torch.mean((torch.norm(grad_s, dim=-1) - 1.0) ** 2) + 0.5 * torch.mean(
            (torch.norm(grad_g, dim=-1) - 1.0) ** 2
        )
        loss_lap = torch.mean(torch.abs(lap_s))

        loss_total = (
            w_pull_sdf * loss_pull
            + w_align_normal * loss_align
            + w_flat_scale * loss_flat
            + w_trust_anchor * loss_anchor
            + 15.0 * loss_sdf_surf
            + 10.0 * loss_sdf_band
            + 0.5 * loss_eik
            + 0.03 * loss_lap
        )

        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(sdf_net.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if it % log_every == 0 or it == 1 or it == iterations:
            with torch.no_grad():
                mean_drift_norm = float(torch.norm(max_xyz_drift_norm * torch.tanh(delta_xyz), dim=-1).mean().item())
                mean_sdf_res = float(torch.abs(f_g).mean().item())
                mean_cos = float(cos_align.mean().item())
            history.append(
                {
                    "iter": int(it),
                    "loss_total": float(loss_total.item()),
                    "loss_pull": float(loss_pull.item()),
                    "loss_align": float(loss_align.item()),
                    "loss_sdf_surf": float(loss_sdf_surf.item()),
                    "mean_gaussian_sdf_residual": mean_sdf_res,
                    "mean_normal_Alignment_cos": mean_cos,
                    "mean_xyz_drift_norm": mean_drift_norm,
                    "elapsed_sec": float(time.time() - t0),
                }
            )

        if save_every > 0 and (it % save_every == 0 or it == iterations):
            tmp_ckpt = checkpoint_dir / "sdf_stage2_latest.tmp.pt"
            latest_ckpt = checkpoint_dir / "sdf_stage2_latest.pt"
            torch.save(
                {
                    "model_state_dict": sdf_net.state_dict(),
                    "delta_xyz": delta_xyz.detach().cpu(),
                    "delta_log_s": delta_log_s.detach().cpu(),
                    "delta_quat": delta_quat.detach().cpu(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "center": dataset.center,
                    "scale_norm": dataset.scale_norm,
                    "coarse_res": int(sdf_net.coarse_grid.shape[-1]),
                    "fine_res": int(sdf_net.fine_grid.shape[-1]),
                    "hidden_dim": int(sdf_net.hidden_dim),
                    "num_layers": int(sdf_net.num_layers),
                    "n_freqs": int(sdf_net.pe.n_freqs),
                    "residual_scale": float(sdf_net.residual_scale),
                    "use_hash_grid": bool(sdf_net.use_hash_grid),
                    "iteration": int(it),
                    "history": history,
                },
                tmp_ckpt,
            )
            tmp_ckpt.replace(latest_ckpt)

    with torch.no_grad():
        d_xyz_final = max_xyz_drift_norm * torch.tanh(delta_xyz)
        xyz_norm_refined = xyz_norm_0.clone()
        xyz_norm_refined[active_idx] = xyz_act_0 + d_xyz_final
        xyz_world_refined = xyz_norm_refined * scale_norm + center_t.unsqueeze(0)
        scales_refined = scales_0.clone()
        scales_refined[active_idx] = s_act_0 * torch.exp(0.25 * torch.tanh(delta_log_s))
        quats_refined = quats_0.clone()
        quats_refined[active_idx] = F.normalize(q_act_0 + 0.15 * torch.tanh(delta_quat), dim=-1)
        gaussian_model.update_parameters(xyz=xyz_world_refined, scales=scales_refined, quats=quats_refined)

    ckpt_sdf = checkpoint_dir / "sdf_stage2_refined.pt"
    torch.save(
        {
            "model_state_dict": sdf_net.state_dict(),
            "center": dataset.center,
            "scale_norm": dataset.scale_norm,
            "coarse_res": int(sdf_net.coarse_grid.shape[-1]),
            "fine_res": int(sdf_net.fine_grid.shape[-1]),
            "hidden_dim": int(sdf_net.hidden_dim),
            "num_layers": int(sdf_net.num_layers),
            "n_freqs": int(sdf_net.pe.n_freqs),
            "residual_scale": float(sdf_net.residual_scale),
            "use_hash_grid": bool(sdf_net.use_hash_grid),
            "iteration": int(iterations),
            "history": history,
        },
        ckpt_sdf,
    )
    gaussian_model.save_ply(checkpoint_dir / "gaussians_stage2_refined.ply")
    with open(log_dir / "stage2_refinement_log.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return sdf_net, gaussian_model, history
