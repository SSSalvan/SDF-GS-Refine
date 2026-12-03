"""Stage 1 runner: MVC T=0.5 sampling + IMLS grids + HybridSDFNetwork training."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from sdfgs.cameras import load_cameras_json
from sdfgs.gaussian import GaussianModel
from sdfgs.optimize import set_random_seed, train_sdf_stage1
from sdfgs.sampling import (
    SupervisionDataset,
    build_imls_supervision_dataset,
    extract_mvc_point_cloud,
)


def _load_yaml(cfg_path: str | Path) -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_stage1_from_config(
    cfg_path: str | Path,
    resume_override: Optional[bool] = None,
    seed_override: Optional[int] = None,
    stage1_iters_override: Optional[int] = None,
    w_normal_override: Optional[float] = None,
    mvc_thresh_mm_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Stage 1 MVC extraction and HybridSDFNetwork training from a scan YAML config."""
    cfg = _load_yaml(cfg_path)
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    set_random_seed(seed)

    paths = cfg.get("paths", {})
    sampling_cfg = cfg.get("sampling", {})
    model_cfg = cfg.get("model", {})
    s1_cfg = cfg.get("stage1", {})

    out_dir = Path(paths.get("output_dir", f"outputs/{cfg.get('scan_name', 'scan')}"))
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "supervision_cache.npz"

    if cache_path.is_file() and (resume_override or False):
        dataset = SupervisionDataset.from_npz(cache_path)
    else:
        ply_path = Path(paths["ply_path"])
        cam_path = Path(paths["cameras_json"])
        if not ply_path.is_file():
            raise FileNotFoundError(f"Pretrained 3DGS PLY not found: {ply_path}")
        if not cam_path.is_file():
            raise FileNotFoundError(f"COLMAP cameras.json not found: {cam_path}")

        gaussians = GaussianModel.from_ply(ply_path)
        cameras = load_cameras_json(cam_path)

        mvc_thresh_mm = float(
            mvc_thresh_mm_override
            if mvc_thresh_mm_override is not None
            else sampling_cfg.get("mvc_thresh_mm", 2.5)
        )
        pts_w, nrm_w, rgb, free_w, free_d, stats = extract_mvc_point_cloud(
            model=gaussians,
            cameras=cameras,
            stride=int(sampling_cfg.get("stride", 4)),
            tau_surface=float(sampling_cfg.get("tau_surface", 0.5)),
            tau_freespace=float(sampling_cfg.get("tau_freespace", 0.9)),
            min_consistent_views=int(sampling_cfg.get("min_consistent_views", 2)),
            rel_depth_tol=float(sampling_cfg.get("rel_depth_tol", 0.015)),
            normal_cos_tol=float(sampling_cfg.get("normal_cos_tol", 0.5)),
            cameras_npz_path=paths.get("cameras_npz") or None,
            plane_mat_path=paths.get("plane_mat") or None,
            mvc_thresh_mm=mvc_thresh_mm,
        )
        dataset = build_imls_supervision_dataset(
            pts_world=pts_w,
            normals_world=nrm_w,
            colors_rgb=rgb,
            free_pts_world=free_w,
            free_dist_world=free_d,
            num_band_samples=int(sampling_cfg.get("num_band_samples", 450000)),
            imls_knn=int(sampling_cfg.get("imls_knn", 16)),
            seed=seed,
        )
        dataset.save_npz(cache_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    iterations = int(
        stage1_iters_override if stage1_iters_override is not None else s1_cfg.get("iterations", 3500)
    )
    w_normal = float(
        w_normal_override if w_normal_override is not None else s1_cfg.get("w_normal", 2.5)
    )

    sdf_net, history = train_sdf_stage1(
        dataset=dataset,
        checkpoint_dir=ckpt_dir,
        log_dir=log_dir,
        coarse_res=int(model_cfg.get("coarse_res", 64)),
        fine_res=int(model_cfg.get("fine_res", 224)),
        hidden_dim=int(model_cfg.get("hidden_dim", 160)),
        num_layers=int(model_cfg.get("num_layers", 5)),
        n_freqs=int(model_cfg.get("n_freqs", 6)),
        residual_scale=float(model_cfg.get("residual_scale", 0.22)),
        use_hash_grid=bool(model_cfg.get("use_hash_grid", True)),
        iterations=iterations,
        lr_mlp=float(s1_cfg.get("lr_mlp", 5e-4)),
        lr_grid=float(s1_cfg.get("lr_grid", 1e-4)),
        w_surf=float(s1_cfg.get("w_surf", 15.0)),
        w_imls=float(s1_cfg.get("w_imls", 10.0)),
        w_normal=w_normal,
        w_eikonal=float(s1_cfg.get("w_eikonal", 0.5)),
        w_free=float(s1_cfg.get("w_free", 2.0)),
        w_lap=float(s1_cfg.get("w_lap", 0.05)),
        resume=bool(resume_override) if resume_override is not None else False,
        seed=seed,
        device=device,
    )
    return {
        "checkpoint": str(ckpt_dir / "sdf_stage1_final.pt"),
        "supervision_cache": str(cache_path),
        "history": history,
        "model": sdf_net,
    }
