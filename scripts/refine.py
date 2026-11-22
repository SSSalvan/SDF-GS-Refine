"""Stage 2 runner: Trust-Region Coupled Refinement of HybridSDFNetwork and 3DGS."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from sdfgs.gaussian import GaussianModel
from sdfgs.optimize import set_random_seed
from sdfgs.refinement import refine_joint_sdf_gaussians
from sdfgs.sampling import SupervisionDataset
from sdfgs.sdf import load_sdf_network_from_checkpoint


def _load_yaml(cfg_path: str | Path) -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_stage2_from_config(
    cfg_path: str | Path,
    resume_override: Optional[bool] = None,
    seed_override: Optional[int] = None,
    stage2_iters_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Stage 2 Trust-Region Coupled Refinement from a scan YAML config."""
    cfg = _load_yaml(cfg_path)
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    set_random_seed(seed)

    paths = cfg.get("paths", {})
    s2_cfg = cfg.get("stage2", {})

    out_dir = Path(paths.get("output_dir", f"outputs/{cfg.get('scan_name', 'scan')}"))
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    s1_ckpt = ckpt_dir / "sdf_stage1_final.pt"
    cache_path = out_dir / "supervision_cache.npz"

    if not s1_ckpt.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {s1_ckpt}")
    if not cache_path.is_file():
        raise FileNotFoundError(f"Supervision cache not found: {cache_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sdf_net = load_sdf_network_from_checkpoint(s1_ckpt, device=device)
    dataset = SupervisionDataset.from_npz(cache_path)
    gaussians = GaussianModel.from_ply(paths["ply_path"])

    iterations = int(
        stage2_iters_override if stage2_iters_override is not None else s2_cfg.get("iterations", 1000)
    )
    sdf_net, gaussians_refined, history = refine_joint_sdf_gaussians(
        sdf_net=sdf_net,
        gaussian_model=gaussians,
        dataset=dataset,
        checkpoint_dir=ckpt_dir,
        log_dir=log_dir,
        iterations=iterations,
        surface_band_norm=float(s2_cfg.get("surface_band_norm", 0.025)),
        max_xyz_drift_norm=float(s2_cfg.get("max_xyz_drift_norm", 0.008)),
        w_pull_sdf=float(s2_cfg.get("w_pull_sdf", 10.0)),
        w_align_normal=float(s2_cfg.get("w_align_normal", 2.0)),
        w_trust_anchor=float(s2_cfg.get("w_trust_anchor", 25.0)),
        resume=bool(resume_override) if resume_override is not None else False,
        seed=seed,
    )
    return {
        "checkpoint": str(ckpt_dir / "sdf_stage2_refined.pt"),
        "gaussians_ply": str(ckpt_dir / "gaussians_stage2_refined.ply"),
        "history": history,
        "model": sdf_net,
    }
