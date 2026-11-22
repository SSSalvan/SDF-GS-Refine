"""Mesh extraction runner: 480^3 Marching Cubes + Newton-Raphson + Visibility Trimming."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from sdfgs.mesh import extract_sdf_mesh
from sdfgs.nba_sdf import NBASDFConfig, extract_nba_sdf_mesh
from sdfgs.sampling import SupervisionDataset
from sdfgs.sdf import load_sdf_network_from_checkpoint


def _load_yaml(cfg_path: str | Path) -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_extract_mesh_from_config(
    cfg_path: str | Path,
    stage_mode: str = "auto",
    grid_res_override: Optional[int] = None,
    use_nba_sdf: bool = False,
) -> Dict[str, Any]:
    """Extract high-resolution triangle mesh from Stage 1 or Stage 2 HybridSDF checkpoint."""
    cfg = _load_yaml(cfg_path)
    scan_name = str(cfg.get("scan_name", f"scan{cfg.get('scan_id', 24)}"))
    paths = cfg.get("paths", {})
    mesh_cfg = cfg.get("mesh", {})

    out_dir = Path(paths.get("output_dir", f"outputs/{scan_name}"))
    ckpt_dir = out_dir / "checkpoints"
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "supervision_cache.npz"

    s2_ckpt = ckpt_dir / "sdf_stage2_refined.pt"
    s1_ckpt = ckpt_dir / "sdf_stage1_final.pt"
    if stage_mode == "stage2" or (stage_mode == "auto" and s2_ckpt.is_file()):
        ckpt_path = s2_ckpt
        stage_tag = "stage2"
    else:
        ckpt_path = s1_ckpt
        stage_tag = "stage1"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"SDF checkpoint not found: {ckpt_path}")
    if not cache_path.is_file():
        raise FileNotFoundError(f"Supervision cache not found: {cache_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sdf_net = load_sdf_network_from_checkpoint(ckpt_path, device=device)
    dataset = SupervisionDataset.from_npz(cache_path)

    resolution = int(
        grid_res_override if grid_res_override is not None else mesh_cfg.get("resolution", 480)
    )
    out = extract_sdf_mesh(
        sdf_net=sdf_net,
        dataset=dataset,
        mesh_dir=mesh_dir,
        scan_name=scan_name,
        stage_tag=stage_tag,
        resolution=resolution,
        coarse_grid_res=int(mesh_cfg.get("coarse_grid_res", 80)),
        newton_steps=int(mesh_cfg.get("newton_steps", 5)),
        imls_refine_steps=int(mesh_cfg.get("imls_refine_steps", 2)),
        visibility_max_dist_norm=float(mesh_cfg.get("visibility_max_dist_norm", 0.032)),
        min_component_ratio=float(mesh_cfg.get("min_component_ratio", 0.03)),
        taubin_iterations=int(mesh_cfg.get("taubin_iterations", 3)),
    )

    if use_nba_sdf:
        raw_ply = Path(str(out["raw_manifold_ply"]))
        nba_cfg = NBASDFConfig(
            use_anisotropic_normal_bilateral=False,
            normal_bilateral_gamma=0.0,
            alpha_nrm=1.6,
            use_surfel_fusion=False,
            use_bilateral_normal_denoise=False,
        )
        nba_mesh, nba_stats = extract_nba_sdf_mesh(
            raw_mesh_or_path=raw_ply,
            sdf_net=sdf_net,
            dataset=dataset,
            cfg=nba_cfg,
        )
        nba_path = mesh_dir / f"{scan_name}_{stage_tag}_nba_sdf_v2.ply"
        nba_mesh.export(str(nba_path))
        out["nba_sdf_v2_ply"] = str(nba_path)
        out["nba_sdf_v2_stats"] = nba_stats

    return out
