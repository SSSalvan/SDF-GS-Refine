"""Official DTU MVS evaluation runner using leakage-free camera Sim(3) alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from sdfgs.cameras import compute_colmap_to_dtu_sim3, load_cameras_json
from sdfgs.evaluation import (
    THESIS_HISTORICAL_BASELINES,
    evaluate_dtu_point_cloud,
    evaluate_mesh_on_dtu,
    load_dtu_gt_points,
)
from sdfgs.sampling import SupervisionDataset


def _load_yaml(cfg_path: str | Path) -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_evaluate_from_config(cfg_path: str | Path) -> Dict[str, Any]:
    """Evaluate extracted meshes and MVC point cloud on the official DTU protocol."""
    cfg = _load_yaml(cfg_path)
    scan_id = int(cfg.get("scan_id", 24))
    scan_name = str(cfg.get("scan_name", f"scan{scan_id}"))
    paths = cfg.get("paths", {})

    out_dir = Path(paths.get("output_dir", f"outputs/{scan_name}"))
    mesh_dir = out_dir / "meshes"
    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    cam_path = Path(paths["cameras_json"])
    npz_path = Path(paths["cameras_npz"])
    gt_path = Path(paths["gt_ply"])
    obs_mask = paths.get("obs_mask") or None
    plane_mat = paths.get("plane_mat") or None

    cameras = load_cameras_json(cam_path)
    sim3_scale, sim3_R, sim3_t, sim3_diag = compute_colmap_to_dtu_sim3(cameras, npz_path)
    gt_pts = load_dtu_gt_points(gt_path)

    results: Dict[str, Any] = {}
    candidates = [
        ("SDF-GS Refine (Stage 1 Metric)", mesh_dir / f"{scan_name}_stage1_visible_metric.ply"),
        ("SDF-GS Refine (Stage 2 Metric)", mesh_dir / f"{scan_name}_stage2_visible_metric.ply"),
        ("SDF-GS Refine (Final Viz)", mesh_dir / f"{scan_name}_stage2_postprocessed_viz.ply"),
        ("SDF-GS Refine v2 (CD-Proj + PF-AAST)", mesh_dir / f"{scan_name}_stage2_nba_sdf_v2.ply"),
    ]
    for label, m_path in candidates:
        if m_path.is_file():
            results[label] = evaluate_mesh_on_dtu(
                mesh_or_path=m_path,
                sim3_scale=sim3_scale,
                sim3_R=sim3_R,
                sim3_t=sim3_t,
                gt_pts_dtu=gt_pts,
                obs_mask_path=obs_mask,
                plane_mat_path=plane_mat,
            )

    cache_path = out_dir / "supervision_cache.npz"
    if cache_path.is_file():
        ds = SupervisionDataset.from_npz(cache_path)
        pts_w = ds.denormalize(ds.surface_pts)
        pts_dtu = sim3_scale * (pts_w @ sim3_R.T) + sim3_t
        results["MVC Surface Cloud (T=0.5)"] = evaluate_dtu_point_cloud(
            data_pts_dtu=pts_dtu,
            gt_pts_dtu=gt_pts,
            obs_mask_path=obs_mask,
            plane_mat_path=plane_mat,
        )

    payload = {
        "scan_id": scan_id,
        "scan_name": scan_name,
        "sim3_scale_mm_per_unit": float(sim3_scale),
        "sim3_diagnostics": sim3_diag,
        "results": results,
        "historical_reference": THESIS_HISTORICAL_BASELINES.get(scan_name, {}),
        "figures": {},
    }
    out_json = eval_dir / f"dtu_evaluation_{scan_name}.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload
