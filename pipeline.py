"""Command-line entry point for the SDF-GS Refine pipeline.

Executes the full post-hoc Hybrid SDF reconstruction pipeline documented in the thesis:
  1. Stage 1: Ray-Gaussian transmittance crossing (T = 0.5) + MVC filtering (tau = 2.5 mm)
              + HybridSDFNetwork (64^3/224^3 IMLS + 5-level HashGrid 128..768 + 5x160 MLP)
  2. Stage 2: Trust-Region Coupled Refinement (1,000 iterations)
  3. Mesh Extraction: 480^3 Marching Cubes + 5-step Newton-Raphson + camera visibility trimming
                      (optional --nba_sdf flag runs the CD-Proj + PF-AAST v2 extractor)
  4. Official DTU Evaluation: Leakage-free analytic camera Sim(3) (scale_mat_0 + ObsMask)

Usage:
    python pipeline.py --scan 24 --stage1_iters 3500 --stage2_iters 1000 --grid_res 480
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent
for _p in (_ROOT_DIR / "src", _ROOT_DIR / "scripts", _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate import run_evaluate_from_config
from extract_mesh import run_extract_mesh_from_config
from refine import run_stage2_from_config
from train import run_stage1_from_config


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SDF-GS Refine: Hybrid Signed Distance Field for Mesh Extraction from 3DGS."
    )
    parser.add_argument(
        "--scan",
        type=int,
        default=24,
        choices=[24, 37, 105],
        help="DTU scan ID (default: 24)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to custom scan YAML config (overrides configs/scan<ID>.yaml)",
    )
    parser.add_argument(
        "--stage1_iters",
        type=int,
        default=3500,
        help="Stage 1 HybridSDFNetwork training iterations (default: 3500)",
    )
    parser.add_argument(
        "--stage2_iters",
        type=int,
        default=1000,
        help="Stage 2 Trust-Region Coupled Refinement iterations (default: 1000)",
    )
    parser.add_argument(
        "--grid_res",
        type=int,
        default=480,
        help="Marching Cubes extraction resolution (default: 480)",
    )
    parser.add_argument(
        "--w_normal",
        type=float,
        default=2.5,
        help="Weight for surface normal alignment loss in Stage 1 (default: 2.5)",
    )
    parser.add_argument(
        "--mvc_thresh",
        type=float,
        default=2.5,
        help="Multi-view consistency depth tolerance tau_MVC in mm (default: 2.5)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    parser.add_argument("--resume", action="store_true", help="Resume from cached supervision/checkpoints")
    parser.add_argument("--skip_stage1", action="store_true", help="Skip Stage 1 training")
    parser.add_argument("--skip_stage2", action="store_true", help="Skip Stage 2 refinement")
    parser.add_argument("--skip_eval", action="store_true", help="Skip DTU evaluation")
    parser.add_argument(
        "--nba_sdf",
        action="store_true",
        help="Also run experimental v2 post-hoc extractor (CD-Proj + PF-AAST) from sdfgs.nba_sdf",
    )
    return parser


def main_cli(argv: list[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config) if args.config else (_ROOT_DIR / "configs" / f"scan{args.scan}.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Scan config not found: {cfg_path}")

    print(f"=== SDF-GS Refine Pipeline | Scan {args.scan} | Config: {cfg_path} ===")

    if not args.skip_stage1:
        print("[1/4] Stage 1: MVC T=0.5 Sampling + HybridSDFNetwork Training")
        run_stage1_from_config(
            cfg_path=cfg_path,
            resume_override=args.resume,
            seed_override=args.seed,
            stage1_iters_override=args.stage1_iters,
            w_normal_override=args.w_normal,
            mvc_thresh_mm_override=args.mvc_thresh,
        )

    if not args.skip_stage2:
        print("[2/4] Stage 2: Trust-Region Coupled Refinement")
        run_stage2_from_config(
            cfg_path=cfg_path,
            resume_override=args.resume,
            seed_override=args.seed,
            stage2_iters_override=args.stage2_iters,
        )

    print(f"[3/4] Mesh Extraction ({args.grid_res}^3 Marching Cubes + Newton-Raphson + Visibility Trim)")
    run_extract_mesh_from_config(
        cfg_path=cfg_path,
        stage_mode="stage1" if args.skip_stage2 else "auto",
        grid_res_override=args.grid_res,
        use_nba_sdf=args.nba_sdf,
    )

    if not args.skip_eval:
        print("[4/4] Official DTU Evaluation (Camera Sim(3) scale_mat_0 + ObsMask)")
        run_evaluate_from_config(cfg_path=cfg_path)

    print("=== Pipeline finished successfully ===")


if __name__ == "__main__":
    main_cli()
