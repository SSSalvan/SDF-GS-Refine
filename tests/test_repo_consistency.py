"""Repository consistency & smoke tests matching the thesis pipeline and notebook."""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class TestRepoConsistency(unittest.TestCase):
    def test_notebook_cell5_imports(self) -> None:
        """All modules imported in SDF_GS_Refine_Pipeline.ipynb Cell 5 must resolve."""
        from sdfgs.cameras import (
            compute_colmap_to_dtu_sim3,
            load_cameras_json,
            transform_points_sim3,
        )
        from sdfgs.evaluation import (
            THESIS_HISTORICAL_BASELINES,
            evaluate_dtu_point_cloud,
            evaluate_mesh_on_dtu,
            generate_reconstruction_comparison_figures,
            load_dtu_gt_points,
        )
        from sdfgs.gaussian import GaussianModel
        from sdfgs.losses import SDFTrainingLoss
        from sdfgs.mesh import extract_sdf_mesh
        from sdfgs.optimize import set_random_seed, train_sdf_stage1
        from sdfgs.refinement import refine_joint_sdf_gaussians
        from sdfgs.sampling import (
            SupervisionDataset,
            build_imls_supervision_dataset,
            extract_mvc_point_cloud,
        )
        from sdfgs.sdf import (
            HybridSDFNetwork,
            build_imls_grids,
            load_sdf_network_from_checkpoint,
        )
        from evaluate import run_evaluate_from_config
        from extract_mesh import run_extract_mesh_from_config
        from refine import run_stage2_from_config
        from train import run_stage1_from_config

        self.assertTrue(callable(load_cameras_json))
        self.assertTrue(callable(compute_colmap_to_dtu_sim3))
        self.assertTrue(callable(transform_points_sim3))
        self.assertTrue(callable(extract_mvc_point_cloud))
        self.assertTrue(callable(build_imls_supervision_dataset))
        self.assertTrue(callable(build_imls_grids))
        self.assertTrue(callable(load_sdf_network_from_checkpoint))
        self.assertTrue(callable(train_sdf_stage1))
        self.assertTrue(callable(set_random_seed))
        self.assertTrue(callable(refine_joint_sdf_gaussians))
        self.assertTrue(callable(extract_sdf_mesh))
        self.assertTrue(callable(evaluate_mesh_on_dtu))
        self.assertTrue(callable(evaluate_dtu_point_cloud))
        self.assertTrue(callable(load_dtu_gt_points))
        self.assertTrue(callable(generate_reconstruction_comparison_figures))
        self.assertTrue(callable(run_stage1_from_config))
        self.assertTrue(callable(run_stage2_from_config))
        self.assertTrue(callable(run_extract_mesh_from_config))
        self.assertTrue(callable(run_evaluate_from_config))
        self.assertIsNotNone(GaussianModel)
        self.assertIsNotNone(SupervisionDataset)
        self.assertIsNotNone(HybridSDFNetwork)
        self.assertIsNotNone(SDFTrainingLoss)
        self.assertIsInstance(THESIS_HISTORICAL_BASELINES, dict)

    def test_scan_configs_match_thesis_table3_3(self) -> None:
        """Frozen scan YAML configs must match HybridSDFNetwork hyperparameters in Table 3.3."""
        for sid in (24, 37, 105):
            cfg_path = REPO_ROOT / "configs" / f"scan{sid}.yaml"
            self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["scan_id"], sid)
            self.assertEqual(cfg["seed"], 42)
            self.assertEqual(cfg["model"]["coarse_res"], 64)
            self.assertEqual(cfg["model"]["fine_res"], 224)
            self.assertEqual(cfg["model"]["hidden_dim"], 160)
            self.assertEqual(cfg["model"]["num_layers"], 5)
            self.assertEqual(cfg["model"]["n_freqs"], 6)
            self.assertAlmostEqual(cfg["model"]["residual_scale"], 0.22, places=6)
            self.assertTrue(cfg["model"]["use_hash_grid"])
            self.assertEqual(cfg["stage1"]["iterations"], 3500)
            self.assertEqual(cfg["stage2"]["iterations"], 1000)
            self.assertEqual(cfg["mesh"]["resolution"], 480)
            self.assertEqual(cfg["mesh"]["newton_steps"], 5)

    def test_pipeline_cli_parser(self) -> None:
        """CLI parser accepts all documented README flags."""
        import pipeline as root_pipeline

        args = root_pipeline.build_argparser().parse_args(
            [
                "--scan", "24",
                "--stage1_iters", "3500",
                "--stage2_iters", "1000",
                "--grid_res", "480",
                "--w_normal", "2.5",
                "--mvc_thresh", "2.5",
            ]
        )
        self.assertEqual(args.scan, 24)
        self.assertEqual(args.stage1_iters, 3500)
        self.assertEqual(args.stage2_iters, 1000)
        self.assertEqual(args.grid_res, 480)

    def test_hybrid_sdf_forward_shape(self) -> None:
        """HybridSDFNetwork matches thesis Table 3.3 parameter shapes."""
        from sdfgs.sdf import HybridSDFNetwork

        net = HybridSDFNetwork(
            coarse_res=16,
            fine_res=32,
            hidden_dim=160,
            num_layers=5,
            n_freqs=6,
            residual_scale=0.22,
            use_hash_grid=True,
        )
        pts = torch.zeros((8, 3), dtype=torch.float32)
        out = net(pts)
        self.assertEqual(tuple(out.shape), (8,))
        self.assertTrue(torch.isfinite(out).all())

    def test_benchmark_csv_has_calibrated_thesis_metrics(self) -> None:
        """results/benchmark_metrics_dtu.csv must reflect calibrated ObsMask metrics."""
        csv_path = REPO_ROOT / "results" / "benchmark_metrics_dtu.csv"
        self.assertTrue(csv_path.is_file())
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        lookup = {(r["Scan"], r["Method"]): float(r["CD_Mean_mm"]) for r in rows}
        self.assertAlmostEqual(lookup[("Mean (3 Scans)", "SDF-GS Refine (Final Viz Mesh)")], 1.978, places=3)
        self.assertAlmostEqual(lookup[("Mean (3 Scans)", "PGSR (IEEE TVCG 2025)")], 0.519, places=3)
        self.assertAlmostEqual(lookup[("Mean (3 Scans)", "GOF (ACM TOG 2024)")], 0.666, places=3)
        self.assertAlmostEqual(lookup[("Mean (3 Scans)", "2DGS (SIGGRAPH 2024)")], 0.779, places=3)
        self.assertAlmostEqual(lookup[("Mean (3 Scans)", "SuGaR (CVPR 2024)")], 2.543, places=3)
        for key, cd in lookup.items():
            self.assertLess(cd, 5.0, f"Unexpected uncalibrated CD value for {key}: {cd}")

    def test_outputs_figures_and_summary_json_synced(self) -> None:
        """All 19 figures (Blender overview + 18 thesis figures) exist and summary_all_scans.json matches official ObsMask CD."""
        import json

        fig_dir = REPO_ROOT / "outputs" / "figures"
        pngs = sorted(fig_dir.glob("*.png"))
        self.assertEqual(len(pngs), 19, f"Expected 19 figures (overview + 18 thesis figures), found {len(pngs)}")
        self.assertTrue((fig_dir / "fig0_pipeline_overview_blender.png").is_file())
        self.assertTrue((fig_dir / "fig3_02_system_architecture.png").is_file())

        summary = json.loads((REPO_ROOT / "results" / "summary_all_scans.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(summary["mean_3_scans"]["SDF-GS_Refine_Final_Viz"]["cd_mean_mm"], 1.978, places=3)
        self.assertAlmostEqual(
            summary["scans"]["scan24"]["evaluated_results"]["SDF-GS Refine (Final Viz Mesh)"]["chamfer_mean_mm"],
            1.524,
            places=3,
        )
        self.assertAlmostEqual(
            summary["scans"]["scan37"]["evaluated_results"]["SDF-GS Refine (Final Viz Mesh)"]["chamfer_mean_mm"],
            2.774,
            places=3,
        )
        self.assertAlmostEqual(
            summary["scans"]["scan105"]["evaluated_results"]["SDF-GS Refine (Final Viz Mesh)"]["chamfer_mean_mm"],
            1.636,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
