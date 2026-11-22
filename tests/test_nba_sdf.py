"""Unit and integration tests for SDF-GS Refine & NBA-SDF v2."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import trimesh

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sdfgs import (
    GaussianModel,
    HybridSDFNetwork,
    NBASDFConfig,
    NormalBilateralAnisotropicField,
    ConsensusGatedCoupledRefiner,
    SDFNetwork,
    SupervisionDataset,
    extract_nba_sdf_mesh,
    load_sdf_network_from_checkpoint,
)


class TestNBASDFSuite(unittest.TestCase):
    def test_backward_compat_and_hashgrid_sdf(self) -> None:
        legacy = SDFNetwork(hidden_layers=3, hidden_width=32)
        pts = torch.randn(16, 3)
        out = legacy(pts)
        self.assertEqual(out.shape, (16,))

        for use_hash in (True, False):
            net = HybridSDFNetwork(
                coarse_res=8,
                fine_res=16,
                hidden_dim=32,
                num_layers=2,
                n_freqs=4,
                use_hash_grid=use_hash,
                hash_resolutions=(8, 16),
                hash_table_size=1024,
                hash_feat_dim=2,
            )
            f0, grad, lap = net.forward_with_fd_grad_and_laplacian(pts, eps=0.01)
            self.assertEqual(f0.shape, (16,))
            self.assertEqual(grad.shape, (16, 3))
            self.assertEqual(lap.shape, (16,))

            with tempfile.TemporaryDirectory() as tmpd:
                ckpt_p = Path(tmpd) / f"net_{use_hash}.pt"
                torch.save(
                    {
                        "model_state_dict": net.state_dict(),
                        "coarse_res": 8,
                        "fine_res": 16,
                        "hidden_dim": 32,
                        "num_layers": 2,
                        "n_freqs": 4,
                        "residual_scale": 0.22,
                        "use_hash_grid": use_hash,
                        "hash_resolutions": (8, 16),
                        "hash_table_size": 1024,
                        "hash_feat_dim": 2,
                    },
                    ckpt_p,
                )
                reloaded = load_sdf_network_from_checkpoint(ckpt_p, device="cpu")
                diff = (reloaded(pts) - f0).abs().max().item()
                self.assertLess(diff, 1e-5)

    def test_thin_parallel_plate_cross_surface_isolation(self) -> None:
        """Opposing plates at z = +0.02 and z = -0.02 must not mix under NBA-ISF."""
        gx, gy = np.meshgrid(np.linspace(-0.3, 0.3, 25), np.linspace(-0.3, 0.3, 25))
        xy = np.stack([gx.ravel(), gy.ravel()], axis=-1).astype(np.float32)
        z_plate = 0.02
        pts_top = np.column_stack([xy, np.full(len(xy), z_plate, dtype=np.float32)])
        pts_bot = np.column_stack([xy, np.full(len(xy), -z_plate, dtype=np.float32)])
        nrm_top = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(xy), 1))
        nrm_bot = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (len(xy), 1))

        pts = np.vstack([pts_top, pts_bot])
        nrms = np.vstack([nrm_top, nrm_bot])

        # Query slightly shifted off top plate (z = 0.022), true signed distance = +0.002
        q = np.array([[0.0, 0.0, 0.022], [0.05, -0.04, 0.018]], dtype=np.float32)
        q_n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        cfg_nba = NBASDFConfig(knn=32, alpha_tau=1.5, alpha_n=0.5, normal_gamma=4.0, denoise_normals_iters=0)
        field_nba = NormalBilateralAnisotropicField(pts, nrms, cfg_nba)
        res_nba = field_nba.evaluate(q, ref_normals=q_n)

        cfg_iso = NBASDFConfig(knn=32, alpha_tau=1.5, alpha_n=1.5, normal_gamma=0.0, denoise_normals_iters=0)
        field_iso = NormalBilateralAnisotropicField(pts, nrms, cfg_iso)
        res_iso = field_iso.evaluate(q, ref_normals=q_n)

        true_sdf = np.array([0.002, -0.002], dtype=np.float32)
        err_nba = float(np.max(np.abs(res_nba["f_nba"] - true_sdf)))
        err_iso = float(np.max(np.abs(res_iso["f_nba"] - true_sdf)))
        self.assertLess(err_nba, 1e-4)
        self.assertGreater(err_iso, err_nba * 5.0)
        self.assertGreater(float(np.min(res_nba["n_nba"][:, 2])), 0.999)

    def test_sharp_dihedral_corner_preservation(self) -> None:
        """90-degree dihedral corner: NBA-ISF prevents perpendicular wall pulling."""
        g1, g2 = np.meshgrid(np.linspace(0.0, 0.3, 25), np.linspace(-0.2, 0.2, 25))
        u, v = g1.ravel().astype(np.float32), g2.ravel().astype(np.float32)
        pts_x = np.column_stack([np.zeros_like(u), v, u])
        nrm_x = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(u), 1))
        pts_z = np.column_stack([u, v, np.zeros_like(u)])
        nrm_z = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(u), 1))

        pts = np.vstack([pts_x, pts_z])
        nrms = np.vstack([nrm_x, nrm_z])

        # Points on vertical wall very close to corner edge z=0.006 should have f=0 under NBA
        q = np.array([[0.0, 0.0, 0.006], [0.0, 0.05, 0.008]], dtype=np.float32)
        qn = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (2, 1))

        field_nba = NormalBilateralAnisotropicField(
            pts, nrms, NBASDFConfig(knn=24, normal_gamma=4.0, alpha_n=0.5, denoise_normals_iters=0)
        )
        field_iso = NormalBilateralAnisotropicField(
            pts, nrms, NBASDFConfig(knn=24, normal_gamma=0.0, alpha_n=1.5, denoise_normals_iters=0)
        )
        err_nba = float(np.mean(np.abs(field_nba.evaluate(q, ref_normals=qn)["f_nba"])))
        err_iso = float(np.mean(np.abs(field_iso.evaluate(q, ref_normals=qn)["f_nba"])))
        self.assertLess(err_nba, 1e-4)
        self.assertGreater(err_iso, err_nba * 10.0)

    def test_consensus_gated_floater_rejection(self) -> None:
        """Specular/isotropic floaters are rejected while aligned planar surfels pass."""
        rng = np.random.default_rng(7)
        th = rng.uniform(0, 2 * np.pi, 400)
        ph = np.arccos(rng.uniform(-1, 1, 400))
        n_mvc = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], axis=-1).astype(np.float32)
        p_mvc = (0.5 * n_mvc).astype(np.float32)

        ds = SupervisionDataset(
            pts_world=p_mvc, normals_world=n_mvc, colors_rgb=np.ones_like(p_mvc),
            center=np.zeros(3, dtype=np.float32), scale_norm=1.0,
            pts_norm=p_mvc, normals_norm=n_mvc,
            q_band_norm=p_mvc, sdf_band_norm=np.zeros(len(p_mvc), dtype=np.float32),
            nrm_band_norm=n_mvc, free_pts_norm=np.zeros((0, 3), dtype=np.float32),
            free_dist_norm=np.zeros(0, dtype=np.float32),
        )

        # 50 clean planar surfels right on sphere + 50 isotropic interior/specular floaters
        p_clean = 0.501 * n_mvc[:50]
        p_float = (0.25 * n_mvc[50:100])
        pos = torch.from_numpy(np.vstack([p_clean, p_float]))
        op_logit = torch.full((100,), 2.0)

        # Clean surfels: shortest scale along radial normal -> exact SciPy rotation
        from scipy.spatial.transform import Rotation
        quats = []
        log_scales = []
        for i in range(50):
            z_ax = n_mvc[i]
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            x_ax = np.cross(ref, z_ax); x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(z_ax, x_ax)
            R = np.stack([x_ax, y_ax, z_ax], axis=1)
            q_xyzw = Rotation.from_matrix(R).as_quat()
            quats.append([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
            log_scales.append(np.log([0.03, 0.03, 0.001]))  # flat surfel along z_ax
        for _ in range(50):
            quats.append([1.0, 0.0, 0.0, 0.0])
            log_scales.append(np.log([0.04, 0.04, 0.04]))  # isotropic floater blob

        gm = GaussianModel(
            positions=pos,
            opacity_logit=op_logit,
            log_scales=torch.tensor(np.array(log_scales), dtype=torch.float32),
            quats=torch.tensor(np.array(quats), dtype=torch.float32),
            sh_dc=torch.zeros((100, 3), dtype=torch.float32),
        )
        cfg = NBASDFConfig(min_flatness=0.5, omega_thresh=0.4, max_surfel_merge_ratio=1.0)
        pts_fused, _, _, stats = ConsensusGatedCoupledRefiner(cfg).build_consensus_surface_cloud(ds, gm)
        self.assertGreater(stats["n_surfels_added"], 35)
        self.assertLessEqual(stats["n_surfels_added"], 50)
        radii_added = np.linalg.norm(pts_fused[len(p_mvc):], axis=-1)
        self.assertLess(float(np.max(np.abs(radii_added - 0.5))), 0.01)

    def test_end_to_end_extract_nba_sdf_mesh_on_sphere(self) -> None:
        """Full extraction on a noisy sphere SDF reduces radial error to < 0.002."""
        ico = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        # Keep only upper hemisphere as MVC observation + test AAST back culling + CNB projection
        verts = np.asarray(ico.vertices, dtype=np.float32)
        upper = verts[verts[:, 2] >= -0.02]
        n_upper = upper / (np.linalg.norm(upper, axis=-1, keepdims=True) + 1e-12)

        # Slightly perturb initial sphere mesh vertices radially by +0.006 to simulate bias
        perturbed = ico.copy()
        perturbed.vertices = ico.vertices * (0.506 / 0.5)

        ds = SupervisionDataset(
            pts_world=upper, normals_world=n_upper, colors_rgb=np.ones_like(upper) * 0.6,
            center=np.zeros(3, dtype=np.float32), scale_norm=1.0,
            pts_norm=upper, normals_norm=n_upper,
            q_band_norm=upper, sdf_band_norm=np.zeros(len(upper), dtype=np.float32),
            nrm_band_norm=n_upper, free_pts_norm=np.zeros((0, 3), dtype=np.float32),
            free_dist_norm=np.zeros(0, dtype=np.float32),
        )
        cfg = NBASDFConfig(
            tau_tan=3.5, tau_nrm=3.0, r_max_tan_norm=0.06, r_max_nrm_norm=0.03,
            proj_steps=4, max_total_disp_norm=0.02, taubin_iters=0, enable_surfel_fusion=False,
        )
        res = extract_nba_sdf_mesh(dataset=ds, cfg=cfg, raw_mesh_world=perturbed)
        m = res["mesh"]
        self.assertGreater(len(m.faces), 100)
        # Unobserved bottom cap (z < -0.1) must be trimmed off by AAST
        self.assertGreater(float(np.min(m.vertices[:, 2])), -0.09)
        # Projected radius on visible cap must snap back to ~0.500 (from 0.506)
        radial_err = np.mean(np.abs(np.linalg.norm(m.vertices, axis=-1) - 0.5))
        self.assertLess(float(radial_err), 0.0025)


if __name__ == "__main__":
    unittest.main(verbosity=2)
