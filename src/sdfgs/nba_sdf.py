"""
NBA-SDF: Normal-Bilateral Anisotropic Signed Distance Field, Consensus-Gated
Surfel-MVC Refinement, and Adaptive Support Mesh Extraction (SDF-GS Refine v2).

Addresses the three root causes of post-hoc 3DGS-to-SDF geometric degradation:
1. Pillar 1 (`NormalBilateralAnisotropicField`): Replaces isotropic Euclidean
   IMLS kernels with an anisotropic tangent-normal and bilateral normal-consistent
   support field. Prevents cross-surface interference across thin specular blades
   and eliminates sharp-corner rounding near dihedral creases.
2. Pillar 2 (`ConsensusGatedCoupledRefiner`): Filters and weights 3D Gaussian
   surfels using planar anisotropy, spatial proximity, and normal consensus
   against the MVC transmittance manifold, preventing noisy interior/specular
   Gaussians from degrading Stage-2 SDF refinement.
3. Pillar 3 (`adaptive_anisotropic_support_trim`, `coupled_neural_bilateral_projection`,
   `extract_nba_sdf_mesh`): Replaces naive sphere culling and unconstrained
   projection with ellipsoidal tangent-normal support trimming (AAST) and coupled
   neural-bilateral zero-level-set projection (CNB-Proj) with null-space
   tangential triangle relaxation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from skimage import measure
import torch
import trimesh
import trimesh.repair
import trimesh.smoothing

from .gaussian import GaussianModel
from .mesh import _transfer_vertex_colors, evaluate_sdf_hierarchical
from .sampling import SupervisionDataset


@dataclass
class NBASDFConfig:
    """Hyperparameters for NBA-SDF v2 geometric representation & extraction."""

    # Pillar 1: Normal-Bilateral Anisotropic Implicit Field (NBA-ISF)
    knn: int = 16
    scale_knn: int = 8
    alpha_tau: float = 1.6
    alpha_n: float = 0.6
    normal_gamma: float = 4.0
    eps_cos: float = 0.0
    denoise_normals_iters: int = 1
    denoise_sigma_angle: float = 0.35
    min_h: float = 1e-4
    consensus_exp: float = 2.0

    # Pillar 2: Consensus- & Flatness-Gated Coupled Refinement (CFG-CR)
    enable_surfel_fusion: bool = True
    sigma_prox_norm: float = 0.010
    beta_align: float = 2.0
    omega_thresh: float = 0.35
    min_flatness: float = 0.35
    min_opacity: float = 0.15
    project_surfels_to_zero: bool = True
    max_surfel_merge_ratio: float = 0.35
    max_surfel_knn_dist_norm: float = 0.015

    # Pillar 3a: Adaptive Anisotropic Support Trimming (AAST)
    r_coarse_support_norm: float = 0.032
    h_voxel_floor_norm: float = 0.0042
    tau_tan: float = 3.6
    tau_nrm: float = 2.4
    r_max_tan_norm: float = 0.016
    r_max_nrm_norm: float = 0.010
    min_support_cos: float = 0.15
    min_component_ratio: float = 0.01

    # Pillar 3b: Coupled Neural-Bilateral Zero-Level Projection (CNB-Proj)
    sigma_trust_norm: float = 0.010
    proj_steps: int = 4
    step_damping: float = 0.75
    max_step_norm: float = 0.005
    max_total_disp_norm: float = 0.015
    tangential_relax_weight: float = 0.15
    taubin_iters: int = 2
    taubin_lambda: float = 0.35
    taubin_nu: float = -0.37

    chunk_size: int = 49152
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_rows(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return (vec / np.maximum(norm, eps)).astype(np.float32)


def _vertex_normals_safe(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals directly from indexed triangles."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((len(vertices), 3), dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    return _normalize_rows(vn.astype(np.float32))


def _tangential_centroid_step(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    weight: float,
) -> np.ndarray:
    """Smooth mesh vertices strictly within their local tangent planes (I - n n^T)."""
    if weight <= 0.0 or len(faces) == 0:
        return vertices
    adj_sum = np.zeros_like(vertices, dtype=np.float64)
    deg = np.zeros((len(vertices), 1), dtype=np.float64)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        ia, ib, ic = faces[:, a], faces[:, b], faces[:, c]
        np.add.at(adj_sum, ia, vertices[ib] + vertices[ic])
        np.add.at(deg, ia, 2.0)
    valid = deg[:, 0] > 0.0
    delta = np.zeros_like(vertices, dtype=np.float64)
    delta[valid] = adj_sum[valid] / deg[valid] - vertices[valid]
    n_proj = np.sum(delta * normals, axis=-1, keepdims=True) * normals
    tangent_delta = delta - n_proj
    return (vertices + float(weight) * tangent_delta).astype(np.float32)


class NormalBilateralAnisotropicField:
    """Pillar 1: Anisotropic Tangent-Normal & Bilateral Normal-Consistent Field."""

    def __init__(
        self,
        pts_norm: np.ndarray,
        normals_norm: np.ndarray,
        cfg: Optional[NBASDFConfig] = None,
    ) -> None:
        if len(pts_norm) == 0:
            raise ValueError("NormalBilateralAnisotropicField requires non-empty points")
        self.cfg = cfg or NBASDFConfig()
        self.pts = np.asarray(pts_norm, dtype=np.float32)
        self.normals = _normalize_rows(np.asarray(normals_norm, dtype=np.float32))
        self.tree = cKDTree(self.pts)
        self.h_local, self.consensus = self._estimate_local_scale_and_consensus()
        if self.cfg.denoise_normals_iters > 0:
            self._denoise_normals_bilateral(iterations=self.cfg.denoise_normals_iters)

    def _estimate_local_scale_and_consensus(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute local tangent spacing h_k and multi-view normal consensus c_k."""
        n_pts = len(self.pts)
        k_q = min(max(2, int(self.cfg.scale_knn) + 1), n_pts)
        h_local = np.empty((n_pts,), dtype=np.float32)
        consensus = np.empty((n_pts,), dtype=np.float32)
        chunk = int(self.cfg.chunk_size)

        for s in range(0, n_pts, chunk):
            e = min(n_pts, s + chunk)
            dists, nn_idx = self.tree.query(self.pts[s:e], k=k_q, workers=-1)
            if k_q <= 2:
                h_local[s:e] = np.maximum(dists[:, -1], self.cfg.min_h)
                consensus[s:e] = 1.0
                continue
            d_nbr = dists[:, 1:]
            idx_nbr = nn_idx[:, 1:]
            h_chunk = np.median(d_nbr, axis=-1)
            h_local[s:e] = np.maximum(h_chunk, self.cfg.min_h)

            n_center = self.normals[s:e, None, :]
            n_nbr = self.normals[idx_nbr]
            cos_sim = np.clip(np.sum(n_center * n_nbr, axis=-1), 0.0, 1.0)
            consensus[s:e] = np.mean(cos_sim ** self.cfg.consensus_exp, axis=-1)

        return h_local, np.clip(consensus, 0.05, 1.0).astype(np.float32)

    def _denoise_normals_bilateral(self, iterations: int = 1) -> None:
        """Edge-preserving bilateral normal smoothing over local tangent neighbors."""
        n_pts = len(self.pts)
        k_q = min(max(4, int(self.cfg.scale_knn) + 4), n_pts)
        chunk = int(self.cfg.chunk_size)
        sigma_ang2 = max(float(self.cfg.denoise_sigma_angle) ** 2, 1e-4)

        for _ in range(iterations):
            new_normals = np.empty_like(self.normals)
            for s in range(0, n_pts, chunk):
                e = min(n_pts, s + chunk)
                _, nn_idx = self.tree.query(self.pts[s:e], k=k_q, workers=-1)
                p_c = self.pts[s:e, None, :]
                n_c = self.normals[s:e, None, :]
                p_nn = self.pts[nn_idx]
                n_nn = self.normals[nn_idx]
                h_c = np.maximum(self.h_local[s:e, None], self.cfg.min_h)

                diff = p_nn - p_c
                d_n = np.sum(diff * n_nn, axis=-1)
                d2 = np.sum(diff * diff, axis=-1)
                d_tau2 = np.maximum(d2 - d_n * d_n, 0.0)

                w_spatial = np.exp(
                    -0.5 * d_tau2 / ((1.5 * h_c) ** 2)
                    - 0.5 * (d_n ** 2) / ((0.5 * h_c) ** 2)
                )
                cos_ang = np.sum(n_c * n_nn, axis=-1)
                w_range = np.where(
                    cos_ang > 0.25,
                    np.exp(-0.5 * ((1.0 - cos_ang) ** 2) / sigma_ang2),
                    0.0,
                )
                w = w_spatial * w_range * self.consensus[nn_idx]
                summed = np.sum(w[:, :, None] * n_nn, axis=1) + 1e-6 * self.normals[s:e]
                new_normals[s:e] = _normalize_rows(summed)
            self.normals = new_normals

    def evaluate(
        self,
        query_pts: np.ndarray,
        ref_normals: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Evaluate anisotropic tangent-normal signed distance and support diagnostics."""
        q = np.asarray(query_pts, dtype=np.float32)
        n_q = len(q)
        k_q = min(int(self.cfg.knn), len(self.pts))
        chunk = int(self.cfg.chunk_size)

        f_nba = np.empty((n_q,), dtype=np.float32)
        n_nba = np.empty((n_q, 3), dtype=np.float32)
        d_tau_min = np.empty((n_q,), dtype=np.float32)
        d_n_min = np.empty((n_q,), dtype=np.float32)
        h_bar = np.empty((n_q,), dtype=np.float32)
        valid_support = np.empty((n_q,), dtype=bool)

        if ref_normals is not None:
            ref_n = _normalize_rows(np.asarray(ref_normals, dtype=np.float32))
        else:
            ref_n = None

        a_tau2 = max(float(self.cfg.alpha_tau), 1e-3) ** 2
        a_n2 = max(float(self.cfg.alpha_n), 1e-3) ** 2
        gamma = float(self.cfg.normal_gamma)
        eps_cos = float(self.cfg.eps_cos)

        for s in range(0, n_q, chunk):
            e = min(n_q, s + chunk)
            qc = q[s:e]
            dists, nn_idx = self.tree.query(qc, k=k_q, workers=-1)
            if k_q == 1:
                dists = dists[:, None]
                nn_idx = nn_idx[:, None]

            p_nn = self.pts[nn_idx]
            n_nn = self.normals[nn_idx]
            h_nn = self.h_local[nn_idx]
            c_nn = self.consensus[nn_idx]

            diff = qc[:, None, :] - p_nn
            d_n = np.sum(diff * n_nn, axis=-1)
            d2 = np.sum(diff * diff, axis=-1)
            d_tau2 = np.maximum(d2 - d_n * d_n, 0.0)

            h2 = np.maximum(h_nn * h_nn, self.cfg.min_h ** 2)
            w_spatial = np.exp(-0.5 * d_tau2 / (a_tau2 * h2) - 0.5 * (d_n * d_n) / (a_n2 * h2))

            if ref_n is not None:
                rn = ref_n[s:e, None, :]
            else:
                # Bootstrap local dominant normal using top-3 nearest consensus neighbors
                top_k = min(3, k_q)
                w_boot = c_nn[:, :top_k] / (dists[:, :top_k] ** 2 + 1e-8)
                rn_est = _normalize_rows(np.sum(w_boot[:, :, None] * n_nn[:, :top_k, :], axis=1))
                rn = rn_est[:, None, :]

            cos_q = np.sum(rn * n_nn, axis=-1)
            if gamma > 0.0:
                w_bilat = np.maximum(eps_cos, cos_q) ** gamma
            else:
                w_bilat = np.ones_like(cos_q)

            w_tot = w_spatial * w_bilat * c_nn
            w_sum = np.sum(w_tot, axis=-1, keepdims=True)
            has_w = w_sum[:, 0] > 1e-10

            # Fallback solely for vertices with zero matching normal weight
            w_eff = np.where(has_w[:, None], w_tot, w_spatial * c_nn + 1e-12)
            w_norm = w_eff / np.maximum(np.sum(w_eff, axis=-1, keepdims=True), 1e-12)

            f_raw = np.sum(w_norm * d_n, axis=-1)
            n_chunk = _normalize_rows(np.sum(w_norm[:, :, None] * n_nn, axis=1))

            # Curvature-debiased Hermite Bisector-Plane Projection (exact cancellation
            # of O(kappa * h^2) IMLS balloon/shrinkage bias on curved surfaces while
            # remaining identical to <x - p_k, n_k> on flat planes and sharp creases).
            cos_bis = np.sum(n_chunk[:, None, :] * n_nn, axis=-1)
            d_n_loc = np.sum(diff * n_chunk[:, None, :], axis=-1)
            d_n_bis = (d_n_loc + d_n) / np.maximum(1.0 + np.clip(cos_bis, 0.0, 1.0), 1.0)
            use_bis = (cos_bis > 0.25) & has_w[:, None]
            d_n_eff = np.where(use_bis, d_n_bis, d_n)
            f_chunk = np.sum(w_norm * d_n_eff, axis=-1)

            # Support tangent/normal distances weighted toward valid matching neighbors
            valid_nbr = cos_q >= eps_cos if gamma > 0.0 else np.ones_like(cos_q, dtype=bool)
            d_tau = np.sqrt(d_tau2)
            ellip_score = d_tau2 / (a_tau2 * h2) + (d_n * d_n) / (a_n2 * h2)
            ellip_masked = np.where(valid_nbr, ellip_score, ellip_score + 1e6)
            best_k = np.argmin(ellip_masked, axis=-1)
            rows = np.arange(e - s)

            f_nba[s:e] = np.where(np.isfinite(f_chunk), f_chunk, f_raw)
            n_nba[s:e] = n_chunk
            d_tau_min[s:e] = d_tau[rows, best_k]
            d_n_min[s:e] = np.abs(d_n[rows, best_k])
            h_bar[s:e] = np.sum(w_norm * h_nn, axis=-1)
            valid_support[s:e] = has_w

        return {
            "f_nba": f_nba,
            "n_nba": n_nba,
            "d_tau": d_tau_min,
            "d_n": d_n_min,
            "h_bar": h_bar,
            "valid_support": valid_support,
        }


class ConsensusGatedCoupledRefiner:
    """Pillar 2: Filters 3DGS surfels via MVC consensus and flatness gating."""

    def __init__(self, cfg: Optional[NBASDFConfig] = None) -> None:
        self.cfg = cfg or NBASDFConfig()

    def build_consensus_surface_cloud(
        self,
        dataset: SupervisionDataset,
        gaussian_model: Optional[GaussianModel] = None,
        mvc_field: Optional[NormalBilateralAnisotropicField] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Fuse high-consensus planar 3DGS surfels with MVC surface samples."""
        if gaussian_model is None or not self.cfg.enable_surfel_fusion or len(gaussian_model) == 0:
            return (
                dataset.pts_norm.astype(np.float32),
                _normalize_rows(dataset.normals_norm),
                dataset.colors_rgb.astype(np.float32),
                {"n_mvc": len(dataset.pts_norm), "n_surfels_added": 0, "surfel_retention_ratio": 0.0},
            )

        if mvc_field is None:
            mvc_field = NormalBilateralAnisotropicField(dataset.pts_norm, dataset.normals_norm, self.cfg)

        mu_world = gaussian_model.positions.detach().cpu().numpy().astype(np.float32)
        mu_norm = (mu_world - dataset.center[None, :]) / float(dataset.scale_norm)
        in_box = np.all(np.abs(mu_norm) <= 0.96, axis=-1)

        op_np = gaussian_model.opacity.detach().cpu().numpy().astype(np.float32)
        flat_np = gaussian_model.flatness().detach().cpu().numpy().astype(np.float32)
        nrm_raw = gaussian_model.estimated_normals().detach().cpu().numpy().astype(np.float32)
        rgb_np = gaussian_model.colors.detach().cpu().numpy().astype(np.float32)

        prefilter = in_box & (op_np >= self.cfg.min_opacity) & (flat_np >= self.cfg.min_flatness)
        cand_idx = np.where(prefilter)[0]
        if len(cand_idx) == 0:
            return (
                dataset.pts_norm.astype(np.float32),
                _normalize_rows(dataset.normals_norm),
                dataset.colors_rgb.astype(np.float32),
                {"n_mvc": len(dataset.pts_norm), "n_surfels_added": 0, "surfel_retention_ratio": 0.0},
            )

        mu_c = mu_norm[cand_idx]
        nrm_c = nrm_raw[cand_idx]
        flat_c = flat_np[cand_idx]
        rgb_c = rgb_np[cand_idx]

        # Nearest MVC neighbor provides reference orientation (sign of shortest-axis normal is ambiguous)
        dists, nn_idx = mvc_field.tree.query(mu_c, k=1, workers=-1)
        near_mask = dists <= self.cfg.max_surfel_knn_dist_norm
        cand_idx = cand_idx[near_mask]
        mu_c = mu_c[near_mask]
        nrm_c = nrm_c[near_mask]
        flat_c = flat_c[near_mask]
        rgb_c = rgb_c[near_mask]
        nn_idx = nn_idx[near_mask]
        dists = dists[near_mask]

        if len(mu_c) == 0:
            return (
                dataset.pts_norm.astype(np.float32),
                _normalize_rows(dataset.normals_norm),
                dataset.colors_rgb.astype(np.float32),
                {"n_mvc": len(dataset.pts_norm), "n_surfels_added": 0, "surfel_retention_ratio": 0.0},
            )

        mvc_n_near = mvc_field.normals[nn_idx]
        dot_ref = np.sum(nrm_c * mvc_n_near, axis=-1, keepdims=True)
        nrm_oriented = np.where(dot_ref < 0.0, -nrm_c, nrm_c)

        eval_g = mvc_field.evaluate(mu_c, ref_normals=nrm_oriented)
        cos_align = np.clip(np.sum(nrm_oriented * eval_g["n_nba"], axis=-1), 0.0, 1.0)
        d_sdf = np.abs(eval_g["f_nba"])

        sig_p2 = max(float(self.cfg.sigma_prox_norm) ** 2, 1e-8)
        omega = (
            np.exp(-0.5 * (d_sdf * d_sdf) / sig_p2)
            * (cos_align ** float(self.cfg.beta_align))
            * flat_c
        )

        accept = (omega >= float(self.cfg.omega_thresh)) & (dists <= self.cfg.max_surfel_knn_dist_norm)
        acc_indices = np.where(accept)[0]
        if len(acc_indices) == 0:
            return (
                dataset.pts_norm.astype(np.float32),
                _normalize_rows(dataset.normals_norm),
                dataset.colors_rgb.astype(np.float32),
                {
                    "n_mvc": len(dataset.pts_norm),
                    "n_surfels_candidates": int(len(mu_c)),
                    "n_surfels_added": 0,
                    "surfel_retention_ratio": 0.0,
                },
            )

        max_add = int(self.cfg.max_surfel_merge_ratio * len(dataset.pts_norm))
        if len(acc_indices) > max_add > 0:
            order = np.argsort(-omega[acc_indices])[:max_add]
            acc_indices = acc_indices[order]

        mu_sel = mu_c[acc_indices]
        nrm_sel = _normalize_rows(0.5 * nrm_oriented[acc_indices] + 0.5 * eval_g["n_nba"][acc_indices])
        rgb_sel = rgb_c[acc_indices]

        if self.cfg.project_surfels_to_zero:
            f_sel = eval_g["f_nba"][acc_indices][:, None]
            mu_sel = (mu_sel - f_sel * eval_g["n_nba"][acc_indices]).astype(np.float32)

        pts_fused = np.vstack([dataset.pts_norm.astype(np.float32), mu_sel]).astype(np.float32)
        nrm_fused = np.vstack([mvc_field.normals, nrm_sel]).astype(np.float32)
        rgb_fused = np.vstack([dataset.colors_rgb.astype(np.float32), rgb_sel]).astype(np.float32)

        stats = {
            "n_mvc": int(len(dataset.pts_norm)),
            "n_total_gaussians": int(len(gaussian_model)),
            "n_prefiltered_surfels": int(len(prefilter.nonzero()[0])),
            "n_surfels_added": int(len(mu_sel)),
            "surfel_retention_ratio": float(len(mu_sel) / max(len(gaussian_model), 1)),
            "mean_omega_accepted": float(np.mean(omega[acc_indices])),
        }
        return pts_fused, nrm_fused, rgb_fused, stats


def adaptive_anisotropic_support_trim(
    verts_norm: np.ndarray,
    faces: np.ndarray,
    field: NormalBilateralAnisotropicField,
    cfg: NBASDFConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Pillar 3a: Adaptive Anisotropic Support Trimming (AAST) + component cleanup."""
    v_nrm = _vertex_normals_safe(verts_norm, faces)
    eval_v = field.evaluate(verts_norm, ref_normals=v_nrm)

    h_floor = max(float(cfg.min_h), float(getattr(cfg, "h_voxel_floor_norm", 0.0042)))
    h_bar = np.maximum(eval_v["h_bar"], h_floor)
    ellip_dist = np.sqrt(
        (eval_v["d_tau"] / (cfg.tau_tan * h_bar)) ** 2
        + (eval_v["d_n"] / (cfg.tau_nrm * h_bar)) ** 2
    )
    cos_v = np.sum(v_nrm * eval_v["n_nba"], axis=-1)

    v_keep = (
        eval_v["valid_support"]
        & (ellip_dist <= 1.0)
        & (eval_v["d_tau"] <= cfg.r_max_tan_norm)
        & (eval_v["d_n"] <= cfg.r_max_nrm_norm)
        & (cos_v >= cfg.min_support_cos)
    )

    f_keep = np.all(v_keep[faces], axis=-1)
    if not np.any(f_keep):
        # Safe fallback if extreme threshold triggered on synthetic tiny test
        f_keep = np.all((eval_v["d_tau"] <= cfg.r_max_tan_norm * 1.5)[faces], axis=-1)

    kept_faces = faces[f_keep]
    mesh_tmp = trimesh.Trimesh(vertices=verts_norm.copy(), faces=kept_faces.copy(), process=True)
    components = mesh_tmp.split(only_watertight=False)
    if len(components) > 1:
        components = sorted(components, key=lambda m: len(m.faces), reverse=True)
        max_f = len(components[0].faces)
        thresh_f = max(50, int(cfg.min_component_ratio * max_f)) if max_f > 200 else 1
        kept_comps = [m for m in components if len(m.faces) >= thresh_f]
        mesh_tmp = trimesh.util.concatenate(kept_comps)

    v_out = np.asarray(mesh_tmp.vertices, dtype=np.float32)
    f_out = np.asarray(mesh_tmp.faces, dtype=np.int64)
    vn_out = _vertex_normals_safe(v_out, f_out)
    stats = {
        "verts_before_trim": int(len(verts_norm)),
        "faces_before_trim": int(len(faces)),
        "verts_after_trim": int(len(v_out)),
        "faces_after_trim": int(len(f_out)),
        "trim_retention_ratio": float(len(f_out) / max(len(faces), 1)),
    }
    return v_out, f_out, vn_out, stats


@torch.no_grad()
def _eval_sdf_grad_optional(
    sdf_net: Optional[torch.nn.Module],
    verts_norm: np.ndarray,
    chunk_size: int = 49152,
    mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Query neural SDF f_theta and finite-difference gradient on active vertices."""
    if sdf_net is None:
        return None, None
    dev = sdf_net.coarse_grid.device
    idx = np.where(mask)[0] if mask is not None else np.arange(len(verts_norm))
    n_v = len(verts_norm)
    f_out = np.zeros((n_v,), dtype=np.float32)
    g_out = np.zeros((n_v, 3), dtype=np.float32)
    if len(idx) == 0:
        return f_out, g_out
    v_sub = torch.from_numpy(verts_norm[idx].astype(np.float32)).to(dev)
    for s in range(0, len(idx), chunk_size):
        e = min(len(idx), s + chunk_size)
        fv, gv, _ = sdf_net.forward_with_fd_grad_and_laplacian(v_sub[s:e], eps=0.0025)
        sub_i = idx[s:e]
        f_out[sub_i] = fv.cpu().numpy()
        g_out[sub_i] = _normalize_rows(gv.cpu().numpy())
    return f_out, g_out


def coupled_neural_bilateral_projection(
    verts_norm: np.ndarray,
    faces: np.ndarray,
    field: NormalBilateralAnisotropicField,
    cfg: NBASDFConfig,
    sdf_net: Optional[torch.nn.Module] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pillar 3b: Coupled Neural-Bilateral Zero-Level Projection (CNB-Proj)."""
    v_init = np.asarray(verts_norm, dtype=np.float32).copy()
    v_cur = v_init.copy()
    sig_t2 = max(float(cfg.sigma_trust_norm) ** 2, 1e-8)

    mean_abs_f = 0.0
    mean_disp = 0.0
    for _ in range(int(cfg.proj_steps)):
        v_nrm = _vertex_normals_safe(v_cur, faces)
        ev = field.evaluate(v_cur, ref_normals=v_nrm)
        f_nba, n_nba, d_tau = ev["f_nba"], ev["n_nba"], ev["d_tau"]
        eta = np.exp(-0.5 * (d_tau * d_tau) / sig_t2).astype(np.float32)

        # Evaluate neural SDF only in sparse/gap transition regions (1 - eta >= 0.04)
        low_trust = eta < 0.96
        f_theta, g_theta = _eval_sdf_grad_optional(
            sdf_net, v_cur, chunk_size=cfg.chunk_size, mask=low_trust
        )
        if f_theta is not None and g_theta is not None and np.any(low_trust):
            f_coupled = np.where(low_trust, (1.0 - eta) * f_theta + eta * f_nba, f_nba)
            n_mix = _normalize_rows((1.0 - eta[:, None]) * g_theta + eta[:, None] * n_nba)
            n_coupled = np.where(low_trust[:, None], n_mix, n_nba)
        else:
            f_coupled = f_nba
            n_coupled = n_nba

        step_mag = np.clip(float(cfg.step_damping) * f_coupled, -cfg.max_step_norm, cfg.max_step_norm)
        v_next = v_cur - step_mag[:, None] * n_coupled

        if cfg.tangential_relax_weight > 0.0:
            v_next = _tangential_centroid_step(v_next, faces, n_coupled, cfg.tangential_relax_weight)

        disp = v_next - v_init
        disp_len = np.linalg.norm(disp, axis=-1, keepdims=True)
        over = disp_len > float(cfg.max_total_disp_norm)
        if np.any(over):
            disp = np.where(over, disp * (float(cfg.max_total_disp_norm) / np.maximum(disp_len, 1e-12)), disp)
        v_cur = (v_init + disp).astype(np.float32)
        mean_abs_f = float(np.mean(np.abs(f_coupled)))
        mean_disp = float(np.mean(np.linalg.norm(v_cur - v_init, axis=-1)))

    return v_cur, {"mean_abs_f_coupled": mean_abs_f, "mean_vertex_disp_norm": mean_disp}


def extract_nba_sdf_mesh(
    dataset: SupervisionDataset,
    cfg: Optional[NBASDFConfig] = None,
    sdf_net: Optional[torch.nn.Module] = None,
    gaussian_model: Optional[GaussianModel] = None,
    raw_mesh_world: Optional[trimesh.Trimesh] = None,
    resolution: int = 320,
    coarse_grid_res: int = 80,
) -> Dict[str, Any]:
    """
    Full NBA-SDF v2 Surface Extraction & Consensus Refinement Pipeline.

    Accepts either an already-extracted high-resolution `raw_mesh_world`
    (zero-level Marching Cubes manifold) or extracts it from `sdf_net`.
    """
    t0 = time.time()
    cfg = cfg or NBASDFConfig()

    # Pillar 1: Build base NBA field on MVC cloud
    base_field = NormalBilateralAnisotropicField(dataset.pts_norm, dataset.normals_norm, cfg)

    # Pillar 2: Optional Consensus- & Flatness-Gated Surfel-MVC Fusion
    if gaussian_model is not None and cfg.enable_surfel_fusion:
        refiner = ConsensusGatedCoupledRefiner(cfg)
        pts_norm_use, nrm_norm_use, col_use, fusion_stats = refiner.build_consensus_surface_cloud(
            dataset=dataset, gaussian_model=gaussian_model, mvc_field=base_field
        )
        field = (
            NormalBilateralAnisotropicField(pts_norm_use, nrm_norm_use, cfg)
            if fusion_stats.get("n_surfels_added", 0) > 0
            else base_field
        )
    else:
        pts_norm_use = base_field.pts
        col_use = dataset.colors_rgb.astype(np.float32)
        field = base_field
        fusion_stats = {"n_mvc": len(dataset.pts_norm), "n_surfels_added": 0, "surfel_retention_ratio": 0.0}

    pts_world_use = pts_norm_use * float(dataset.scale_norm) + dataset.center[None, :]

    # Obtain zero-level base manifold vertices in normalized space
    if raw_mesh_world is not None:
        verts_norm = ((np.asarray(raw_mesh_world.vertices, dtype=np.float32) - dataset.center[None, :]) / float(dataset.scale_norm)).astype(np.float32)
        faces = np.asarray(raw_mesh_world.faces, dtype=np.int64)
    elif sdf_net is not None:
        vol = evaluate_sdf_hierarchical(sdf_net=sdf_net, resolution=resolution, coarse_Grid_res=coarse_grid_res)
        spacing = (2.0 * 0.98) / float(resolution - 1)
        verts_grid, faces, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(spacing, spacing, spacing))
        verts_norm = (verts_grid - 0.98).astype(np.float32)
        faces = np.asarray(faces, dtype=np.int64)
    else:
        raise ValueError("Either raw_mesh_world or sdf_net must be provided")

    # Step A: Fast Coarse Support Pre-Cull (strips distant unobserved balloon before projection)
    r_coarse = max(
        float(cfg.r_coarse_support_norm),
        float(cfg.r_max_tan_norm) * 1.5,
        float(cfg.r_max_nrm_norm) * 2.0,
    )
    d_coarse, _ = field.tree.query(verts_norm, k=1, workers=-1)
    v_coarse_mask = d_coarse <= r_coarse
    f_coarse_mask = np.all(v_coarse_mask[faces], axis=-1)
    if np.any(f_coarse_mask):
        old_to_new = np.full(len(verts_norm), -1, dtype=np.int64)
        vis_idx = np.where(v_coarse_mask)[0]
        old_to_new[vis_idx] = np.arange(len(vis_idx), dtype=np.int64)
        v_cand = verts_norm[vis_idx]
        f_cand = old_to_new[faces[f_coarse_mask]]
    else:
        v_cand = verts_norm
        f_cand = faces

    # Step B: Coupled Neural-Bilateral Zero-Level Projection (CNB-Proj) on coarse-supported mesh
    if cfg.proj_steps > 0 and len(v_cand) > 0:
        v_proj, proj_stats = coupled_neural_bilateral_projection(
            verts_norm=v_cand, faces=f_cand, field=field, cfg=cfg, sdf_net=sdf_net
        )
    else:
        v_proj = v_cand
        proj_stats = {"mean_abs_f_coupled": 0.0, "mean_vertex_disp_norm": 0.0}

    # Step C: Post-Projection Adaptive Anisotropic Support Trimming (AAST)
    v_trim, f_trim, _, trim_stats = adaptive_anisotropic_support_trim(
        verts_norm=v_proj, faces=f_cand, field=field, cfg=cfg
    )
    trim_stats["coarse_support_vertices"] = int(len(v_cand))
    trim_stats["raw_manifold_vertices"] = int(len(verts_norm))

    v_world = v_trim * float(dataset.scale_norm) + dataset.center[None, :]
    mesh = trimesh.Trimesh(vertices=v_world, faces=f_trim, process=True)
    if cfg.taubin_iters > 0 and len(mesh.vertices) > 0:
        try:
            trimesh.smoothing.filter_taubin(
                mesh, lamb=float(cfg.taubin_lambda), nu=float(cfg.taubin_nu), iterations=int(cfg.taubin_iters)
            )
        except Exception:
            pass
    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass

    mesh.visual.vertex_colors = _transfer_vertex_colors(
        np.asarray(mesh.vertices, dtype=np.float32), pts_world_use, col_use
    )

    stats = {
        "elapsed_sec": float(time.time() - t0),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "fusion": fusion_stats,
        "trim": trim_stats,
        "projection": proj_stats,
    }
    return {"mesh": mesh, "stats": stats, "field": field}
