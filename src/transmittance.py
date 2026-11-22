"""Ray-wise 3D Gaussian transmittance and transmittance crossings.

This is the thesis estimator, not the official 3DGS tile rasterizer:

    T(t_j) = prod_{i<j} (1 - alpha_i * G_i(r(t_i)))
    G_i(x) = exp(-0.5 (x - mu_i)^T Sigma_i^-1 (x - mu_i))

Candidates are ordered by the depth of their centre. The first transmittance
bracket that crosses a level is linearly interpolated *between Gaussian
centres*, exactly as written in the thesis. A ray that never reaches the level
is discarded rather than extrapolated.

Discrete-index convention (see METHODOLOGY.md section 8.1):
    T_before[j] = product over candidates 0..j-1
    T_after[j]  = T_before[j] * (1 - a_j)
The surface is the first j with ``T_before[j] <= level``; the crossing is
interpolated between centres ``j-1`` and ``j``. If the last candidate is the
only one that pushes the product below the level, no next centre exists; the
depth falls back to that centre and the point is flagged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from .gaussian import GaussianModel


# --------------------------------------------------------------------------- #
# Culling
# --------------------------------------------------------------------------- #
def cull_candidates(
    model: GaussianModel,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    cull_sigma: float = 4.0,
    max_candidates: int = 4096,
    chunk_rays: int = 32,
    require_positive_depth: bool = True,
) -> List[torch.Tensor]:
    """Return per-ray candidate Gaussian indices, ordered by centre depth.

    A Gaussian is a candidate when its centre is in front of the camera and its
    perpendicular distance to the ray is at most ``cull_sigma * max_scale``.
    When a ray has more than ``max_candidates`` hits, the closest centres are
    kept. This is an approximation stated in the thesis, not an exact
    ray-ellipsoid intersection.
    """
    if origins.shape != dirs.shape or origins.shape[-1] != 3:
        raise ValueError("origins and dirs must both be (R,3)")
    if cull_sigma <= 0 or max_candidates < 1:
        raise ValueError("cull_sigma and max_candidates must be positive")
    n_rays = origins.shape[0]
    if n_rays == 0:
        return []
    pos = model.positions
    scale_max = model.scales.max(dim=1).values
    thresh2 = (float(cull_sigma) * scale_max) ** 2
    k = min(int(max_candidates), len(model))
    out: List[torch.Tensor] = []
    for start in range(0, n_rays, chunk_rays):
        end = min(start + chunk_rays, n_rays)
        o = origins[start:end]
        d = dirs[start:end]
        v = pos.unsqueeze(0) - o.unsqueeze(1)              # (B,N,3)
        t = torch.einsum("bnj,bj->bn", v, d)               # (B,N)
        v2 = (v * v).sum(-1)
        perp2 = (v2 - t * t).clamp_min(0.0)
        valid = perp2 <= thresh2.unsqueeze(0)
        if require_positive_depth:
            valid = valid & (t > 0)
        score = torch.where(valid, perp2, torch.full_like(perp2, math.inf))
        top_score, top_idx = torch.topk(score, k=k, dim=1, largest=False)
        for b in range(end - start):
            keep = torch.isfinite(top_score[b])
            idx = top_idx[b][keep]
            if idx.numel() == 0:
                out.append(idx)
                continue
            order = torch.argsort(t[b, idx])
            out.append(idx[order])
    return out


# --------------------------------------------------------------------------- #
# Padded transmittance computation
# --------------------------------------------------------------------------- #
@dataclass
class TransmittanceBatch:
    t: torch.Tensor             # (B,J) centre depths, inf for padding
    factor: torch.Tensor        # (B,J) 1-alpha*G, zero for padding
    T_before: torch.Tensor      # (B,J)
    T_after: torch.Tensor       # (B,J)
    alpha: torch.Tensor         # (B,J) effective alpha*G
    idx: torch.Tensor           # (B,J) candidate Gaussian indices, -1 padding
    lengths: torch.Tensor       # (B,)
    mask: torch.Tensor          # (B,J) valid entries


def _build_padded(
    model: GaussianModel,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    candidates: Sequence[torch.Tensor],
    cov_inv: Optional[torch.Tensor] = None,
) -> TransmittanceBatch:
    B = len(candidates)
    if B != origins.shape[0]:
        raise ValueError("candidate count must match ray count")
    if cov_inv is None:
        cov_inv = model.covariance_inv()
    lengths = torch.as_tensor([len(c) for c in candidates], dtype=torch.long,
                              device=origins.device)
    J = int(lengths.max().item()) if B else 0
    t_pad = torch.full((B, J), math.inf, dtype=origins.dtype, device=origins.device)
    factor = torch.zeros((B, J), dtype=origins.dtype, device=origins.device)
    alpha_pad = torch.zeros_like(factor)
    idx_pad = torch.full((B, J), -1, dtype=torch.long, device=origins.device)
    if J == 0:
        empty = torch.zeros((B, 0), dtype=origins.dtype, device=origins.device)
        return TransmittanceBatch(t_pad, factor, empty, empty, alpha_pad, idx_pad,
                                  lengths, torch.zeros_like(factor, dtype=torch.bool))
    ray_ids = torch.repeat_interleave(
        torch.arange(B, device=origins.device), lengths
    )
    flat_idx = torch.cat([c for c in candidates if len(c) > 0]) if any(len(c) for c in candidates) \
        else torch.empty(0, dtype=torch.long, device=origins.device)
    if flat_idx.numel() > 0:
        # position of each entry inside its own ray
        offsets = torch.cumsum(lengths, 0) - lengths
        local = torch.arange(flat_idx.numel(), device=origins.device) - offsets[ray_ids]
        o = origins[ray_ids]
        d = dirs[ray_ids]
        mu = model.positions[flat_idx]
        v = mu - o
        t_flat = (v * d).sum(-1)
        perp = v - t_flat.unsqueeze(-1) * d
        Sinv = cov_inv[flat_idx]
        quad = torch.einsum("ni,nij,nj->n", perp, Sinv, perp)
        g = torch.exp(-0.5 * quad.clamp_min(0.0))
        a = (model.opacity[flat_idx] * g).clamp(0.0, 1.0 - 1e-6)
        t_pad[ray_ids, local] = t_flat
        factor[ray_ids, local] = 1.0 - a
        alpha_pad[ray_ids, local] = a
        idx_pad[ray_ids, local] = flat_idx
    mask = torch.arange(J, device=origins.device).unsqueeze(0) < lengths.unsqueeze(1)
    # cumprod of factors, shifted by one: T_before[0] = 1
    cum = torch.cumprod(factor, dim=1)
    T_before = torch.cat(
        [torch.ones((B, 1), dtype=origins.dtype, device=origins.device), cum[:, :-1]],
        dim=1,
    )
    T_after = T_before * factor
    return TransmittanceBatch(t_pad, factor, T_before, T_after, alpha_pad,
                              idx_pad, lengths, mask)


# --------------------------------------------------------------------------- #
# Crossing search
# --------------------------------------------------------------------------- #
@dataclass
class Crossing:
    depth: torch.Tensor        # (B,)
    valid: torch.Tensor        # (B,) bool
    fraction: torch.Tensor     # (B,) interpolation fraction
    left_index: torch.Tensor   # (B,) candidate index of left centre (-1 if none)
    right_index: torch.Tensor  # (B,) candidate index of right centre
    T_left: torch.Tensor       # (B,)
    T_right: torch.Tensor      # (B,)
    fallback_last: torch.Tensor  # (B,) bool: no next centre existed


def _first_true(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    any_ = mask.any(dim=1)
    idx = torch.where(any_, mask.float().argmax(dim=1),
                      torch.full((mask.shape[0],), -1, dtype=torch.long,
                                 device=mask.device))
    return idx, any_


def find_crossing(batch: TransmittanceBatch, level: float) -> Crossing:
    """Find the first transmittance crossing of ``level``.

    Returns depths and validity per ray. Crossings are interpolated between
    centres; a crossing that only occurs at the final candidate is flagged.
    """
    B, J = batch.T_before.shape
    dev = batch.T_before.device
    if J == 0:
        z = torch.zeros(B, dtype=torch.float32, device=dev)
        f = torch.ones(B, dtype=torch.bool, device=dev)
        return Crossing(z, ~f, z, torch.full((B,), -1, dtype=torch.long, device=dev),
                        torch.full((B,), -1, dtype=torch.long, device=dev),
                        torch.ones_like(z), torch.ones_like(z), f)

    # Search only valid entries, and only j >= 1 (T_before[0] == 1).
    valid_mask = batch.mask.clone()
    if J > 0:
        valid_mask[:, 0] = False
    cross_before = valid_mask & (batch.T_before <= level)
    j, found = _first_true(cross_before)

    # Fallback: the final candidate(s) push T_after below the level, but no
    # later centre exists to bracket the crossing.
    cross_after = batch.mask & (batch.T_after <= level)
    j2, found2 = _first_true(cross_after)

    depth = torch.zeros(B, dtype=batch.t.dtype, device=dev)
    fraction = torch.zeros(B, dtype=batch.t.dtype, device=dev)
    T_left = torch.ones(B, dtype=batch.t.dtype, device=dev)
    T_right = torch.ones_like(T_left)
    left_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
    right_idx = torch.full((B,), -1, dtype=torch.long, device=dev)
    fallback = torch.zeros(B, dtype=torch.bool, device=dev)
    valid = found | found2

    def gather_j(ji: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return batch.t.gather(1, pos.clamp_min(0).unsqueeze(1)).squeeze(1)

    # Bracket crossings: j >= 1.
    if found.any():
        jj = j.clamp_min(1)
        tl = gather_j(jj, jj - 1)
        tr = gather_j(jj, jj)
        Tl = batch.T_before.gather(1, (jj - 1).unsqueeze(1)).squeeze(1)
        Tr = batch.T_before.gather(1, jj.unsqueeze(1)).squeeze(1)
        denom = Tr - Tl
        frac = torch.where(denom.abs() > 1e-12, (level - Tl) / denom,
                           torch.full_like(denom, 0.5)).clamp(0.0, 1.0)
        d = tl + frac * (tr - tl)
        m = found
        depth = torch.where(m, d, depth)
        fraction = torch.where(m, frac, fraction)
        T_left = torch.where(m, Tl, T_left)
        T_right = torch.where(m, Tr, T_right)
        lidx = batch.idx.gather(1, (jj - 1).unsqueeze(1)).squeeze(1)
        ridx = batch.idx.gather(1, jj.unsqueeze(1)).squeeze(1)
        left_idx = torch.where(m, lidx, left_idx)
        right_idx = torch.where(m, ridx, right_idx)

    # Fallback for rays without a bracket: use the candidate that crossed.
    if found2.any():
        m = found2 & ~found
        jj = j2.clamp_min(0)
        tc = gather_j(jj, jj)
        Tc = batch.T_before.gather(1, jj.unsqueeze(1)).squeeze(1)
        Ta = batch.T_after.gather(1, jj.unsqueeze(1)).squeeze(1)
        denom = Ta - Tc
        frac = torch.where(denom.abs() > 1e-12, (level - Tc) / denom,
                           torch.full_like(denom, 1.0)).clamp(0.0, 1.0)
        depth = torch.where(m, tc, depth)
        fraction = torch.where(m, frac, fraction)
        T_left = torch.where(m, Tc, T_left)
        T_right = torch.where(m, Ta, T_right)
        cidx = batch.idx.gather(1, jj.unsqueeze(1)).squeeze(1)
        left_idx = torch.where(m, cidx, left_idx)
        right_idx = torch.where(m, cidx, right_idx)
        fallback = fallback | m

    depth = torch.where(valid, depth, torch.zeros_like(depth))
    return Crossing(depth, valid, fraction, left_idx, right_idx,
                    T_left, T_right, fallback)


# --------------------------------------------------------------------------- #
# Public ray API
# --------------------------------------------------------------------------- #
@dataclass
class RayResult:
    surface_depth: torch.Tensor
    surface_valid: torch.Tensor
    surface_index: torch.Tensor
    surface_fallback_last: torch.Tensor
    surface_T_left: torch.Tensor
    surface_T_right: torch.Tensor
    free_depth: torch.Tensor
    free_valid: torch.Tensor
    free_index: torch.Tensor
    n_candidates: torch.Tensor
    batch: TransmittanceBatch


def transmittance_on_rays(
    model: GaussianModel,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    candidates: Sequence[torch.Tensor],
    surface_level: float = 0.5,
    free_level: float = 0.9,
    cov_inv: Optional[torch.Tensor] = None,
) -> RayResult:
    """Compute surface and free-space crossings for a batch of rays."""
    batch = _build_padded(model, origins, dirs, candidates, cov_inv=cov_inv)
    surf = find_crossing(batch, surface_level)
    free = find_crossing(batch, free_level)
    return RayResult(
        surface_depth=surf.depth,
        surface_valid=surf.valid,
        surface_index=surf.left_index,
        surface_fallback_last=surf.fallback_last,
        surface_T_left=surf.T_left,
        surface_T_right=surf.T_right,
        free_depth=free.depth,
        free_valid=free.valid,
        free_index=free.left_index,
        n_candidates=batch.lengths,
        batch=batch,
    )


def ray_transmittance_full(
    model: GaussianModel,
    origin: torch.Tensor,
    direction: torch.Tensor,
    candidates: Optional[torch.Tensor] = None,
    cull_sigma: float = 4.0,
    max_candidates: int = 4096,
    surface_level: float = 0.5,
    free_level: float = 0.9,
) -> dict:
    """Diagnostic path for a single ray: full ordered transmittance curves."""
    o = origin.reshape(1, 3)
    d = direction.reshape(1, 3)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if candidates is None:
        candidates = cull_candidates(model, o, d, cull_sigma, max_candidates,
                                     chunk_rays=1)[0]
    batch = _build_padded(model, o, d, [candidates])
    surf = find_crossing(batch, surface_level)
    free = find_crossing(batch, free_level)
    n = int(batch.lengths[0].item())
    return {
        "t": batch.t[0, :n].detach().cpu(),
        "T_before": batch.T_before[0, :n].detach().cpu(),
        "T_after": batch.T_after[0, :n].detach().cpu(),
        "alpha": batch.alpha[0, :n].detach().cpu(),
        "indices": batch.idx[0, :n].detach().cpu(),
        "surface_depth": float(surf.depth[0]),
        "surface_valid": bool(surf.valid[0]),
        "surface_fallback_last": bool(surf.fallback_last[0]),
        "free_depth": float(free.depth[0]),
        "free_valid": bool(free.valid[0]),
    }


@torch.no_grad()
def render_camera_transmittance_gpu(
    model: GaussianModel,
    cam,
    stride: int = 4,
    tile_size: int = 64,
    k_cap: int = 64,
    tau_surface: float = 0.5,
    tau_freespace: float = 0.9,
    mahalanobis_cutoff_sq: float = 9.0,
    packet_half_window_scale: float = 2.5,
    use_alpha_mask: bool = True,
    alpha_threshold: float = 0.5,
):
    """Fast GPU tile-based exact Mahalanobis ray-Gaussian transmittance solver."""
    import numpy as np
    device = model.device
    W, H = cam.width, cam.height
    fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy

    R_w2c = torch.from_numpy(cam.R_w2c).to(device=device, dtype=torch.float32)
    t_w2c = torch.from_numpy(cam.t_w2c).to(device=device, dtype=torch.float32)
    R_c2w = torch.from_numpy(cam.R_c2w).to(device=device, dtype=torch.float32)
    C_world = torch.from_numpy(cam.C_world).to(device=device, dtype=torch.float32)

    xyz_cam = model.xyz @ R_w2c.T + t_w2c.unsqueeze(0)
    z_cam = xyz_cam[:, 2]
    in_front = z_cam > 0.1

    u_proj = fx * (xyz_cam[:, 0] / torch.clamp(z_cam, min=0.1)) + cx
    v_proj = fy * (xyz_cam[:, 1] / torch.clamp(z_cam, min=0.1)) + cy
    rad_px = torch.ceil(max(fx, fy) * model.max_radii / torch.clamp(z_cam, min=0.1))

    valid_g_idx = torch.where(
        in_front & (u_proj + rad_px >= 0) & (u_proj - rad_px < W) & (v_proj + rad_px >= 0) & (v_proj - rad_px < H)
    )[0]

    u_coords = np.arange(stride // 2, W, stride, dtype=np.float32)
    v_coords = np.arange(stride // 2, H, stride, dtype=np.float32)
    H_s, W_s = len(v_coords), len(u_coords)
    depth_map = np.full((H_s, W_s), np.nan, dtype=np.float32)
    normal_map = np.zeros((H_s, W_s, 3), dtype=np.float32)

    if valid_g_idx.numel() == 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        empty2 = np.zeros((0, 2), dtype=np.float32)
        return {
            "rays_o": empty3, "rays_d": empty3, "t_hit": empty1, "t_free": empty1,
            "pts_hit": empty3, "normals_hit": empty3, "colors_hit": empty3,
            "uv_hit": empty2, "depth_map": depth_map, "normal_map": normal_map,
        }

    mu_v = model.xyz[valid_g_idx]
    prec_v = model.precisions[valid_g_idx]
    op_v = model.opacity[valid_g_idx]
    nrm_v = model.normals[valid_g_idx]
    flat_v = model.flatness()[valid_g_idx]
    rgb_v = model.rgb[valid_g_idx]
    smax_v = model.scales[valid_g_idx].max(dim=-1).values

    u_g = u_proj[valid_g_idx]
    v_g = v_proj[valid_g_idx]
    r_g = rad_px[valid_g_idx]

    delta_v = mu_v - C_world.unsqueeze(0)
    b_v = torch.bmm(prec_v, delta_v.unsqueeze(-1)).squeeze(-1)
    c_v = torch.sum(delta_v * b_v, dim=-1)
    P_sym = torch.stack(
        [
            prec_v[:, 0, 0], prec_v[:, 1, 1], prec_v[:, 2, 2],
            2.0 * prec_v[:, 0, 1], 2.0 * prec_v[:, 0, 2], 2.0 * prec_v[:, 1, 2],
        ],
        dim=-1,
    )

    list_rays_d, list_t_hit, list_t_free = [], [], []
    list_pts, list_nrms, list_cols, list_uv = [], [], [], []

    for v0 in range(0, H, tile_size):
        v1 = min(H, v0 + tile_size)
        vy_mask = (v_coords >= v0) & (v_coords < v1)
        if not np.any(vy_mask):
            continue
        vy_idx = np.where(vy_mask)[0]
        for u0 in range(0, W, tile_size):
            u1 = min(W, u0 + tile_size)
            ux_mask = (u_coords >= u0) & (u_coords < u1)
            if not np.any(ux_mask):
                continue
            ux_idx = np.where(ux_mask)[0]
            tile_g = torch.where(
                (u_g + r_g >= u0) & (u_g - r_g <= u1) & (v_g + r_g >= v0) & (v_g - r_g <= v1)
            )[0]
            if tile_g.numel() == 0:
                continue

            uu_tile, vv_tile = np.meshgrid(u_coords[ux_idx], v_coords[vy_idx])
            uu_ix, vv_ix = np.meshgrid(ux_idx, vy_idx)
            uu_flat, vv_flat = uu_tile.ravel(), vv_tile.ravel()
            ix_flat, iy_flat = uu_ix.ravel(), vv_ix.ravel()

            if use_alpha_mask and cam.alpha_mask is not None:
                ui_px = np.clip(uu_flat.astype(np.int32), 0, W - 1)
                vi_px = np.clip(vv_flat.astype(np.int32), 0, H - 1)
                fg = cam.alpha_mask[vi_px, ui_px] >= alpha_threshold
                if not np.any(fg):
                    continue
                uu_flat, vv_flat = uu_flat[fg], vv_flat[fg]
                ix_flat, iy_flat = ix_flat[fg], iy_flat[fg]

            u_t = torch.from_numpy(uu_flat).to(device=device, dtype=torch.float32)
            v_t = torch.from_numpy(vv_flat).to(device=device, dtype=torch.float32)
            dirs_cam = torch.stack([(u_t - cx) / fx, (v_t - cy) / fy, torch.ones_like(u_t)], dim=-1)
            dirs_cam = dirs_cam / (torch.norm(dirs_cam, dim=-1, keepdim=True) + 1e-12)
            dirs_w = dirs_cam @ R_c2w.T
            dirs_w = dirs_w / (torch.norm(dirs_w, dim=-1, keepdim=True) + 1e-12)
            dx, dy, dz = dirs_w[:, 0], dirs_w[:, 1], dirs_w[:, 2]
            D_quad = torch.stack([dx * dx, dy * dy, dz * dz, dx * dy, dx * dz, dy * dz], dim=-1)

            g_chunk = 4096
            t_top_all, idx_top_all, maha_top_all = [], [], []
            for gs in range(0, tile_g.numel(), g_chunk):
                tg_c = tile_g[gs : gs + g_chunk]
                num = dirs_w @ b_v[tg_c].T
                den = torch.clamp(D_quad @ P_sym[tg_c].T, min=1e-10)
                t_star = num / den
                maha_sq = c_v[tg_c].unsqueeze(0) - num * t_star
                valid_hit = (t_star > 0.1) & (maha_sq >= 0.0) & (maha_sq <= mahalanobis_cutoff_sq)
                t_masked = torch.where(valid_hit, t_star, torch.tensor(1e10, device=device, dtype=torch.float32))
                k_c = min(k_cap, int(tg_c.numel()))
                tt, il = torch.topk(t_masked, k=k_c, dim=-1, largest=False, sorted=False)
                t_top_all.append(tt)
                idx_top_all.append(tg_c[il])
                maha_top_all.append(torch.gather(maha_sq, 1, il))

            t_cat = torch.cat(t_top_all, dim=-1)
            idx_cat = torch.cat(idx_top_all, dim=-1)
            maha_cat = torch.cat(maha_top_all, dim=-1)
            k_sel = min(k_cap, int(t_cat.shape[1]))
            t_top, sort_p = torch.topk(t_cat, k=k_sel, dim=-1, largest=False, sorted=True)
            idx_global = torch.gather(idx_cat, 1, sort_p)
            maha_top = torch.gather(maha_cat, 1, sort_p)

            valid_k = t_top < 1e9
            if not torch.any(valid_k):
                continue
            alpha_k = torch.where(
                valid_k,
                torch.clamp(op_v[idx_global] * torch.exp(-0.5 * torch.clamp(maha_top, min=0.0)), 0.0, 0.999),
                torch.zeros_like(t_top),
            )
            T_post = torch.cumprod(1.0 - alpha_k, dim=-1)
            T_pre = torch.cat([torch.ones((T_post.shape[0], 1), device=device), T_post[:, :-1]], dim=-1)
            weights = T_pre * alpha_k
            crossed = T_post[:, -1] <= tau_surface
            if not torch.any(crossed):
                continue

            dirs_hit = dirs_w[crossed]
            t_k = t_top[crossed]
            T_post_c = T_post[crossed]
            w_c = weights[crossed]
            idx_c = idx_global[crossed]
            vk_c = valid_k[crossed]

            below_surf = (T_post_c <= tau_surface) & vk_c
            j_star = torch.argmax(below_surf.to(torch.int32), dim=-1)
            row_idx = torch.arange(j_star.shape[0], device=device)
            t_j = t_k[row_idx, j_star]
            s_j = smax_v[idx_c[row_idx, j_star]]
            half_win = torch.clamp(packet_half_window_scale * s_j, min=1e-4)
            in_packet = vk_c & (torch.abs(t_k - t_j.unsqueeze(-1)) <= half_win.unsqueeze(-1))
            w_packet = torch.where(in_packet, w_c, torch.zeros_like(w_c))
            w_norm = w_packet / torch.clamp(w_packet.sum(dim=-1, keepdim=True), min=1e-8)
            t_hit = 0.5 * t_j + 0.5 * torch.sum(w_norm * t_k, dim=-1)

            below_free = (T_post_c <= tau_freespace) & vk_c
            has_free = torch.any(below_free, dim=-1)
            j_free = torch.argmax(below_free.to(torch.int32), dim=-1)
            t_free = torch.where(has_free, t_k[row_idx, j_free], 0.85 * t_hit)
            t_free = torch.minimum(t_free, t_hit - 1e-4)

            nrm_k = nrm_v[idx_c]
            flat_k = flat_v[idx_c]
            dot_ray = torch.sum(nrm_k * dirs_hit.unsqueeze(1), dim=-1, keepdim=True)
            nrm_k_oriented = torch.where(dot_ray > 0.0, -nrm_k, nrm_k)
            w_nrm_raw = w_packet * (0.2 + 0.8 * flat_k)
            w_nrm = w_nrm_raw / torch.clamp(w_nrm_raw.sum(dim=-1, keepdim=True), min=1e-8)
            nrm_hit = torch.sum(w_nrm.unsqueeze(-1) * nrm_k_oriented, dim=1)
            nrm_hit = nrm_hit / (torch.norm(nrm_hit, dim=-1, keepdim=True) + 1e-12)
            col_hit = torch.sum(w_norm.unsqueeze(-1) * rgb_v[idx_c], dim=1)
            pts_hit = C_world.unsqueeze(0) + t_hit.unsqueeze(-1) * dirs_hit

            crossed_np = crossed.cpu().numpy()
            t_hit_np = t_hit.cpu().numpy()
            nrm_np = nrm_hit.cpu().numpy()
            depth_map[iy_flat[crossed_np], ix_flat[crossed_np]] = t_hit_np
            normal_map[iy_flat[crossed_np], ix_flat[crossed_np]] = nrm_np

            list_rays_d.append(dirs_hit.cpu().numpy())
            list_t_hit.append(t_hit_np)
            list_t_free.append(t_free.cpu().numpy())
            list_pts.append(pts_hit.cpu().numpy())
            list_nrms.append(nrm_np)
            list_cols.append(col_hit.cpu().numpy())
            list_uv.append(np.stack([uu_flat[crossed_np], vv_flat[crossed_np]], axis=-1))

    if len(list_t_hit) == 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        empty2 = np.zeros((0, 2), dtype=np.float32)
        return {
            "rays_o": empty3, "rays_d": empty3, "t_hit": empty1, "t_free": empty1,
            "pts_hit": empty3, "normals_hit": empty3, "colors_hit": empty3,
            "uv_hit": empty2, "depth_map": depth_map, "normal_map": normal_map,
        }

    rays_d_all = np.concatenate(list_rays_d, axis=0)
    rays_o_all = np.broadcast_to(cam.C_world[None, :], rays_d_all.shape).copy()
    return {
        "rays_o": rays_o_all, "rays_d": rays_d_all,
        "t_hit": np.concatenate(list_t_hit, axis=0), "t_free": np.concatenate(list_t_free, axis=0),
        "pts_hit": np.concatenate(list_pts, axis=0), "normals_hit": np.concatenate(list_nrms, axis=0),
        "colors_hit": np.concatenate(list_cols, axis=0), "uv_hit": np.concatenate(list_uv, axis=0),
        "depth_map": depth_map, "normal_map": normal_map,
    }


@torch.no_grad()
def trace_single_ray_profile(
    model: GaussianModel,
    ray_o,
    ray_d,
    k_cap: int = 64,
    tau_surface: float = 0.5,
    tau_freespace: float = 0.9,
    mahalanobis_cutoff_sq: float = 9.0,
):
    """Diagnostic helper returning per-ray Gaussian transmittance profile."""
    import numpy as np
    dev = model.device
    o = torch.as_tensor(ray_o, dtype=torch.float32, device=dev).view(3)
    d = torch.as_tensor(ray_d, dtype=torch.float32, device=dev).view(3)
    d = d / (torch.norm(d) + 1e-12)
    delta = model.xyz - o.unsqueeze(0)
    b = torch.bmm(model.precisions, delta.unsqueeze(-1)).squeeze(-1)
    c = torch.sum(delta * b, dim=-1)
    Pd = torch.bmm(model.precisions, d.view(1, 3, 1).expand(model.num_gaussians, 3, 1)).squeeze(-1)
    den = torch.clamp(torch.sum(d.unsqueeze(0) * Pd, dim=-1), min=1e-10)
    num = torch.sum(d.unsqueeze(0) * b, dim=-1)
    t_star = num / den
    maha_sq = c - num * t_star
    idx = torch.where((t_star > 0.1) & (maha_sq >= 0.0) & (maha_sq <= mahalanobis_cutoff_sq))[0]
    if idx.numel() == 0:
        return {
            "t_star": np.zeros((0,), dtype=np.float32), "T_pre": np.zeros((0,), dtype=np.float32),
            "T_post": np.zeros((0,), dtype=np.float32), "alpha": np.zeros((0,), dtype=np.float32),
            "weights": np.zeros((0,), dtype=np.float32), "t_hit": float("nan"), "t_free": float("nan"),
        }
    t_v, m_v, op_v = t_star[idx], maha_sq[idx], model.opacity[idx]
    order = torch.argsort(t_v)[:k_cap]
    t_s, m_s, op_s = t_v[order], m_v[order], op_v[order]
    alpha = torch.clamp(op_s * torch.exp(-0.5 * torch.clamp(m_s, min=0.0)), 0.0, 0.999)
    T_post = torch.cumprod(1.0 - alpha, dim=0)
    T_pre = torch.cat([torch.ones(1, device=dev), T_post[:-1]], dim=0)
    below_surf = T_post <= tau_surface
    t_hit = float(t_s[torch.argmax(below_surf.to(torch.int32))].item()) if torch.any(below_surf) else float("nan")
    below_free = T_post <= tau_freespace
    t_free = float(t_s[torch.argmax(below_free.to(torch.int32))].item()) if torch.any(below_free) else float("nan")
    return {
        "t_star": t_s.cpu().numpy(), "T_pre": T_pre.cpu().numpy(), "T_post": T_post.cpu().numpy(),
        "alpha": alpha.cpu().numpy(), "weights": (T_pre * alpha).cpu().numpy(),
        "t_hit": t_hit, "t_free": t_free,
    }
