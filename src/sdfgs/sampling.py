"""Sampling of surface, free-space, near-surface, and uniform points.

The surface set is produced by the thesis Gaussian-transmittance estimator:
one point per ray whose first transmittance crossing is at or below 0.5.
Free space is represented by rays up to their first ``T <= 0.9`` crossing.

Nothing in this module reads a ground-truth mesh or point cloud. Cleaning is
purely geometric and camera-derived.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from .cameras import Camera
except ImportError:  # ArgonHigh cameras.py defines CameraPose
    from .cameras import CameraPose as Camera  # type: ignore
from .config import GaussianConfig, SamplingConfig, TransmittanceConfig
from .gaussian import GaussianModel
from .io_utils import ensure_dir, sha256_text
from .transmittance import cull_candidates, transmittance_on_rays


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class SimilarityTransform:
    """``x' = (x - center) * scale``."""
    center: np.ndarray
    scale: float

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, np.float32).reshape(3)
        self.scale = float(self.scale)
        if not np.isfinite(self.center).all() or not np.isfinite(self.scale):
            raise ValueError("transform must be finite")
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def apply(self, points: np.ndarray | torch.Tensor):
        if isinstance(points, torch.Tensor):
            c = torch.as_tensor(self.center, dtype=points.dtype, device=points.device)
            return (points - c) * self.scale
        return (np.asarray(points, np.float32) - self.center) * self.scale

    def inverse(self, points: np.ndarray | torch.Tensor):
        if isinstance(points, torch.Tensor):
            c = torch.as_tensor(self.center, dtype=points.dtype, device=points.device)
            return points / self.scale + c
        return np.asarray(points, np.float32) / self.scale + self.center

    def to_dict(self) -> dict:
        return {"center": self.center.tolist(), "scale": self.scale}

    @classmethod
    def from_dict(cls, d: dict) -> "SimilarityTransform":
        return cls(np.asarray(d["center"], np.float32), float(d["scale"]))


@dataclass
class SurfaceSamples:
    points: torch.Tensor            # (N,3) normalized frame after normalize()
    normals: torch.Tensor           # (N,3), oriented toward the source camera
    weights: torch.Tensor           # (N,) flatness weight in [0,1]
    flatness: torch.Tensor          # (N,) same proxy retained separately
    gaussian_index: torch.Tensor    # (N,) source Gaussian
    camera_index: torch.Tensor      # (N,) source camera
    pixel_x: torch.Tensor           # (N,)
    pixel_y: torch.Tensor           # (N,)
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def subset(self, idx: torch.Tensor) -> "SurfaceSamples":
        return SurfaceSamples(
            self.points[idx], self.normals[idx], self.weights[idx],
            self.flatness[idx], self.gaussian_index[idx], self.camera_index[idx],
            self.pixel_x[idx], self.pixel_y[idx], dict(self.stats),
        )

    def to_numpy(self) -> Dict[str, np.ndarray]:
        return {
            "points": self.points.detach().cpu().numpy(),
            "normals": self.normals.detach().cpu().numpy(),
            "weights": self.weights.detach().cpu().numpy(),
            "flatness": self.flatness.detach().cpu().numpy(),
            "gaussian_index": self.gaussian_index.detach().cpu().numpy(),
            "camera_index": self.camera_index.detach().cpu().numpy(),
            "pixel_x": self.pixel_x.detach().cpu().numpy(),
            "pixel_y": self.pixel_y.detach().cpu().numpy(),
        }

    @classmethod
    def from_numpy(cls, d: Dict[str, np.ndarray], device: str = "cpu") -> "SurfaceSamples":
        def t(k, dtype=torch.float32):
            return torch.as_tensor(np.asarray(d[k]), dtype=dtype, device=device)
        return cls(t("points"), t("normals"), t("weights"), t("flatness"),
                   t("gaussian_index", torch.long), t("camera_index", torch.long),
                   t("pixel_x", torch.long), t("pixel_y", torch.long))


@dataclass
class FreeSpaceRays:
    origins: torch.Tensor      # (M,3)
    dirs: torch.Tensor         # (M,3)
    t_free: torch.Tensor       # (M,)
    camera_index: torch.Tensor # (M,)

    def __len__(self) -> int:
        return int(self.origins.shape[0])

    def subset(self, idx: torch.Tensor) -> "FreeSpaceRays":
        return FreeSpaceRays(self.origins[idx], self.dirs[idx], self.t_free[idx],
                             self.camera_index[idx])

    def to_numpy(self) -> Dict[str, np.ndarray]:
        return {
            "free_origins": self.origins.detach().cpu().numpy(),
            "free_dirs": self.dirs.detach().cpu().numpy(),
            "free_t": self.t_free.detach().cpu().numpy(),
            "free_camera": self.camera_index.detach().cpu().numpy(),
        }


@dataclass
class SampleBundle:
    surface: SurfaceSamples
    free: FreeSpaceRays
    transform: SimilarityTransform
    bounds_min: torch.Tensor
    bounds_max: torch.Tensor
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def statistical_outlier_removal(points: np.ndarray, k: int = 16,
                                std_ratio: float = 2.5) -> np.ndarray:
    """Return a boolean keep-mask using mean distance to the ``k`` neighbours.

    ``k`` is clipped to ``n-1``. Sets with fewer than 3 points are returned
    unchanged (nothing can be judged an outlier reliably).
    """
    points = np.asarray(points, np.float32)
    n = points.shape[0]
    if n < 3:
        return np.ones(n, dtype=bool)
    from scipy.spatial import cKDTree
    kk = int(min(max(1, k), n - 1))
    tree = cKDTree(points)
    dist, _ = tree.query(points, k=kk + 1)
    mean_dist = dist[:, 1:].mean(axis=1)
    mu = float(mean_dist.mean())
    sigma = float(mean_dist.std())
    if sigma < 1e-12:
        return np.ones(n, dtype=bool)
    return mean_dist <= mu + std_ratio * sigma


def connected_component_filter(points: np.ndarray,
                               radius: Optional[float] = None,
                               radius_factor: float = 3.0,
                               min_fraction: float = 0.1) -> np.ndarray:
    """Keep components whose point count is at least ``min_fraction`` of largest.

    Components are connected under a Euclidean radius graph. When ``radius`` is
    omitted it is ``radius_factor * median nearest-neighbour distance``. This is
    an implementation detail of the thesis's "remove small connected components"
    rule, which does not specify the radius.
    """
    points = np.asarray(points, np.float32)
    n = points.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n == 1:
        return np.ones(1, dtype=bool)
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tree = cKDTree(points)
    if radius is None:
        dist, _ = tree.query(points, k=2)
        nn = float(np.median(dist[:, 1]))
        radius = radius_factor * max(nn, 1e-8)
    pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    if pairs.size == 0:
        # every point is its own component
        labels = np.arange(n)
        n_comp = n
    else:
        data = np.ones(len(pairs), np.int8)
        graph = coo_matrix((data, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        n_comp, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels, minlength=n_comp)
    if counts.size == 0:
        return np.zeros(n, dtype=bool)
    keep_labels = counts >= max(1.0, float(min_fraction) * counts.max())
    return keep_labels[labels]


# --------------------------------------------------------------------------- #
# Geometry sampling
# --------------------------------------------------------------------------- #
def _surface_from_rays(
    model: GaussianModel,
    normals_all: torch.Tensor,
    flatness_all: torch.Tensor,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    camera_center: torch.Tensor,
    camera_index: int,
    pixels_xy: Tuple[np.ndarray, np.ndarray],
    gcfg: GaussianConfig,
    tcfg: TransmittanceConfig,
) -> Tuple[SurfaceSamples, FreeSpaceRays, dict]:
    """Extract crossing samples for one camera's rays."""
    candidates = cull_candidates(
        model, origins, dirs,
        cull_sigma=gcfg.cull_sigma,
        max_candidates=gcfg.max_candidates,
        chunk_rays=gcfg.chunk_rays,
    )
    # Process transmittance in chunks to bound padded-tensor memory.
    pts: List[torch.Tensor] = []
    nrm: List[torch.Tensor] = []
    wts: List[torch.Tensor] = []
    flt: List[torch.Tensor] = []
    gidx: List[torch.Tensor] = []
    cidx: List[torch.Tensor] = []
    pxs: List[torch.Tensor] = []
    pys: List[torch.Tensor] = []
    fo: List[torch.Tensor] = []
    fd: List[torch.Tensor] = []
    ft: List[torch.Tensor] = []
    fc: List[torch.Tensor] = []
    n_surface = 0
    n_free = 0
    xs_all, ys_all = pixels_xy
    chunk = max(1, int(gcfg.chunk_rays) * 8)
    with torch.no_grad():
        cov_inv = model.covariance_inv()
        for start in range(0, origins.shape[0], chunk):
            end = min(start + chunk, origins.shape[0])
            res = transmittance_on_rays(
                model, origins[start:end], dirs[start:end], candidates[start:end],
                surface_level=tcfg.level_surface, free_level=tcfg.level_free,
                cov_inv=cov_inv,
            )
            o = origins[start:end]
            d = dirs[start:end]
            sv = res.surface_valid
            if sv.any():
                loc = torch.nonzero(sv, as_tuple=False).squeeze(1)
                depth = res.surface_depth[loc]
                p = o[loc] + depth[:, None] * d[loc]
                gi = res.surface_index[loc]
                safe = gi.clamp_min(0)
                n = normals_all[safe]
                flip = ((camera_center[None, :] - p) * n).sum(-1) < 0
                n = torch.where(flip[:, None], -n, n)
                pts.append(p)
                nrm.append(n)
                flt.append(flatness_all[safe])
                wts.append(flatness_all[safe])
                gidx.append(gi)
                cidx.append(torch.full_like(gi, camera_index))
                pxs.append(torch.as_tensor(xs_all[start:end], dtype=torch.long,
                                           device=o.device)[loc])
                pys.append(torch.as_tensor(ys_all[start:end], dtype=torch.long,
                                           device=o.device)[loc])
                n_surface += int(loc.numel())
            fv = res.free_valid
            if fv.any():
                loc = torch.nonzero(fv, as_tuple=False).squeeze(1)
                fo.append(o[loc])
                fd.append(d[loc])
                ft.append(res.free_depth[loc])
                fc.append(torch.full((loc.numel(),), camera_index, dtype=torch.long,
                                     device=o.device))
                n_free += int(loc.numel())
    device = model.positions.device
    if not pts:
        surface = SurfaceSamples(
            torch.zeros(0, 3, device=device), torch.zeros(0, 3, device=device),
            torch.zeros(0, device=device), torch.zeros(0, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )
    else:
        surface = SurfaceSamples(
            torch.cat(pts), torch.cat(nrm), torch.cat(wts), torch.cat(flt),
            torch.cat(gidx), torch.cat(cidx), torch.cat(pxs), torch.cat(pys),
        )
    if not fo:
        free = FreeSpaceRays(torch.zeros(0, 3, device=device),
                             torch.zeros(0, 3, device=device),
                             torch.zeros(0, device=device),
                             torch.zeros(0, dtype=torch.long, device=device))
    else:
        free = FreeSpaceRays(torch.cat(fo), torch.cat(fd), torch.cat(ft),
                             torch.cat(fc))
    stats = {"n_surface_raw": len(surface), "n_free_raw": len(free),
             "n_rays": int(origins.shape[0])}
    return surface, free, stats


def build_samples(
    model: GaussianModel,
    cameras: Sequence[Camera],
    gcfg: GaussianConfig,
    tcfg: TransmittanceConfig,
    scfg: SamplingConfig,
    device: str = "cpu",
    cache_path: Optional[str | Path] = None,
    max_rays_per_camera: Optional[int] = None,
) -> SampleBundle:
    """Run the transmittance estimator over the selected cameras and clean.

    The returned tensors live on ``device``. The Gaussian model is transformed
    in place only by :func:`normalize_bundle`, not here.
    """
    if len(cameras) == 0:
        raise ValueError("no cameras supplied")
    if len(model) == 0:
        raise ValueError("empty Gaussian model")
    use = list(cameras[: gcfg.n_cameras])
    rng = np.random.default_rng(scfg.seed)
    device_t = torch.device(device)
    if model.positions.device != device_t:
        raise ValueError(
            f"Gaussian model is on {model.positions.device} but sampling device is "
            f"{device_t}; load the model on the requested device"
        )
    with torch.no_grad():
        normals_all = model.estimated_normals()
        flatness_all = model.flatness()
    surfaces: List[SurfaceSamples] = []
    frees: List[FreeSpaceRays] = []
    per_camera = []
    for ci, cam in enumerate(use):
        o_np, d_np, xs, ys = cam.rays(
            stride=gcfg.pixel_stride, max_rays=max_rays_per_camera, generator=rng)
        o = torch.as_tensor(o_np, dtype=torch.float32, device=device_t)
        d = torch.as_tensor(d_np, dtype=torch.float32, device=device_t)
        center = torch.as_tensor(cam.center, dtype=torch.float32, device=device_t)
        s, f, st = _surface_from_rays(
            model, normals_all, flatness_all, o, d, center, ci, (xs, ys), gcfg, tcfg)
        surfaces.append(s)
        frees.append(f)
        per_camera.append({"camera": ci, "img_name": cam.img_name, **st})
    points = torch.cat([s.points for s in surfaces]) if surfaces else torch.zeros(0, 3)
    normals = torch.cat([s.normals for s in surfaces])
    weights = torch.cat([s.weights for s in surfaces])
    flat = torch.cat([s.flatness for s in surfaces])
    gidx = torch.cat([s.gaussian_index for s in surfaces])
    cidx = torch.cat([s.camera_index for s in surfaces])
    px = torch.cat([s.pixel_x for s in surfaces])
    py = torch.cat([s.pixel_y for s in surfaces])
    if len(points) == 0:
        raise RuntimeError(
            "transmittance sampling produced zero surface points. The Gaussian "
            "model may be empty, the cameras may not face the scene, or the "
            "surface level may never be reached. This is a hard failure, not a "
            "synthetic fallback."
        )
    free_o = torch.cat([f.origins for f in frees]) if frees else torch.zeros(0, 3)
    free_d = torch.cat([f.dirs for f in frees]) if frees else torch.zeros(0, 3)
    free_t = torch.cat([f.t_free for f in frees]) if frees else torch.zeros(0)
    free_c = torch.cat([f.camera_index for f in frees]) if frees else torch.zeros(0, dtype=torch.long)

    # Cleaning in numpy (CPU), then back to device.
    p_np = points.detach().cpu().numpy()
    stats: dict = {
        "n_cameras_used": len(use),
        "n_surface_before_cleaning": int(p_np.shape[0]),
        "n_free_rays": int(free_t.numel()),
        "per_camera": per_camera,
        "pixel_stride": gcfg.pixel_stride,
        "pixel_stride_original": gcfg.pixel_stride,
    }
    keep = statistical_outlier_removal(p_np, scfg.sor_k, scfg.sor_std)
    stats["n_removed_sor"] = int((~keep).sum())
    p_np = p_np[keep]
    if p_np.shape[0] == 0:
        raise RuntimeError("statistical outlier removal removed every surface point")
    n_before_cc = p_np.shape[0]
    cc = connected_component_filter(
        p_np, radius_factor=scfg.component_radius_factor,
        min_fraction=scfg.component_min_fraction)
    stats["n_removed_component"] = int((~cc).sum())
    stats["n_surface_clean"] = int(cc.sum())
    stats["n_removed_total"] = int((~keep).sum() + (~cc).sum())
    keep_idx = torch.nonzero(torch.from_numpy(keep), as_tuple=False).squeeze(1)
    keep_idx = keep_idx[torch.from_numpy(cc)]
    keep_idx = keep_idx.to(points.device)
    surface_clean = SurfaceSamples(
        points[keep_idx], normals[keep_idx], weights[keep_idx], flat[keep_idx],
        gidx[keep_idx], cidx[keep_idx], px[keep_idx], py[keep_idx], stats,
    )
    stats["normal_flip_fraction"] = _orientation_flip_fraction(surface_clean, use)
    stats["flatness_mean"] = float(surface_clean.flatness.mean())
    stats["n_kept_fraction"] = float(surface_clean.points.shape[0] / max(1, n_before_cc))
    free = FreeSpaceRays(free_o, free_d, free_t, free_c)
    bounds_min = surface_clean.points.min(0).values
    bounds_max = surface_clean.points.max(0).values
    bundle = SampleBundle(surface_clean, free, SimilarityTransform(
        np.zeros(3, np.float32), 1.0), bounds_min, bounds_max, stats)
    if cache_path is not None:
        save_bundle(bundle, cache_path)
    return bundle


def _orientation_flip_fraction(surface: SurfaceSamples,
                               cameras: Sequence[Camera]) -> float:
    if len(surface) == 0:
        return 0.0
    centers = torch.stack([
        torch.as_tensor(cameras[int(i)].center, dtype=torch.float32,
                        device=surface.points.device)
        for i in surface.camera_index
    ])
    view = centers - surface.points
    # Normals already oriented; a negative dot would indicate an error.
    flipped = ((surface.normals * view).sum(-1) < 0).float().mean()
    return float(flipped)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def normalize_bundle(bundle: SampleBundle, model: GaussianModel,
                     radius: float = 0.8) -> SampleBundle:
    """Map cleaned surface samples to a sphere of ``radius`` and move Gaussians.

    The transform is derived only from the Gaussian-derived surface samples and
    the camera-derived free-space rays. It is recorded so the mesh can be mapped
    back to the original frame for evaluation.
    """
    if len(bundle.surface) < 2:
        raise ValueError("need at least two surface samples for normalization")
    pts = bundle.surface.points.detach().cpu().numpy()
    center = ((pts.min(0) + pts.max(0)) / 2.0).astype(np.float32)
    max_dist = float(np.linalg.norm(pts - center, axis=1).max())
    if not np.isfinite(max_dist) or max_dist <= 1e-9:
        raise ValueError("degenerate surface sample cloud")
    scale = float(radius) / max_dist
    transform = SimilarityTransform(center, scale)
    model.apply_similarity(scale, torch.as_tensor(center, dtype=model.positions.dtype,
                                                 device=model.positions.device))
    dev = bundle.surface.points.device
    surface = SurfaceSamples(
        transform.apply(bundle.surface.points),
        bundle.surface.normals.clone(),  # normals are translation/scale invariant
        bundle.surface.weights.clone(),
        bundle.surface.flatness.clone(),
        bundle.surface.gaussian_index.clone(),
        bundle.surface.camera_index.clone(),
        bundle.surface.pixel_x.clone(),
        bundle.surface.pixel_y.clone(),
        dict(bundle.surface.stats),
    )
    free = FreeSpaceRays(
        transform.apply(bundle.free.origins),
        bundle.free.dirs.clone(),
        bundle.free.t_free * scale,
        bundle.free.camera_index.clone(),
    )
    pts_np = surface.points.detach().cpu().numpy()
    stats = dict(bundle.stats)
    stats.update({
        "normalization_center": center.tolist(),
        "normalization_scale": scale,
        "normalized_radius": float(np.linalg.norm(pts_np, axis=1).max()),
        "bounds_min": pts_np.min(0).tolist(),
        "bounds_max": pts_np.max(0).tolist(),
    })
    return SampleBundle(
        surface, free, transform,
        surface.points.min(0).values, surface.points.max(0).values, stats,
    )


def transform_cameras(cameras: Sequence[Camera],
                      transform: SimilarityTransform) -> List[Camera]:
    return [c.transformed(transform.scale, transform.center) for c in cameras]


# --------------------------------------------------------------------------- #
# Batch samplers (deterministic given a generator)
# --------------------------------------------------------------------------- #
def sample_indices(n: int, batch: int, generator: torch.Generator,
                   replace: Optional[bool] = None) -> torch.Tensor:
    if n <= 0:
        raise ValueError("cannot sample from an empty set")
    if batch <= 0:
        raise ValueError("batch must be positive")
    if replace is None:
        replace = batch > n
    if replace:
        return torch.randint(0, n, (batch,), generator=generator, dtype=torch.long)
    return torch.randperm(n, generator=generator, dtype=torch.long)[:batch]


def sample_surface_batch(surface: SurfaceSamples, batch: int,
                         generator: torch.Generator) -> Tuple[torch.Tensor, ...]:
    idx = sample_indices(len(surface), batch, generator).to(surface.points.device)
    return surface.points[idx], surface.normals[idx], surface.weights[idx]


def sample_uniform_points(batch: int, bounds_min: torch.Tensor,
                          bounds_max: torch.Tensor,
                          generator: torch.Generator) -> torch.Tensor:
    if bounds_min.shape != (3,) or bounds_max.shape != (3,):
        raise ValueError("bounds must be (3,)")
    if (bounds_max <= bounds_min).any():
        raise ValueError("bounds_max must exceed bounds_min")
    u = torch.rand((batch, 3), generator=generator,
                   dtype=bounds_min.dtype, device=bounds_min.device)
    return bounds_min + u * (bounds_max - bounds_min)


def sample_near_surface(points: torch.Tensor, batch: int, jitter_sigma: float,
                        generator: torch.Generator) -> torch.Tensor:
    if points.shape[0] == 0:
        raise ValueError("no surface points for near-surface sampling")
    idx = sample_indices(points.shape[0], batch, generator).to(points.device)
    noise = torch.randn((batch, 3), generator=generator, dtype=points.dtype,
                        device=points.device) * float(jitter_sigma)
    return points[idx] + noise


def sample_free_space(free: FreeSpaceRays, batch: int,
                      generator: torch.Generator,
                      margin_fraction: float = 0.05) -> torch.Tensor:
    """Uniform point on each selected ray before ``(1-margin) * t_free``."""
    if len(free) == 0:
        raise ValueError(
            "no free-space rays with a T<=0.9 crossing; free-space loss "
            "cannot be evaluated"
        )
    if not (0.0 <= margin_fraction < 1.0):
        raise ValueError("margin_fraction must be in [0,1)")
    idx = sample_indices(len(free), batch, generator).to(free.t_free.device)
    t_max = free.t_free[idx] * (1.0 - float(margin_fraction))
    u = torch.rand((batch,), generator=generator, dtype=free.t_free.dtype,
                   device=free.t_free.device)
    t = u * t_max
    return free.origins[idx] + t[:, None] * free.dirs[idx]


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def sample_cache_key(model: GaussianModel, cameras: Sequence[Camera],
                     gcfg: GaussianConfig, tcfg: TransmittanceConfig,
                     scfg: SamplingConfig) -> str:
    """Hash the inputs that determine the sample set (no ground truth)."""
    h = hashlib.sha256()
    h.update(np.asarray([len(model), gcfg.pixel_stride, gcfg.max_candidates,
                         gcfg.cull_sigma, gcfg.min_opacity, tcfg.level_surface,
                         tcfg.level_free, scfg.sor_k, scfg.sor_std,
                         scfg.component_radius_factor,
                         scfg.component_min_fraction, scfg.seed], np.float64).tobytes())
    # Cheaper and more stable than hashing hundreds of thousands of floats:
    pos = model.positions.detach().cpu().numpy()
    if pos.size:
        h.update(np.asarray(pos.shape, np.int64).tobytes())
        h.update(np.asarray(pos.mean(0), np.float64).tobytes())
        h.update(np.asarray(pos.std(0), np.float64).tobytes())
        h.update(str(float(pos.sum())).encode())
    for cam in cameras:
        h.update(np.asarray(cam.center, np.float64).tobytes())
        h.update(np.asarray(cam.K, np.float64).tobytes())
        h.update(np.asarray([cam.H, cam.W], np.int64).tobytes())
        h.update(str(cam.img_name).encode())
    h.update(str(model.source_path).encode())
    return h.hexdigest()


def save_bundle(bundle: SampleBundle, path: str | Path) -> Path:
    """Save the sample bundle as a compressed ``.npz`` (with the transform)."""
    path = Path(path)
    ensure_dir(path.parent)
    arrays = dict(bundle.surface.to_numpy())
    arrays.update(bundle.free.to_numpy())
    arrays["transform_center"] = bundle.transform.center
    arrays["transform_scale"] = np.asarray([bundle.transform.scale])
    arrays["bounds_min"] = bundle.bounds_min.detach().cpu().numpy()
    arrays["bounds_max"] = bundle.bounds_max.detach().cpu().numpy()
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_bundle(path: str | Path, device: str = "cpu") -> SampleBundle:
    data = np.load(str(path))
    surface = SurfaceSamples.from_numpy({k: data[k] for k in (
        "points", "normals", "weights", "flatness", "gaussian_index",
        "camera_index", "pixel_x", "pixel_y")}, device=device)
    free = FreeSpaceRays(
        torch.as_tensor(data["free_origins"], dtype=torch.float32, device=device),
        torch.as_tensor(data["free_dirs"], dtype=torch.float32, device=device),
        torch.as_tensor(data["free_t"], dtype=torch.float32, device=device),
        torch.as_tensor(data["free_camera"], dtype=torch.long, device=device),
    )
    tr = SimilarityTransform(data["transform_center"], float(data["transform_scale"][0]))
    return SampleBundle(
        surface, free, tr,
        torch.as_tensor(data["bounds_min"], dtype=torch.float32, device=device),
        torch.as_tensor(data["bounds_max"], dtype=torch.float32, device=device),
        {},
    )


# --------------------------------------------------------------------------- #
# ArgonHigh MVC Surface Extraction & IMLS Supervision Dataset
# --------------------------------------------------------------------------- #
@dataclass
class SupervisionDataset:
    """Normalized & World-Space Geometric Supervision Dataset for SDF Training & Refinement."""

    pts_world: np.ndarray
    normals_world: np.ndarray
    colors_rgb: np.ndarray
    center: np.ndarray
    scale_norm: float
    pts_norm: np.ndarray
    normals_norm: np.ndarray
    q_band_norm: np.ndarray
    sdf_band_norm: np.ndarray
    nrm_band_norm: np.ndarray
    free_pts_norm: np.ndarray
    free_dist_norm: np.ndarray

    @classmethod
    def from_npz(cls, cache_path: str | Path) -> "SupervisionDataset":
        data = np.load(str(cache_path))
        return cls(
            pts_world=np.asarray(data["pts_world"], dtype=np.float32),
            normals_world=np.asarray(data["nrms_world"], dtype=np.float32),
            colors_rgb=np.asarray(data["cols_rgb"], dtype=np.float32),
            center=np.asarray(data["center"], dtype=np.float32),
            scale_norm=float(np.asarray(data["scale_norm"]).ravel()[0]),
            pts_norm=np.asarray(data["pts_norm"], dtype=np.float32),
            normals_norm=np.asarray(data["nrms_norm"], dtype=np.float32),
            q_band_norm=np.asarray(data["q_band"], dtype=np.float32),
            sdf_band_norm=np.asarray(data["sdf_band"], dtype=np.float32),
            nrm_band_norm=np.asarray(data["nrm_band"], dtype=np.float32),
            free_pts_norm=np.asarray(data["free_pts"], dtype=np.float32),
            free_dist_norm=np.asarray(data["free_dist"], dtype=np.float32),
        )


def _refine_normals_pca_knn(
    pts: np.ndarray,
    normals_init: np.ndarray,
    k: int = 24,
    pca_blend: float = 0.35,
) -> Tuple[np.ndarray, float]:
    """Refine normals using local k-NN covariance PCA blended toward initial outward normals."""
    from scipy.spatial import cKDTree
    if len(pts) < k + 2:
        return normals_init, 1.0
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=k, workers=-1)
    nbrs = pts[nn_idx]
    diff = nbrs - nbrs.mean(axis=1, keepdims=True)
    n_pts = len(pts)
    chunk = 50000
    pca_normals = np.empty_like(normals_init)
    for s in range(0, n_pts, chunk):
        e = min(n_pts, s + chunk)
        d_c = diff[s:e]
        cov = np.einsum("bki,bkj->bij", d_c, d_c) / float(k)
        _, evecs = np.linalg.eigh(cov)
        n_pca = evecs[:, :, 0].astype(np.float32)
        dot = np.sum(n_pca * normals_init[s:e], axis=-1, keepdims=True)
        pca_normals[s:e] = np.where(dot < 0.0, -n_pca, n_pca)
    blended = (1.0 - pca_blend) * normals_init + pca_blend * pca_normals
    blended /= np.linalg.norm(blended, axis=-1, keepdims=True) + 1e-12
    sub_idx = np.arange(0, n_pts, max(1, n_pts // 20000))
    agreement = float(np.mean(np.sum(blended[sub_idx, None, :] * blended[nn_idx[sub_idx, 1:9]], axis=-1) > 0.0))
    return blended.astype(np.float32), agreement


def extract_mvc_point_cloud(
    model: GaussianModel,
    cameras: Sequence[Camera],
    stride: int = 4,
    tau_surface: float = 0.5,
    tau_freespace: float = 0.9,
    min_consistent_views: int = 2,
    rel_depth_tol: float = 0.015,
    normal_cos_tol: float = 0.5,
    use_alpha_masks: bool = True,
    keep_largest_cc: bool = True,
    cc_radius_quantile: float = 0.025,
    cameras_npz_path: Optional[str | Path] = None,
    plane_mat_path: Optional[str | Path] = None,
    plane_margin_mm: float = -2.0,
    mvc_thresh_mm: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Run ray-Gaussian transmittance across cameras and filter via Multi-View Consistency (MVC)."""
    import scipy.io as sio
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from .cameras import compute_colmap_to_dtu_sim3, transform_points_sim3
    from .transmittance import render_camera_transmittance_gpu

    sim3_cache: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
    if cameras_npz_path is not None and Path(cameras_npz_path).exists():
        try:
            sim_s_pre, sim_R_pre, sim_t_pre = compute_colmap_to_dtu_sim3(list(cameras), cameras_npz_path)
            sim3_cache = (float(sim_s_pre), sim_R_pre, sim_t_pre)
        except Exception:
            sim3_cache = None

    n_cams = len(cameras)
    view_results = []
    H_s, W_s = 0, 0
    for cam in cameras:
        res = render_camera_transmittance_gpu(
            model=model,
            cam=cam,
            stride=stride,
            tau_surface=tau_surface,
            tau_freespace=tau_freespace,
            use_alpha_mask=use_alpha_masks,
        )
        view_results.append(res)
        H_s, W_s = res["depth_map"].shape

    depth_maps = np.stack([r["depth_map"] for r in view_results], axis=0)
    normal_maps = np.stack([r["normal_map"] for r in view_results], axis=0)
    R_w2c_all = np.stack([c.R_w2c for c in cameras], axis=0)
    t_w2c_all = np.stack([c.t_w2c for c in cameras], axis=0)
    fx_all = np.array([c.fx for c in cameras], dtype=np.float32)
    fy_all = np.array([c.fy for c in cameras], dtype=np.float32)
    cx_all = np.array([c.cx for c in cameras], dtype=np.float32)
    cy_all = np.array([c.cy for c in cameras], dtype=np.float32)
    C_all = np.stack([c.C_world for c in cameras], axis=0)[:, None, :]

    raw_total = 0
    mvc_pts_list, mvc_nrm_list, mvc_col_list = [], [], []
    free_pts_list, free_dist_list = [], []
    rng = np.random.default_rng(42)

    for v_idx, res in enumerate(view_results):
        pts, nrms, cols = res["pts_hit"], res["normals_hit"], res["colors_hit"]
        rays_o, rays_d = res["rays_o"], res["rays_d"]
        t_hit, t_free = res["t_hit"], res["t_free"]
        M = len(pts)
        raw_total += M
        if M == 0:
            continue

        X_cam = np.einsum("vij,mj->vmi", R_w2c_all, pts) + t_w2c_all[:, None, :]
        z_proj = X_cam[:, :, 2]
        u_proj = fx_all[:, None] * (X_cam[:, :, 0] / np.maximum(z_proj, 1e-4)) + cx_all[:, None]
        v_proj = fy_all[:, None] * (X_cam[:, :, 1] / np.maximum(z_proj, 1e-4)) + cy_all[:, None]
        ix = np.rint((u_proj - (stride // 2)) / stride).astype(np.int32)
        iy = np.rint((v_proj - (stride // 2)) / stride).astype(np.int32)
        in_bounds = (z_proj > 0.1) & (ix >= 0) & (ix < W_s) & (iy >= 0) & (iy < H_s)
        ix_c = np.clip(ix, 0, W_s - 1)
        iy_c = np.clip(iy, 0, H_s - 1)

        v_arange = np.arange(n_cams)[:, None]
        d_lookup = depth_maps[v_arange, iy_c, ix_c]
        n_lookup = normal_maps[v_arange, iy_c, ix_c, :]
        t_proj = np.linalg.norm(pts[None, :, :] - C_all, axis=-1)
        rel_err = np.abs(t_proj - d_lookup) / np.maximum(t_proj, 1e-4)
        if mvc_thresh_mm is not None and sim3_cache is not None:
            depth_ok = (np.abs(t_proj - d_lookup) * sim3_cache[0]) <= float(mvc_thresh_mm)
        else:
            depth_ok = rel_err <= rel_depth_tol
        cos_sim = np.sum(n_lookup * nrms[None, :, :], axis=-1)

        consistent = in_bounds & np.isfinite(d_lookup) & depth_ok & (cos_sim >= normal_cos_tol)
        consistent[v_idx, :] = False
        keep = np.sum(consistent, axis=0) >= min_consistent_views
        if np.any(keep):
            mvc_pts_list.append(pts[keep])
            mvc_nrm_list.append(nrms[keep])
            mvc_col_list.append(cols[keep])
            ro_k, rd_k, th_k, tf_k = rays_o[keep], rays_d[keep], t_hit[keep], t_free[keep]
            n_k = len(th_k)
            sub = rng.choice(n_k, size=min(n_k, 1600), replace=False)
            for frac in [0.35, 0.65, 0.88]:
                t_sample = frac * tf_k[sub]
                free_pts_list.append(ro_k[sub] + t_sample[:, None] * rd_k[sub])
                free_dist_list.append(np.maximum(th_k[sub] - t_sample, 1e-3))

    if len(mvc_pts_list) == 0:
        raise RuntimeError("No points survived Multi-View Consistency filtering.")

    pts_mvc = np.concatenate(mvc_pts_list, axis=0).astype(np.float32)
    nrms_mvc = np.concatenate(mvc_nrm_list, axis=0).astype(np.float32)
    cols_mvc = np.concatenate(mvc_col_list, axis=0).astype(np.float32)
    free_pts = np.concatenate(free_pts_list, axis=0).astype(np.float32)
    free_dist = np.concatenate(free_dist_list, axis=0).astype(np.float32)
    n_after_mvc = len(pts_mvc)

    if cameras_npz_path is not None and Path(cameras_npz_path).exists():
        try:
            sim_s, sim_R, sim_t = compute_colmap_to_dtu_sim3(list(cameras), cameras_npz_path)
            pts_dtu = transform_points_sim3(pts_mvc, sim_s, sim_R, sim_t)
            npz_cal = np.load(cameras_npz_path)
            if "scale_mat_0" in npz_cal:
                S0 = npz_cal["scale_mat_0"].astype(np.float32)
                in_sphere = np.linalg.norm(pts_dtu - S0[:3, 3][None, :], axis=-1) <= (1.08 * float(S0[0, 0]))
            else:
                in_sphere = np.ones(len(pts_dtu), dtype=bool)
            above_plane = np.ones(len(pts_dtu), dtype=bool)
            if not use_alpha_masks and plane_mat_path is not None and Path(plane_mat_path).exists():
                P_plane = sio.loadmat(str(plane_mat_path))["P"].astype(np.float32).ravel()
                pts_hom = np.concatenate([pts_dtu, np.ones((len(pts_dtu), 1), dtype=np.float32)], axis=-1)
                above_plane = (pts_hom @ P_plane) >= plane_margin_mm
            cal_keep = in_sphere & above_plane
            if np.sum(cal_keep) > 5000:
                pts_mvc, nrms_mvc, cols_mvc = pts_mvc[cal_keep], nrms_mvc[cal_keep], cols_mvc[cal_keep]
        except Exception as exc:
            print(f"[sampling] Calibration pre-filter skipped: {exc}")

    if keep_largest_cc and len(pts_mvc) > 2000:
        if len(pts_mvc) > 250000:
            sub_idx = rng.choice(len(pts_mvc), size=250000, replace=False)
            pts_mvc, nrms_mvc, cols_mvc = pts_mvc[sub_idx], nrms_mvc[sub_idx], cols_mvc[sub_idx]
        tree = cKDTree(pts_mvc)
        dists, nn_idx = tree.query(pts_mvc, k=12, workers=-1)
        r_thresh = float(np.quantile(dists[:, -1], 1.0 - cc_radius_quantile)) * 2.2
        valid_edges = dists[:, 1:] <= r_thresh
        rows = np.repeat(np.arange(len(pts_mvc)), 11)[valid_edges.ravel()]
        cols_g = nn_idx[:, 1:].ravel()[valid_edges.ravel()]
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols_g)), shape=(len(pts_mvc), len(pts_mvc)))
        n_comp, labels = connected_components(adj, directed=False)
        if n_comp > 1:
            counts = np.bincount(labels)
            max_c = counts.max()
            main_comp = int(np.argmax(counts))
            keep_comp = np.zeros(n_comp, dtype=bool)
            keep_comp[main_comp] = True
            main_centroid = pts_mvc[labels == main_comp].mean(axis=0)
            main_span = np.percentile(np.linalg.norm(pts_mvc[labels == main_comp] - main_centroid, axis=-1), 95)
            for cid in range(n_comp):
                if counts[cid] >= 0.05 * max_c:
                    c_centroid = pts_mvc[labels == cid].mean(axis=0)
                    if np.linalg.norm(c_centroid - main_centroid) <= 1.35 * main_span:
                        keep_comp[cid] = True
            cc_mask = keep_comp[labels]
            pts_mvc, nrms_mvc, cols_mvc = pts_mvc[cc_mask], nrms_mvc[cc_mask], cols_mvc[cc_mask]

    nrms_mvc, nrm_agreement = _refine_normals_pca_knn(pts_mvc, nrms_mvc, k=24, pca_blend=0.35)
    stats = {
        "raw_ray_hits": int(raw_total),
        "mvc_filtered_hits": int(n_after_mvc),
        "final_surface_points": int(len(pts_mvc)),
        "mvc_retention_ratio": float(len(pts_mvc) / max(raw_total, 1)),
        "free_space_samples": int(len(free_pts)),
        "normal_neighbor_agreement": float(nrm_agreement),
    }
    return pts_mvc, nrms_mvc, cols_mvc, free_pts, free_dist, stats


def build_imls_supervision_dataset(
    pts_world: np.ndarray,
    normals_world: np.ndarray,
    colors_rgb: np.ndarray,
    free_pts_world: np.ndarray,
    free_dist_world: np.ndarray,
    num_band_samples: int = 350000,
    imls_knn: int = 16,
    padding_factor: float = 1.15,
    seed: int = 42,
) -> SupervisionDataset:
    """Normalize surface points into [-1, 1]^3 and precompute multi-scale IMLS targets."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    p_min = np.percentile(pts_world, 0.2, axis=0)
    p_max = np.percentile(pts_world, 99.8, axis=0)
    center = (0.5 * (p_min + p_max)).astype(np.float32)
    half_span = float(np.max(np.abs(pts_world - center[None, :])))
    scale_norm = float(half_span * padding_factor)

    pts_norm = ((pts_world - center[None, :]) / scale_norm).astype(np.float32)
    normals_norm = (normals_world / (np.linalg.norm(normals_world, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)

    free_norm = ((free_pts_world - center[None, :]) / scale_norm).astype(np.float32)
    free_d_norm = (free_dist_world / scale_norm).astype(np.float32)
    in_box = np.all(np.abs(free_norm) <= 0.98, axis=-1)
    free_norm, free_d_norm = free_norm[in_box], free_d_norm[in_box]

    tree = cKDTree(pts_norm)
    n_fine = int(0.45 * num_band_samples)
    n_med = int(0.35 * num_band_samples)
    n_coarse = num_band_samples - n_fine - n_med

    qf = pts_norm[rng.integers(0, len(pts_norm), size=n_fine)] + rng.normal(0.0, 0.004, size=(n_fine, 1)).astype(np.float32) * normals_norm[rng.integers(0, len(pts_norm), size=n_fine)]
    qm = pts_norm[rng.integers(0, len(pts_norm), size=n_med)] + rng.normal(0.0, 0.015, size=(n_med, 1)).astype(np.float32) * normals_norm[rng.integers(0, len(pts_norm), size=n_med)]
    qc = pts_norm[rng.integers(0, len(pts_norm), size=n_coarse)] + rng.uniform(-0.05, 0.05, size=(n_coarse, 3)).astype(np.float32)
    q_band = np.clip(np.concatenate([qf, qm, qc], axis=0), -0.98, 0.98).astype(np.float32)

    chunk = 50000
    sdf_band = np.empty((len(q_band),), dtype=np.float32)
    nrm_band = np.empty((len(q_band), 3), dtype=np.float32)
    for s in range(0, len(q_band), chunk):
        e = min(len(q_band), s + chunk)
        q_c = q_band[s:e]
        dists, nn_idx = tree.query(q_c, k=imls_knn, workers=-1)
        sigma = np.maximum(dists[:, 2:3], 1e-4)
        w = np.exp(-0.5 * (dists / sigma) ** 2).astype(np.float32)
        w /= np.sum(w, axis=-1, keepdims=True) + 1e-12
        p_nn, n_nn = pts_norm[nn_idx], normals_norm[nn_idx]
        proj = np.sum((q_c[:, None, :] - p_nn) * n_nn, axis=-1)
        sdf_band[s:e] = np.sum(w * proj, axis=-1)
        nrm_c = np.sum(w[:, :, None] * n_nn, axis=1)
        nrm_band[s:e] = nrm_c / (np.linalg.norm(nrm_c, axis=-1, keepdims=True) + 1e-12)

    if len(free_norm) > 0:
        d_nn_free, idx_nn_free = tree.query(free_norm, k=1, workers=-1)
        vec_free = free_norm - pts_norm[idx_nn_free]
        sign_free = np.sum(vec_free * normals_norm[idx_nn_free], axis=-1)
        valid_free = (d_nn_free >= 0.008) & (sign_free > 0.0)
        free_norm = free_norm[valid_free]
        free_d_norm = np.minimum(free_d_norm[valid_free], d_nn_free[valid_free].astype(np.float32))

    return SupervisionDataset(
        pts_world=pts_world, normals_world=normals_world, colors_rgb=colors_rgb,
        center=center, scale_norm=scale_norm, pts_norm=pts_norm, normals_norm=normals_norm,
        q_band_norm=q_band, sdf_band_norm=sdf_band, nrm_band_norm=nrm_band,
        free_pts_norm=free_norm, free_dist_norm=free_d_norm,
    )
