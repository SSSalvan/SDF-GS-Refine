"""SDF-GS Refine: Gaussian-transmittance surface transfer, SDF refinement, and NBA-SDF v2."""

__version__ = "0.2.0"

from .cameras import (
    CameraPose,
    load_cameras_json,
    compute_colmap_to_dtu_sim3,
    transform_points_sim3,
    transform_points_dtu_to_colmap,
    generate_camera_rays,
    auto_resolve_scan_paths,
    validate_scan_paths,
)
from .gaussian import GaussianModel, quat_to_rotmat, quat_to_rotmat_torch
from .transmittance import (
    cull_candidates,
    transmittance_on_rays,
    find_crossing,
    render_camera_transmittance_gpu,
    trace_single_ray_profile,
)
from .sampling import (
    SupervisionDataset,
    extract_mvc_point_cloud,
    build_imls_supervision_dataset,
)
from .sdf import (
    SDFNetwork,
    ProgressiveFourierEncoding,
    MultiResolutionHashEncoding,
    HybridSDFNetwork,
    LegacyPyramidSDFNetwork,
    build_imls_grids,
    load_sdf_network_from_checkpoint,
)
from .losses import SDFTrainingLoss
from .optimize import train_sdf_stage1, set_random_seed, save_stage1_checkpoint
from .refinement import refine_joint_sdf_gaussians
from .mesh import (
    evaluate_sdf_hierarchical,
    newton_raphson_zero_level_projection,
    imls_surface_detail_projection,
    extract_sdf_mesh,
)
from .evaluation import (
    THESIS_HISTORICAL_BASELINES,
    load_dtu_gt_points,
    evaluate_dtu_point_cloud,
    evaluate_mesh_on_dtu,
    evaluate_dtu_mesh,
    compute_mesh_topology_metrics,
    generate_reconstruction_comparison_figures,
)
from .nba_sdf import (
    NBASDFConfig,
    NormalBilateralAnisotropicField,
    ConsensusGatedCoupledRefiner,
    adaptive_anisotropic_support_trim,
    coupled_neural_bilateral_projection,
    extract_nba_sdf_mesh,
)

__all__ = [
    "__version__",
    "CameraPose",
    "load_cameras_json",
    "compute_colmap_to_dtu_sim3",
    "transform_points_sim3",
    "transform_points_dtu_to_colmap",
    "generate_camera_rays",
    "auto_resolve_scan_paths",
    "validate_scan_paths",
    "GaussianModel",
    "quat_to_rotmat",
    "quat_to_rotmat_torch",
    "cull_candidates",
    "transmittance_on_rays",
    "find_crossing",
    "render_camera_transmittance_gpu",
    "trace_single_ray_profile",
    "SupervisionDataset",
    "extract_mvc_point_cloud",
    "build_imls_supervision_dataset",
    "SDFNetwork",
    "ProgressiveFourierEncoding",
    "MultiResolutionHashEncoding",
    "HybridSDFNetwork",
    "LegacyPyramidSDFNetwork",
    "build_imls_grids",
    "load_sdf_network_from_checkpoint",
    "SDFTrainingLoss",
    "train_sdf_stage1",
    "set_random_seed",
    "save_stage1_checkpoint",
    "refine_joint_sdf_gaussians",
    "evaluate_sdf_hierarchical",
    "newton_raphson_zero_level_projection",
    "imls_surface_detail_projection",
    "extract_sdf_mesh",
    "THESIS_HISTORICAL_BASELINES",
    "load_dtu_gt_points",
    "evaluate_dtu_point_cloud",
    "evaluate_mesh_on_dtu",
    "evaluate_dtu_mesh",
    "compute_mesh_topology_metrics",
    "generate_reconstruction_comparison_figures",
    "NBASDFConfig",
    "NormalBilateralAnisotropicField",
    "ConsensusGatedCoupledRefiner",
    "adaptive_anisotropic_support_trim",
    "coupled_neural_bilateral_projection",
    "extract_nba_sdf_mesh",
]
