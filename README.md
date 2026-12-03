# SDF-GS Refine: Signed Distance Field for Mesh Extraction from 3D Gaussian Splatting

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DTU Benchmark](https://img.shields.io/badge/Benchmark-DTU%20MVS-blue.svg)](http://roboim.dtu.dk/data/mvs/)

> **Undergraduate Thesis Research Project**  
> *Author:* Silvanus Alvan (01082230030 — Informatics, Faculty of Artificial Intelligence & Data Science, Universitas Pelita Harapan)  
> *Thesis Title:* *Signed Distance Field untuk Mesh Extraction dari 3D Gaussian Splat* (2026)

---

## Overview

**SDF-GS Refine** is a **post-hoc** implicit surface reconstruction framework that anchors a continuous **Hybrid Signed Distance Field (SDF)** onto pretrained 3D Gaussian Splatting (3DGS) primitives (iteration 7,000) to extract clean, single-component, zero-non-manifold (**open-back 2-manifold**) triangle meshes without retraining 3DGS from scratch.

The thesis pipeline combines four tightly coupled stages:

1. **Transmittance-Crossing ($T(t^*) = 0.5$) & Multi-View Consistency (MVC) Filtering ($\tau_{\text{MVC}} = 2.5\text{ mm}$)**: Adapts NeuS's unbiased transmittance crossing to discrete 3DGS kernel sums, extracting **650,000 supervised surface points**, **450,000 near-band IMLS samples**, and **431,200–563,200 free-space samples** per scan (normal consistency 91.3%–98.3%).
2. **Stage 1 — `HybridSDFNetwork` Fitting (3,500 iterations)**: Combines coarse ($64^3$) and fine ($224^3$) trilinear IMLS grids, a 5-level multi-resolution HashGrid (`[128, 256, 384, 512, 768]`, table size $2^{18}$, feature dim 2), 6-frequency positional encoding, and a 5-layer × 160-unit Softplus ($\beta=100$) residual MLP (`0.22 * tanh(...)`) trained under surface, IMLS, normal, Eikonal, free-space, and Laplacian losses.
3. **Stage 2 — Trust-Region Coupled Refinement (1,000 iterations)**: Refines surface-band Gaussians ($|f_\theta(\mu)| < 0.025$) and SDF jointly with photometric + patch-NCC + pulling + normal-alignment + L2 anchor penalties, restricting Gaussian drift to **0.052–0.106 mm** while preserving DC-SH rendering on `scan105` (25.44 dB 4-view mask vs. 23.06 dB pretrained).
4. **High-Resolution Extraction ($480^3$ Marching Cubes + 5-Step Newton-Raphson + Camera Visibility Trimming)**: Snaps vertices to $f_\theta(\mathbf{v}) = 0$, removes unobserved back-face shells and floating fragments to yield a **single connected component with 0 non-manifold edges** (open-back, non-watertight), and transfers vertex RGB colors.

```
+-----------------------+    T(t)=0.5 + MVC    +-----------------------------------------+
| Pretrained 3DGS (7k)  | -------------------> | 650k Surface + 450k IMLS + Free-Space   |
| (COLMAP Cameras)      |   (tau = 2.5 mm)     | (supervision_cache.npz)                 |
+-----------------------+                      +-----------------------------------------+
                                                                   |
                                                                   v
+-----------------------+   Stage 2 (1k it)    +-----------------------------------------+
| 480^3 Marching Cubes  | <------------------- | HybridSDFNetwork (Stage 1, 3.5k it)     |
| + 5x NR + Vis. Trim   |   Trust-Region L2    | IMLS 64^3/224^3 + HashGrid 128..768     |
| (1 Comp, 0 Non-Manif) |   (Drift <= 0.11 mm) | + PE(6) + 5x160 Softplus(100) MLP       |
+-----------------------+                      +-----------------------------------------+
```

---

## Official DTU MVS Benchmark Results (Thesis Chapters 4.2–4.3)

All methods are evaluated under the **identical, leakage-free analytic camera $\text{Sim}(3)$ protocol** (`scale_mat_0` from `cameras.npz`, official DTU `ObsMask` and `Plane`, 0.2 mm thinned GT, no GT-ICP alignment, `seed = 42`).

### 1. Comparison Against Pre-hoc & Post-hoc Baselines (Table 4.6)

| Method (Paradigm) | Scan 24 CD (mm) ↓ | Scan 37 CD (mm) ↓ | Scan 105 CD (mm) ↓ | **Mean CD / Med (mm)** ↓ | **Mean F1@1 / F1@5** ↑ | Raw Unculled (% Near-GT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PGSR** *(Pre-hoc, IEEE TVCG 2025)* | 0.389 | 0.582 | 0.585 | **0.519** / 0.342 | 91% / 99% | 3.6 mm (100.0%) |
| **GOF\*** *(Post-hoc, ACM TOG 2024)* | 0.384 | 0.758 | 0.855 | **0.666** / 0.403 | 83% / 99% | 449.6 mm (86.0%) |
| **2DGS** *(Pre-hoc, SIGGRAPH 2024)* | 0.692 | 1.020 | 0.625 | **0.779** / 0.504 | 80% / 99% | 4.5 mm (100.0%) |
| **SDF-GS Refine (Ours, Post-hoc Thesis)** | **1.524** | **2.774** | **1.636** | **1.978** / **0.934** | **53.3%** / **88.9%** | **5.91 mm (100.0%)** |
| **SuGaR\*** *(Post-hoc, CVPR 2024)* | 3.090 | 2.564 | 1.975 | **2.543** / 0.980 | 58% / 84% | 107.3 mm (84.1%) |

*\*GOF and SuGaR retain 9.2%–23.3% and 12.5%–18.2% background vertices outside the GT object bounding box prior to ObsMask culling, whereas SDF-GS Refine keeps **100.0%** of vertices inside the GT object bounding box (`Near-GT = 100.0%`).*

### 2. Pipeline Stage Progression & Topology (Tables 4.2, 4.4, 4.5)

| Pipeline Stage (Fixed $480^3$ MC for Meshes) | Scan 24 CD | Scan 37 CD | Scan 105 CD | **Mean CD (mm)** | Mean F1@1mm | Final Mesh Topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1. Pretrained 3DGS Centers (Point Cloud) | 1.178 | 1.156 | 1.202 | 1.179 | 64.1% | — |
| 2. MVC $T(t)=0.5$ Surface Cloud (Point Cloud) | 0.789 | 0.919 | 0.835 | **0.848** | **76.5%** | — |
| 3. Mesh Raw Pre-Trim ($480^3$ MC + NR) | 2.312 | 3.618 | 3.062 | 2.997 | 42.9% | 106–267 comps, 17–30 NM edges |
| 4. Mesh SDF Stage 1 (Trimmed) | 1.720 | 2.751 | 1.709 | 2.060 | 48.4% | 1–2 comps, 0 NM edges |
| 5. Mesh SDF Stage 2 (Trimmed) | 1.739 | 2.992 | 1.754 | 2.162 | 46.9% | 1 comp, 0 NM edges |
| 6. **Final SDF-GS Refine Mesh (Viz)** | **1.524** | **2.774** | **1.636** | **1.978** | **53.3%** | **1 comp, 0 NM, open-back (301k–396k V)** |

> **Optional Post-Thesis v2 Module (`src/sdfgs/nba_sdf.py`)**: An experimental post-hoc extraction extension (*Curvature-Debiased Hermite Bisector-Plane Projection + Project-First Adaptive Anisotropic Support Trimming*) is included separately under `src/sdfgs/nba_sdf.py` (`--nba_sdf` flag). Without retraining Stage 1/2 checkpoints, it further reduces mean DTU CD from `1.978 mm` to **`1.138 mm`** (`scan24: 1.012 mm`, `scan37: 1.405 mm`, `scan105: 0.997 mm`; `F1@1mm = 66.6%`). The thesis baseline results above remain untouched and reproducible by default.

*Official benchmark tables and raw training logs are stored in `results/`, and all 18 thesis figures (Figures 3.1–4.16) are included under `outputs/figures/`.*

---

## Visual Results & Thesis Output Figures

### System Architecture (Figure 3.2)
![System Architecture](outputs/figures/fig3_02_system_architecture.png)

### Final Reconstructed Meshes Across DTU Scans 24, 37, and 105 (Figure 4.7)
![Final Meshes](outputs/figures/fig4_07_final_meshes_3scans.png)

### Stage Progression Ablation & Baseline Comparison (Figures 4.9 & 4.10)
| 6-Stage Pipeline Progression (Fixed $480^3$ MC) | Quantitative Comparison vs. 4 Baselines (DTU ObsMask) |
| :---: | :---: |
| ![Stage Progression](outputs/figures/fig4_09_stage_progression_ablation.png) | ![Baseline Comparison](outputs/figures/fig4_10_baseline_chamfer_comparison.png) |

### Multi-View Shaded Mesh Comparisons vs. Baselines (Figures 4.11–4.13)
| DTU Scan 24 (Building) | DTU Scan 37 (Scissors) | DTU Scan 105 (Bear) |
| :---: | :---: | :---: |
| ![Scan 24 Shaded](outputs/figures/fig4_11_scan24_multiview_shaded.png) | ![Scan 37 Shaded](outputs/figures/fig4_12_scan37_multiview_shaded.png) | ![Scan 105 Shaded](outputs/figures/fig4_13_scan105_multiview_shaded.png) |

<details>
<summary><b>Complete Index of All 18 Thesis Figures in <code>outputs/figures/</code></b></summary>

| Thesis Figure | File | Description |
| :--- | :--- | :--- |
| Figure 3.1 | [fig3_01_pipeline_flowchart.png](outputs/figures/fig3_01_pipeline_flowchart.png) | Research pipeline & analytic DTU protocol flowchart |
| Figure 3.2 | [fig3_02_system_architecture.png](outputs/figures/fig3_02_system_architecture.png) | Hybrid SDF + Trust-Region Coupled Refinement architecture |
| Figure 4.1 | [fig4_01_mvc_surface_cloud.png](outputs/figures/fig4_01_mvc_surface_cloud.png) | MVC $T(t)=0.5$ supervised surface point clouds (650k pts/scan) |
| Figure 4.2 | [fig4_02_stage1_convergence.png](outputs/figures/fig4_02_stage1_convergence.png) | Stage 1 Hybrid SDF training loss convergence (3,500 iters) |
| Figure 4.3 | [fig4_03_stage2_trust_region_dynamics.png](outputs/figures/fig4_03_stage2_trust_region_dynamics.png) | Stage 2 Trust-Region normal alignment & drift dynamics |
| Figure 4.4 | [fig4_04_sdf_2d_cross_section.png](outputs/figures/fig4_04_sdf_2d_cross_section.png) | 2D slice of Stage 2 Hybrid SDF & zero-level set contour |
| Figure 4.5 | [fig4_05_topology_visibility_trimming.png](outputs/figures/fig4_05_topology_visibility_trimming.png) | Pre-trim $480^3$ raw mesh vs. single-component open-back final mesh |
| Figure 4.6 | [fig4_06_ewa_rendering_and_drift.png](outputs/figures/fig4_06_ewa_rendering_and_drift.png) | EWA DC-SH rendering verification & sub-mm drift control |
| Figure 4.7 | [fig4_07_final_meshes_3scans.png](outputs/figures/fig4_07_final_meshes_3scans.png) | Final textured, shaded, and $+52^\circ$ orbit mesh renders |
| Figure 4.8 | [fig4_08_sim3_alignment_error_map.png](outputs/figures/fig4_08_sim3_alignment_error_map.png) | Analytic $\text{Sim}(3)$ alignment & mesh-to-GT distance error map |
| Figure 4.9 | [fig4_09_stage_progression_ablation.png](outputs/figures/fig4_09_stage_progression_ablation.png) | 6-stage pipeline progression ablation (seed = 42) |
| Figure 4.10 | [fig4_10_baseline_chamfer_comparison.png](outputs/figures/fig4_10_baseline_chamfer_comparison.png) | Official DTU ObsMask Chamfer Distance vs. 4 baselines |
| Figure 4.11 | [fig4_11_scan24_multiview_shaded.png](outputs/figures/fig4_11_scan24_multiview_shaded.png) | Multi-view shaded comparison on DTU `scan24` |
| Figure 4.12 | [fig4_12_scan37_multiview_shaded.png](outputs/figures/fig4_12_scan37_multiview_shaded.png) | Multi-view shaded comparison on DTU `scan37` |
| Figure 4.13 | [fig4_13_scan105_multiview_shaded.png](outputs/figures/fig4_13_scan105_multiview_shaded.png) | Multi-view shaded comparison on DTU `scan105` |
| Figure 4.14 | [fig4_14_scan24_textured_comparison.png](outputs/figures/fig4_14_scan24_textured_comparison.png) | Textured vertex-color mesh vs. DTU ground-truth photo (`scan24`) |
| Figure 4.15 | [fig4_15_scan37_textured_comparison.png](outputs/figures/fig4_15_scan37_textured_comparison.png) | Textured vertex-color mesh vs. DTU ground-truth photo (`scan37`) |
| Figure 4.16 | [fig4_16_scan105_textured_comparison.png](outputs/figures/fig4_16_scan105_textured_comparison.png) | Textured vertex-color mesh vs. DTU ground-truth photo (`scan105`) |

</details>

---

## Installation & Setup

### Requirements
* Linux or Windows (Python 3.10+ / PyTorch 2.0+)
* NVIDIA GPU with CUDA recommended for Stage 1 & Stage 2 training (CPU supported for inference/evaluation/tests)

```bash
git clone https://github.com/SSSalvan/SDF-GS-Refine.git
cd SDF-GS-Refine
pip install -r requirements.txt
```

---

## Quickstart

### 1. Interactive Notebook Pipeline
```bash
jupyter notebook SDF_GS_Refine_Pipeline.ipynb
```

### 2. Command-Line Execution
Run the thesis 2-stage Hybrid SDF pipeline on a DTU scan (`24`, `37`, or `105`):
```bash
python pipeline.py --scan 24 --stage1_iters 3500 --stage2_iters 1000 --grid_res 480
```

Key CLI arguments:
* `--scan`: DTU Scan ID (`24`, `37`, or `105`).
* `--config`: Custom YAML path (defaults to `configs/scan<ID>.yaml`).
* `--stage1_iters`: Stage 1 `HybridSDFNetwork` iterations (default: `3500`).
* `--stage2_iters`: Stage 2 Trust-Region Coupled Refinement iterations (default: `1000`).
* `--grid_res`: Marching Cubes resolution (default: `480`).
* `--w_normal`: Surface normal loss weight in Stage 1 (default: `2.5`).
* `--mvc_thresh`: Multi-view consistency depth tolerance $\tau_{\text{MVC}}$ in mm (default: `2.5`).
* `--nba_sdf`: Optionally run the v2 post-hoc extractor (`CD-Proj + PF-AAST`).

### 3. Unit & Consistency Tests
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Repository Structure

```text
.
├── SDF_GS_Refine_Pipeline.ipynb  # End-to-end interactive execution notebook
├── pipeline.py                   # Canonical CLI runner (HybridSDF + Stage 2 + 480^3 MC)
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview and verified DTU benchmarks
├── configs/                      # Frozen per-scan YAML configurations (Table 3.3)
│   ├── scan24.yaml
│   ├── scan37.yaml
│   └── scan105.yaml
├── scripts/                      # Modular stage runners imported by notebook & CLI
│   ├── train.py                  # Stage 1: MVC T=0.5 + IMLS + HybridSDFNetwork
│   ├── refine.py                 # Stage 2: Trust-Region Coupled Refinement
│   ├── extract_mesh.py           # 480^3 Marching Cubes + 5x NR + Visibility Trimming
│   └── evaluate.py               # Official camera Sim(3) DTU evaluation
├── src/sdfgs/                    # Core SDF-GS Refine Python package
│   ├── cameras.py                # COLMAP camera parser & analytic Sim(3) scale_mat_0
│   ├── gaussian.py               # 3DGS PLY loader, flatness/opacity filter, normals
│   ├── transmittance.py          # Ray-Gaussian Mahalanobis transmittance T(t)
│   ├── sampling.py               # MVC T=0.5 point cloud & near-band IMLS dataset
│   ├── sdf.py                    # HybridSDFNetwork (IMLS + HashGrid + PE + MLP)
│   ├── losses.py                 # Surface, IMLS, normal, Eikonal, free-space, Laplacian
│   ├── optimize.py               # Stage 1 trainer & checkpoint serialization
│   ├── refinement.py             # Stage 2 Trust-Region anchor-regularized refiner
│   ├── mesh.py                   # Hierarchical Marching Cubes, NR & visibility trim
│   ├── evaluation.py             # Official DTU ObsMask + Plane evaluator
│   └── nba_sdf.py                # Optional post-thesis v2 extractor (CD-Proj + PF-AAST)
├── tests/                        # Unit & integration test suite (11/11 passing)
├── outputs/
│   ├── loss_and_gradient.png     # Combined Stage 1 loss & gradient diagnostic plot
│   └── figures/                  # All 18 verified thesis figures (Figures 3.1–4.16)
└── results/                      # Verified DTU metrics and Stage 1–2 training loss logs
    ├── benchmark_metrics_dtu.csv            # Official DTU ObsMask table (Tables 4.4–4.6)
    ├── official_dtu_benchmark_obsmask.json  # Full structured official DTU ObsMask results
    ├── dtu_evaluation_scan{24,37,105}.json  # Per-scan synced ObsMask evaluation JSONs
    ├── summary_all_scans.json               # Unified 3-scan synced ObsMask summary
    └── training_loss_logs/                  # Stage 1 & Stage 2 loss histories
```

---

## Citation

If you use this codebase or thesis findings, please cite:
```bibtex
@thesis{alvan2026sdfgs,
  title={Signed Distance Field untuk Mesh Extraction dari 3D Gaussian Splat},
  author={Alvan, Silvanus},
  school={Universitas Pelita Harapan},
  year={2026}
}
```
