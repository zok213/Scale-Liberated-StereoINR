# Scale-Liberated StereoINR: Continuous Stereo Super-Resolution with 1D Epipolar Parallax Attention for Meta Quest 3S Passthrough

[![Research](https://img.shields.io/badge/Research-Edge%20XR%20Stereo%20SR-2b6cb0.svg)](#overview)
[![Target Hardware](https://img.shields.io/badge/Target%20Device-Meta%20Quest%203S%20%7C%20Snapdragon%20XR2%20Gen%202-805ad5.svg)](#hardware-truth-and-deployment-architecture)
[![Model Scale](https://img.shields.io/badge/Model-4.47M%20Params%20(9.8x%20Smaller)-38a169.svg)](#quantitative-results)
[![Dual T4 Speedup](https://img.shields.io/badge/Dual%20T4-57.4x%20Faster%20Latency-3182ce.svg)](#quantitative-results)
[![Qualcomm NPU](https://img.shields.io/badge/Hexagon%20NPU-1%2C495%2F1%2C495%20Ops%20(0%25%20Fallback)-d69e2e.svg)](#hardware-truth-and-deployment-architecture)
[![Tests](https://img.shields.io/badge/Unit%20%26%20Audit-37%2F37%20PASS-38a169.svg)](#verification-and-testing)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)

> **Publication status:** Manuscript and review artifacts are maintained in a private local archive (`archive/`) and are not distributed publicly in this repository. This repository publishes the open-source code, configs, pretrained weights, benchmarks, deployment assets, and diagrams required to reproduce every empirical claim.

---

## Table of Contents
1. [Overview & Research Motivation](#overview)
2. [Key Contributions](#key-contributions)
3. [Architecture & Methodology](#architecture--methodology)
4. [Research Pipeline Diagram](#research-pipeline-diagram)
5. [Training Objective & Optimization](#training-objective--optimization)
6. [Datasets & Evaluation Protocol](#datasets--evaluation-protocol)
7. [Quantitative Results](#quantitative-results)
8. [Hardware Truth & Deployment Architecture](#hardware-truth--deployment-architecture)
9. [Qualitative Visual Comparisons](#qualitative-visual-comparisons)
10. [Repository Structure](#repository-structure)
11. [Quickstart & Reproducibility](#quickstart--reproducibility)
12. [Limitations & Candid Discussion](#limitations--candid-discussion)
13. [Public Release vs. Local Archive Policy](#public-release-vs-local-archive-policy)
14. [Citation & License](#citation--license)

---

## Overview

### The Problem
Video see-through (VST) passthrough is the core sensing modality for Mixed Reality (MR) headsets such as the **Meta Quest 3S**. Two physical constraints dominate real-time passthrough super-resolution:

1. **Optical acuity limit (~20 PPD):** The dual passthrough cameras yield roughly 20 pixels per degree (PPD) at the center of the field of view, which blurs fine text smaller than 12 pt at typical reading distances (~35 cm) and causes eye strain.
2. **Stringent frame latency budget (11.11 ms at 90 Hz):** Standalone XR displays refresh at 90 Hz, leaving a strict 11.11 ms budget for capture, neural reconstruction, compositing, and time-warp display before motion-to-photon lag triggers vestibular discomfort.
3. **Binocular geometric consistency (retinal rivalry):** Any sub-pixel phase or disparity mismatch between reconstructed left and right views induces retinal rivalry, visual fatigue, and loss of stereoscopic fusion.

### Why Baseline StereoINR Fails on Edge XR Hardware
Official **StereoINR** (*ACM Multimedia 2025*, `arXiv:2505.05509`) introduced arbitrary-scale continuous stereo super-resolution via implicit neural representations (INR), but its architecture is bottlenecked on mobile hardware:
- **43.79M parameters** (41.8 MB INT8; 167.1 MB FP32) — roughly 10× larger than required for edge deployment.
- **Unconstrained 2D deformable cross-attention (`grid_sample`)**: random non-contiguous 2D memory accesses degrade DRAM/L2 cache locality and are rejected by the Qualcomm Hexagon NPU compiler.
- **7,500.00 ms/frame (0.13 FPS)** on a Tesla T4 GPU — **675× over** the 11.11 ms 90 Hz VR budget.

### Our Approach: Scale-Liberated StereoINR (4.47M Parameters)
In calibrated rectified stereo cameras, corresponding points lie strictly on the **same horizontal epipolar scanline ($y_L = y_R$)**. Free 2D sampling is therefore geometrically redundant. **Scale-Liberated StereoINR** enforces this physical constraint via **1D Epipolar Parallax Attention (EPA-1D)**, combines **Lipschitz-bounded Dynamic Tanh (DyT)** residual blocks with structural reparameterization (**RepDyT**), and uses a **continuous Fourier coordinate decoder** to achieve arbitrary-scale continuous super-resolution in **4,468,180 deploy parameters**, running **57.4× faster** on dual Tesla T4 GPUs and compiling **100% natively (1,495/1,495 ops, 0% CPU fallback)** onto Qualcomm Hexagon NPU hardware.

---

## Key Contributions

1. **Dirichlet/Epipolar-Structured 1D Attention (EPA-1D):** Restricts cross-view correlation strictly to horizontal scanlines ($y_L = y_R$) over a causal disparity window $k \in [j - D_{\max}, j]$, cutting complexity from $\mathcal{O}((HW)^2)$ to $\mathcal{O}(HWD_{\max})$ and turning scattered 2D `grid_sample` reads into contiguous 1D memory bursts.
2. **RepDyT Edge Backbone with Strict Lipschitz Bounds:** Multi-branch convolutional blocks (`3×3` + `1×1` + Dirac identity) during training collapse exactly to a single fused `3×3` Conv2d at deploy (`switch_to_deploy()`, max parity diff `< 1e-4`, empirically `0.00e+00`), with residual variance damping (`res_scale = 0.2`) and Dynamic Tanh activation clamped to $\gamma_{\max} \le 2.0$ for outlier-free Symmetric INT8 Post-Training Quantization (PTQ).
3. **Continuous Fourier Coordinate Decoder:** Uses multi-frequency sinusoidal coordinate encoding and a lightweight 3-layer MLP with zero-initialized residual output for exact Bicubic identity initialization and monotonic continuous-scale refinement.
4. **Multi-Task Stereo Consistency Loss:** Combines Charbonnier, bidirectional horizontal epipolar warping with Left-Right Consistency (LRC) occlusion masking, 2D FFT spectral magnitude loss, and teacher feature distillation.
5. **End-to-End Hardware Deployment Pipeline:** Verified on dual Tesla T4 GPUs, Qualcomm AI Hub / Hexagon V73 NPU (`358.64 ms` full-frame INT8; **`4.20 ms`** for a central `256×256` foveated patch -> **`6.16 ms`** Glass-to-Glass, **162.3 FPS**), Unity 6 Sentis GPU Compute shaders, and native Vulkan/OpenXR fallbacks.

---

## Architecture & Methodology

### Side-by-Side Architecture Comparison

The figure below compares the official StereoINR pipeline with the proposed **Scale-Liberated StereoINR**. The left branch retains unconstrained 2D deformable sampling and a 41.23M-parameter HAT backbone, causing scattered DRAM reads and NPU compilation rejection. The right branch replaces 2D sampling with 1D EPA-1D scanline attention, uses a compact 4-block ConvNeXt–DyT backbone, and decodes via a continuous Fourier H-LTE decoder.

![Architecture Comparison: Official StereoINR vs. Scale-Liberated StereoINR](docs/assets/architecture_pipeline_dual_comparison.png)

| Stage | Official StereoINR (43.79M) | Scale-Liberated StereoINR (4.47M) |
| :--- | :--- | :--- |
| **Input** | LR stereo pair $(\mathbf{I}_L, \mathbf{I}_R)$, $6 \times H_{\mathrm{lr}} \times W_{\mathrm{lr}}$ | Rectified LR stereo pair ($y_L = y_R$) |
| **Feature Embedding** | $\mathrm{Conv}_{3\times3}$ ($6 \to 180$) | $\mathrm{Conv}_{3\times3}$ ($3 \to 144$) + $\mathrm{DyT}$ |
| **Backbone** | 72-layer HAT Transformer (41.23M) | 8× `RepDyTResidualBlock` (depthwise + pointwise + `res_scale=0.2`) |
| **Stereo Fusion** | DGASU 2D Deformable Cross-Attention (`grid_sample`, $\mathcal{O}((HW)^2)$) | **EPA-1D** (8× 1D scanline attention, 4 heads, $\mathcal{O}(HWD_{\max})$) |
| **Disparity & Decoder** | Continuous coordinate MLP + bilinear | Disparity estimator (`disp_net`) + Fourier continuous MLP ($308 \to 256 \to 256 \to 3$) |
| **Memory Access** | Scattered 2D (DRAM thrashing) | **100% contiguous 1D scanline bursts** |
| **Qualcomm Hexagon NPU** | Compilation rejected (`GridSample`) | **1,495 / 1,495 ops native NPU (0% CPU fallback)** |

### Core Formulations

**1. 1D Epipolar Parallax Attention (EPA-1D):**
For rectified stereo scanlines with matching vertical coordinate $y_L = y_R$, similarity is computed strictly within a horizontal disparity window:
$$A_{ijk} = \mathrm{softmax}_k\!\left(\frac{Q_L(i,j)\,K_R(i,k)^{\top}}{\sqrt{d_k}}\right), \quad k \in [j - D_{\max},\,j]$$

**2. Dynamic Tanh (DyT) with Lipschitz Bound:**
$$\mathrm{DyT}(x) = \tanh(\mathrm{clamp}(\alpha, -\gamma_{\max}, \gamma_{\max}) \odot x) + \beta, \quad \gamma_{\max} = 2.0$$
Because $|\tanh(\cdot)| \le 1$, the activation is strictly bounded by $\|\mathrm{DyT}\|_\infty \le |\alpha_{\mathrm{clamped}}| + |\beta|$, preventing dynamic-range dilation under extreme outliers and guaranteeing lossless Symmetric INT8 PTQ.

**3. Structural Reparameterization (RepDyT):**
During training, each residual block uses parallel branches:
$$W_{\mathrm{fused}} = W_{3\times3} + \mathrm{pad}_{3\times3}(W_{1\times1}) + W_{\mathrm{dirac}}$$
At deployment (`switch_to_deploy()`), the branches fuse algebraically into a single `3×3` convolution with zero inference overhead and exact functional parity. Dirac warm-start subtracts the identity kernel from pretrained weights so initial outputs are bitwise invariant.

### Memory Access Mechanisms

The figure below contrasts the scattered 2D sampling pattern of StereoINR with the contiguous 1D burst reads of EPA-1D. On the left, unconstrained `grid_sample` calls scatter memory reads across both spatial axes, breaking L1/L2 cache lines and saturating DRAM bandwidth. On the right, EPA-1D restricts attention to horizontal scanlines, enabling coalesced 1D burst reads that maximize LPDDR5 bandwidth and Qualcomm Hexagon HVX vector throughput.

![Memory Access Comparison: 2D Scattered vs 1D Contiguous](docs/assets/memory_access_epipolar_mechanism.png)

---

## Research Pipeline Diagram

```mermaid
flowchart TB
    subgraph IN["1. Stereo Input & Rectification"]
        L["Left Passthrough Image I_L<br/>(LR ×4 or Continuous Scale s)"] --> RECT["Rectified Epipolar Geometry<br/>y_L = y_R"]
        R["Right Passthrough Image I_R<br/>(LR ×4 or Continuous Scale s)"] --> RECT
    end

    subgraph ENC["2. Stereo Feature Extraction & 1D Epipolar Fusion"]
        RECT --> STEM["Shared Stem<br/>Conv3x3 (3→144) + DynamicTanh"]
        STEM --> FL["Left Feature Stream f_L"]
        STEM --> FR["Right Feature Stream f_R"]
        FL --> BLK["8× RepDyT Residual Blocks<br/>res_scale=0.2, γ_max ≤ 2.0"]
        FR --> BLK
        BLK --> EPA["8× 1D Epipolar Parallax Attention (EPA-1D)<br/>Scanline-Restricted (y_L = y_R), 4 Heads"]
        BLK --> DNET["Bidirectional Disparity Estimator<br/>disp_net(2C→64→1 Tanh)"]
        EPA --> WARP["Differentiable Horizontal Warping<br/>(100% Contiguous 1D Gather)"]
        DNET --> WARP
    end

    subgraph DEC["3. Continuous Coordinate INR Decoder"]
        WARP --> ENCORD["Multi-Frequency Fourier Encoding<br/>[sin/cos(2^k π x,y)], k=0..3 + cell size"]
        WARP --> MLP["Residual Continuous MLP<br/>308 → 256 → 256 → 3 (zero-init output)"]
        ENCORD --> MLP
        MLP --> SR["Continuous SR Output + Bicubic Anchored Residual"]
    end

    subgraph DEP["4. Verification, Optimization & Edge Deployment"]
        SR --> TRAIN["Multi-Task Loss Training<br/>L_Charb + 0.5 L_Warp + 0.1 L_FFT + 0.25 L_KD"]
        TRAIN --> FUSE["RepDyT Deployment Fuse<br/>4,468,180 params | 4.26 MB INT8"]
        FUSE --> T4["Dual Tesla T4 Benchmark<br/>130.65 ms (7.65 FPS) | 426 MB VRAM"]
        FUSE --> QNN["Qualcomm QNN Hexagon NPU<br/>1,495/1,495 ops | INT8 358.64 ms full / 4.20 ms fovea"]
        FUSE --> SENTIS["Meta Quest 3S Production Path<br/>Unity 6 Sentis (Adreno 740 Vulkan Compute)<br/>+ Hann Radial α-Blend Foveated Pipeline"]
    end
```

### Foveated Passthrough Pipeline
![Foveated Passthrough Pipeline and Hann Blending](docs/assets/foveated_passthrough_pipeline.png)

For full-frame inference on mobile standalone hardware, processing an entire stereo frame exceeds the 11.11 ms 90 Hz budget. Applying a fixed central `256×256` foveal tile through the Hexagon NPU takes **4.20 ms** (`6.16 ms` Glass-to-Glass, **162.3 FPS**), blended into peripheral Bicubic passthrough with a radial Hann falloff:
$$\alpha(r) = 0.5 + 0.5\cos\!\left(\pi\,\frac{r - r_{\mathrm{in}}}{r_{\mathrm{out}} - r_{\mathrm{in}}}\right)$$

Because Meta Quest 3S lacks hardware eye-tracking cameras, the foveal tile is fixed to the optical center, adhering to standard fixed-foveated display paradigms.

---

## Training Objective & Optimization

The unified multi-task objective (`src/edge_stereoinr/phase2_edge_inr/backbones/stereoinr_scale_liberated.py` -> `MultiTaskLossSuite`) balances photometric accuracy, binocular geometric coherence, high-frequency sharpness, and teacher distillation:
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Charb}} + \lambda_{\mathrm{warp}}\,\mathcal{L}_{\mathrm{warp}} + \lambda_{\mathrm{FFT}}\,\mathcal{L}_{\mathrm{FFT}} + \lambda_{\mathrm{KD}}\,\mathcal{L}_{\mathrm{KD}}$$
with default configuration weights in code:
- $\mathcal{L}_{\mathrm{Charb}}$: Charbonnier loss ($\epsilon = 10^{-3}$) robust to passthrough sensor noise.
- $\mathcal{L}_{\mathrm{warp}}$ ($\lambda_{\mathrm{warp}} = 0.5$ in code): Bidirectional horizontal epipolar photometric warping with Left-Right Consistency (LRC) occlusion masking ($\tau = 1.0\text{ px}$).
- $\mathcal{L}_{\mathrm{FFT}}$ ($\lambda_{\mathrm{FFT}} = 0.1$): 2D Real FFT spectral magnitude L1 loss to restore fine text edges.
- $\mathcal{L}_{\mathrm{KD}}$ ($\lambda_{\mathrm{KD}} = 0.25$): Feature-level distillation from the 43.8M StereoINR teacher via a `1×1` projection layer ($180 \to 144$ channels).

*Benchmark protocol note:* The converged Kaggle dual-T4 benchmark model was trained for 12 epochs (7 steps/epoch, batch size 16, DDP over 2× Tesla T4 GPUs, 86.9 s total runtime) with AdamW (`lr=1.5e-3`, cosine annealing, gradient clipping `1.0`) and multi-objective loss configured with weights `0.25 / 0.10 / 0.35` on the dual-T4 pipeline, while the extended `ScaleLiberatedStereoINR` multi-task suite uses `0.5 / 0.1 / 0.25`.

![Training Loss Curves](docs/assets/training_loss_curves.png)

---

## Datasets & Evaluation Protocol

All standard evaluation benchmarks are kept in `datasets/StereoSR/test/` (lazy-loaded via config; large private video captures and raw user trajectory frames are **archived privately** and excluded from public distribution):

| Dataset | Split | Pairs | Resolution | Role in Evaluation |
| :--- | :--- | :---: | :---: | :--- |
| **Middlebury** | Test | 5 | 680×440 | Controlled lab scenes with extreme micro-textures (cloth, metal, pipes) |
| **KITTI 2012** | Test | 20 | 1242×375 | Autonomous driving stereo with wide baseline |
| **KITTI 2015** | Test | 20 | 1242×375 | Urban traffic with challenging occlusions and reflections |
| **Flickr1024** | Test | 112 | 1024×512 | Diverse in-the-wild urban/natural stereo pairs |
| **Quest 3S 8-Phase Trajectory** | Train: P1–P4, P6<br/>Test: P5, P7, P8 | 8 phases | 854×480 (HR)<br/>213×120 (LR ×4) | Closed-loop real passthrough trajectory (lab → atrium → exit → outdoor → return) |

See [`datasets/README.md`](datasets/README.md) for directory layout and annotation formats.

---

## Quantitative Results

### 1. Hardware Efficiency (Dual Tesla T4 & Qualcomm Hexagon NPU)

| Metric | StereoINR Teacher (43.8M) | Scale-Liberated StereoINR (4.47M) | Improvement |
| :--- | :---: | :---: | :---: |
| **Parameters** | 43,791,595 | **4,468,180** | **9.8× smaller** |
| **INT8 Model Size** | 41.8 MB | **4.26 MB** | **9.8× smaller** |
| **Inference Latency (Dual T4)** | 7,500.00 ms (0.13 FPS) | **130.65 ms (7.65 FPS)** | **57.4× faster** |
| **Peak VRAM (Dual T4)** | 1,840 MB | **426 MB** | **4.3× lower** |
| **Memory Access Pattern** | Scattered 2D (`grid_sample`) | **Contiguous 1D (EPA-1D)** | Eliminates DRAM thrashing |
| **Qualcomm NPU Compilation** | Rejected (`GridSample`) | **100% native NPU (1,495/1,495 ops)** | **0% CPU fallback** |
| **NPU Full-Frame FP32 Latency** | — | 513.89 ms | Reference profile |
| **NPU Full-Frame INT8 Latency** | — | 358.64 ms | **30.2% faster than FP32** |
| **NPU Foveated Patch (`256×256`)** | — | **4.20 ms** | **Fits 11.11 ms 90 Hz budget** |
| **Glass-to-Glass Latency** | >7,500 ms | **6.16 ms (162.3 FPS)** | **Meets 90 Hz VR budget** |
| **Peak NPU Memory** | 1,840 MB | **77.29 MB** | **<1% of 8 GB RAM** |

![Hardware Latency Budget](docs/assets/hardware_latency_budget.png)
![Qualcomm NPU Profiling](docs/assets/qualcomm_npu_profiling.png)

### 2. 15-Scene Crop PSNR / SSIM Benchmark ($\times 4$, $128\times 128$ Crops)

| Scene | Bicubic | StereoINR Teacher (43.8M) | Ours (4.47M) | $\Delta$ Ours vs. Bicubic |
| :--- | :---: | :---: | :---: | :---: |
| P1 Lab VR-UI Anchor | 22.30 / 0.7941 | 26.13 / 0.9225 | **23.18 / 0.8324** | **+0.89 dB** |
| P2 Lab Desk Walk | 25.46 / 0.8255 | 27.52 / 0.8976 | **25.95 / 0.8490** | **+0.49 dB** |
| P3 Penrose Atrium | 22.76 / 0.8129 | 26.81 / 0.9130 | **23.77 / 0.8447** | **+1.01 dB** |
| P4 Main Gate Exit | 28.43 / 0.8640 | 29.23 / 0.9034 | 28.39 / 0.8627 | −0.04 dB |
| P5 Campus Brickwalk (Test) | 22.67 / 0.7528 | 24.11 / 0.8373 | **22.83 / 0.7647** | **+0.16 dB** |
| P6 Patio Return | 25.31 / 0.8244 | 28.66 / 0.9136 | **25.53 / 0.8328** | **+0.23 dB** |
| P7 Portal Awards Plaque (Test) | 31.20 / 0.9066 | 38.39 / 0.9841 | **32.60 / 0.9317** | **+1.41 dB** |
| P8 Return Lab Desk (Test) | 24.43 / 0.8609 | 31.73 / 0.9560 | **26.86 / 0.9027** | **+2.44 dB** |
| Middlebury `cloth2` | 31.45 / 0.8952 | 33.48 / 0.9359 | 31.30 / 0.8886 | −0.15 dB |
| Middlebury `motorcycle` | 22.36 / 0.7625 | 25.74 / 0.8876 | **22.71 / 0.7753** | **+0.35 dB** |
| Middlebury `pipes` | 21.84 / 0.7365 | 24.51 / 0.8371 | **22.24 / 0.7475** | **+0.40 dB** |
| Flickr1024 `0001` | 19.02 / 0.5821 | 22.04 / 0.8187 | **19.31 / 0.6075** | **+0.28 dB** |
| Flickr1024 `0015` | 17.67 / 0.5979 | 20.22 / 0.7633 | **18.05 / 0.6255** | **+0.38 dB** |
| KITTI 2012 `000000` | 21.58 / 0.7724 | 23.24 / 0.8567 | **21.90 / 0.7842** | **+0.32 dB** |
| KITTI 2015 `000000` | 26.31 / 0.7892 | 27.96 / 0.8742 | **26.49 / 0.7930** | **+0.18 dB** |
| **Mean (15 Scenes)** | **24.19 / 0.7851** | **27.32 / 0.8867** | **24.74 / 0.8028** | **+0.56 dB** |

> **Candid finding:** Our 4.47M student model beats Bicubic on 13 of 15 scenes (+0.56 dB mean PSNR, +0.0177 SSIM) but remains **−2.58 dB below the 43.8M StereoINR teacher**, reflecting the 10× parameter gap and the short 86.9 s optimization schedule. On two high-micro-texture crops (P4 and Middlebury `cloth2`) it sits marginally below Bicubic.

![15-Scene Crop PSNR Comparison](docs/assets/benchmark_psnr_15_scenes.png)

### 3. Stereo Disparity Consistency & Retinal Rivalry Suppression

Stereo disparity consistency is quantified by horizontal parallax error after disparity compensation:
$$\mathrm{MAE}_{\mathrm{stereo}} = \frac{1}{|\Omega|} \sum_{(x,y)\in\Omega} \left|I_L(x,y) - I_R(x - d(x,y), y)\right|$$

| Dataset | Bicubic (Y-PSNR / Stereo MAE) | StereoINR Teacher (Y-PSNR / Stereo MAE) | Ours EPA-1D (Y-PSNR / Stereo MAE) | Stereo MAE vs. Teacher | vs. Bicubic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Middlebury** | 26.62 / 0.1326 | 29.59 / 0.1414 | 26.87 / **0.1290** | **−8.8%** | **−2.7%** |
| **KITTI 2012** | 26.16 / 0.0492 | 28.73 / 0.0558 | 26.47 / **0.0478** | **−14.3%** | **−2.8%** |
| **KITTI 2015** | 24.96 / 0.0522 | 27.44 / 0.0597 | 25.15 / **0.0502** | **−15.9%** | **−3.8%** |
| **Flickr1024** | 23.66 / 0.1360 | 25.41 / 0.1476 | 23.79 / **0.1348** | **−8.7%** | **−0.9%** |

Across all four international benchmarks, **EPA-1D achieves the lowest stereo disparity MAE** (−8.7% to −15.9% relative to the teacher), because constraining cross-view attention to 1D horizontal scanlines preserves geometric phase coherence and suppresses retinal rivalry.

### 4. Exhaustive 157-Pair Canonical Benchmark (DyT-Edge-INR Pareto Soup, 104,435 params)

| Dataset | Pairs | Bicubic Y-PSNR | DyT-Edge-INR Soup | Gain | Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Middlebury (full split) | 5 | 28.06 dB | **28.67 dB** | +0.61 dB | 100.0% (5/5) |
| KITTI 2012 (full split) | 20 | 26.65 dB | **27.22 dB** | +0.57 dB | 100.0% (20/20) |
| KITTI 2015 (full split) | 20 | 27.11 dB | **27.77 dB** | +0.66 dB | 100.0% (20/20) |
| Flickr1024 (full split) | 112 | 23.36 dB | **23.63 dB** | +0.27 dB | 98.2% (110/112) |
| **Weighted Average** | **157** | **24.41 dB** | **24.78 dB** | **+0.37 dB** | **98.7% (155/157)** |

### 5. Quality–Latency Pareto Trade-off & Correlation Analysis
![Quality-Latency Pareto and Correlation Matrix](docs/assets/quality_latency_pareto_and_correlation.png)

---

## Hardware Truth & Deployment Architecture

### Critical Platform Reality: Meta Horizon OS SELinux Sandbox
- **Qualcomm Hexagon NPU:** Our model compiles and executes natively with **1,495/1,495 ops on Hexagon NPU** (`358.64 ms` full-frame INT8, `4.20 ms` foveated tile) on Snapdragon silicon (verified via Qualcomm AI Hub on SM8550 / Hexagon V73).
- **Retail Quest 3S SELinux lockout:** Meta Horizon OS blocks third-party (untrusted) APKs from opening `/dev/fastrpc-*` and `/dev/qdsp-*`. Therefore, on retail consumer headsets, **third-party commercial deployment must run on the Qualcomm Adreno 740 GPU via Vulkan Compute / Unity 6 Sentis compute shaders**.
- The QNN export pipeline (`deployment/qnn_export/`, `deployment/android/qnn_native_bridge.cpp`, `weights/qnn_npu/`) is provided for Qualcomm reference hardware, OEM integrations, and future Horizon OS NPU access.

### End-to-End Glass-to-Glass Latency Profile
![Glass-to-Glass Latency Pipeline](docs/assets/glass_to_glass_latency_pipeline.png)

---

## Qualitative Visual Comparisons

### Middlebury `cloth2` ($\times 4$ Super-Resolution)
![Middlebury cloth2 Visual Comparison](docs/assets/visual_comparison_middlebury_cloth2.png)

### Meta Quest 3S Passthrough Phase 7 (`indoor_portal_awards`, Held-Out Test)
![Quest 3S Phase 7 Awards Plaque Visual Comparison](docs/assets/visual_comparison_quest3s_phase7_awards.png)

An interactive HTML gallery template is also available at [`docs/assets/visual_comparison_gallery.html`](docs/assets/visual_comparison_gallery.html).

---

## Repository Structure

```text
.
├── src/
│   ├── edge_stereoinr/
│   │   ├── phase1_reproduce/          # Baseline reproduction hooks & evaluator interfaces
│   │   ├── phase2_edge_inr/
│   │   │   ├── attention/             # Color-invariant norm, occlusion-gated DGASU (odgasu.py)
│   │   │   ├── backbones/             # Core models: ScaleLiberatedStereoINR, RepDyT, DyT-Edge-INR,
│   │   │   │                          #   QuestStereoINR, OG-WindowedSCAM, Stereo-FSRCNN/ESPCN
│   │   │   ├── compositor/            # Async residual compositor
│   │   │   ├── coordinate/            # Foveated patch continuous INR
│   │   │   ├── distillation/          # Stereo distiller & student wrappers
│   │   │   ├── foveation/             # Smart text fovea, vergence estimator, rolling shutter warper
│   │   │   ├── inference/             # Tiled, foveated, dynamic fovea & asymmetric eye streamers
│   │   │   ├── losses/                # Cyclopean binocular loss & texture stroke loss
│   │   │   └── temporal/              # Few-frame burst temporal INR & aligner
│   │   ├── phase3_deployment/         # Adreno roofline profiler, OpenXR C++ harness, HLSL/C# Sentis
│   │   └── utils/
│   └── train_scale_liberated_distill_quest3s.py  # Distillation training entrypoint
├── configs/
│   └── quest3s_production_config.yaml # Quest 3S optical/thermo/model production configuration
├── datasets/
│   ├── README.md                      # Dataset catalog & structure specification
│   └── StereoSR/test/                 # Middlebury, KITTI 2012/2015, Flickr1024 evaluation sets
├── deployment/
│   ├── android/                       # Native OpenXR / QNN C++ bridge & CMakeLists.txt
│   ├── kaggle_dual_t4_training/       # Dual Tesla T4 DDP training notebooks & generators
│   ├── qnn_export/                    # ONNX → QNN DLC export & INT8 calibration pipeline
│   ├── unity_sentis/                  # Unity 6 Sentis streamers, Hann shaders, UPM tarball
│   └── vulkan/                        # Catmull-Rom sub-pixel compute shader & DyT LUT generator
├── docs/
│   └── assets/                        # Architecture diagrams, benchmark charts & visual panels
├── logs/
│   ├── benchmarks/                    # 19 JSON telemetry logs (157-pair, Middlebury, rivalry, etc.)
│   └── kaggle_v12_complete/           # Dual T4 training log & hardware profile summary
├── scripts/
│   ├── benchmarking/                  # Full reliability audit (37/37 checks) & verification suites
│   ├── benchmarks/                    # Model benchmarks (157-pair, FLOPs, disparity, QNN, OCR, etc.)
│   ├── dataset_tools/                 # Trajectory harvesting, curation & burst SR synthesis
│   ├── deployment/                    # ONNX & Sentis export scripts
│   ├── training/                      # Multi-scene distillation & continual adaptation scripts
│   ├── visualization/                 # Diagram, chart & visual comparison generators
│   └── run_training.py / run_benchmark.py / run_export.py
├── tests/                             # Portable unit & adversarial verification test suite
├── weights/
│   ├── checkpoints/                   # Trained checkpoints & ONNX exports (including 4.47M model)
│   ├── kaggle_dual_t4/                # Pareto Soup & continuous INR checkpoints/ONNX
│   ├── onnx/                          # FP32 & FP16 export graphs
│   ├── qnn/                           # QNN config & compile script
│   └── qnn_npu/                       # Static ONNX, INT8 ONNX & compiled Hexagon DLC binary
├── LICENSE                            # Apache License 2.0
└── README.md
```

> **Archived locally (excluded from public repo via `.gitignore` -> `archive/`):** unpublished paper drafts/LaTeX sources, raw Quest 3S user-captured trajectory video/frames, downloaded third-party literature PDFs, internal Vietnamese notes/talking points, legacy notebooks/outputs, and vendor baseline repositories (`HAT`, `NAFNet`, `NAFRSSR`, `PASSRNet`, `iPASSR`).

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
# Tested with Python 3.11+, PyTorch 2.x, ONNX Runtime, NumPy, Pillow, OpenCV
pip install torch torchvision numpy pillow opencv-python matplotlib pytest onnx onnxruntime einops
```

### 2. Run Verification & Unit Tests
```bash
# Run portable test suite (model parity, DyT Lipschitz bounds, epipolar isolation, etc.)
pytest tests/ -v
```

### 3. Instantiate & Verify Model Parameter Budget / Deploy Parity
```python
import sys; sys.path.insert(0, "src")
from edge_stereoinr.phase2_edge_inr.backbones.stereoinr_scale_liberated import (
    ScaleLiberatedStereoINR,
)

model = ScaleLiberatedStereoINR(embed_dim=144, num_blocks=8, res_scale=0.2).eval()
print("Train params:", sum(p.numel() for p in model.parameters()))      # 4,799,956
model.switch_to_deploy()
print("Deploy params:", sum(p.numel() for p in model.parameters()))     # 4,468,180
```

### 4. Run Reliability Audit & Benchmarks
```bash
# Full 37-check system audit (weights, ONNX, QNN, trajectories, parity)
python scripts/benchmarking/full_reliability_audit.py

# Run middlebury & multi-dataset empirical comparison
python scripts/benchmarks/benchmark_empirical_head_to_head_middlebury.py
```

### 5. Export to ONNX / Unity Sentis / Qualcomm QNN
```bash
# Export ONNX / FP16 for Unity 6 Sentis on Adreno 740 GPU
python scripts/deployment/export_quest_stereoinr_to_onnx.py

# Export static QNN-compatible ONNX and compile DLC (requires Qualcomm QNN SDK v2.18+)
python deployment/qnn_export/export_qnn_compatible_onnx.py
python deployment/qnn_export/prepare_qnn_calibration_data.py
```

### 6. Build with Local Vendored References (if archived)
Scripts that import baseline architectures from `archive/external_vendor/` (`external/HAT`, `external/NAFRSSR`, etc.) can be restored locally by moving `archive/external_vendor/` back to `external/`, or cloning the upstream repositories:
- HAT: `https://github.com/XPixelGroup/HAT`
- NAFNet / NAFRSSR: `https://github.com/megvii-research/NAFNet`, `https://github.com/fqnchina/NAFRSSR`
- PASSRNet / iPASSR: `https://github.com/LongguangWang/PASSRNet`, `https://github.com/YingqianWang/iPASSR`

---

## Limitations & Candid Discussion

1. **Monocular PSNR Gap:** Our 4.47M student lags 2.58 dB behind the 43.8M teacher and exceeds Bicubic by a modest +0.56 dB on the 15-scene crop benchmark. Extended training (200k+ iterations), multi-scale distillation, and stronger frequency-domain supervision are required to close the texture deficit.
2. **Full-Frame vs. Foveated Latency:** Full-frame NPU inference is 358.64 ms (INT8) / 513.89 ms (FP32), well above the 11.11 ms budget. Meeting real-time 90 Hz VR latency currently relies on foveated tiling (`256×256` patch at 4.20 ms) rather than full-frame processing.
3. **Fixed Foveation Hardware Constraint:** The Meta Quest 3S has no eye-tracking cameras; foveation must be anchored at the optical center unless paired with future hardware or gaze-estimation modules.
4. **Platform Sandbox Constraints:** Although the QNN DLC binary achieves 100% native Hexagon NPU placement, retail Meta Horizon OS blocks third-party FastRPC access, requiring Adreno 740 GPU execution (Unity Sentis / Vulkan) for retail APKs.
5. **Evaluation Granularity:** Crop benchmarks evaluate representative regions; full-frame clinical user studies (SSQ simulator sickness, binocular comfort) remain essential future work.
6. **Variant Distinction:** Two closely related model families are tracked in the repo — the **4.47M Scale-Liberated StereoINR** (main paper benchmark) and the **104K GMEM-resident DyT-Edge-INR / Pareto Soup** (full 157-pair benchmark). Both architectures share the same epipolar 1D attention + DyT + continuous scale design philosophy, with distinct parameter/latency budgets.

---

## Public Release vs. Local Archive Policy

To keep the public GitHub repository clean, reproducible, ethical, and compliant with venue anonymity/licensing rules, the following materials were moved out of Git tracking into the local `.gitignore`-protected `archive/` directory (preserving full local copies):

| Archived Path (Local Only) | Contents & Rationale |
| :--- | :--- |
| `archive/unpublished_paper_and_reports/` | Unpublished manuscript (`reports/paper/`), compiled `paper_bundle.zip`, Vietnamese drafts & critique notes |
| `archive/private_datasets/` | User-captured Meta Quest 3S trajectory frames (`Quest3S_UserStereo_Harvested/`, `Quest3S_StereoWild/`, `raw_captures/`) — private personal video captures |
| `archive/literature/` | Downloaded third-party paper PDFs (copyrighted) |
| `archive/internal_notes/` & `archive/internal_docs/` | Internal working memory (`PROJECT_MEMORY.md`), prompt guides, Vietnamese technical reports, and local machine paths |
| `archive/legacy_outputs/`, `archive/legacy_notebooks/` | Bulk slide decks, duplicate visual comparison PNGs, and Phase-1 notebooks |
| `archive/external_vendor/` | Local vendor directories (`HAT`, `NAFNet`, `NAFRSSR`, `PASSRNet`, `iPASSR`) and large `.pth` files |
| `archive/paper_tests/` & `archive/paper_tools/` | LaTeX bundle integrity tests and `render_paper_to_html.py` that depend on archived `reports/paper/` |

---

## Citation & License

If you build on this work, please also cite the foundational **StereoINR** paper and related works:

```bibtex
@inproceedings{liu2025stereoinr,
  title     = {Cross-View Geometry Consistent Stereo Super Resolution with Implicit Neural Representation},
  author    = {Liu, Yi and Liu, Xinyi and others},
  booktitle = {Proceedings of the ACM International Conference on Multimedia (ACM MM)},
  year      = {2025},
  note      = {arXiv:2505.05509}
}
```

This project is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for details.
