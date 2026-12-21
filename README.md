# StereoINR

Continuous stereo super-resolution optimized for embedded XR passthrough hardware (**Meta Quest 3S** / **Qualcomm Snapdragon XR2 Gen 2 & Hexagon NPU**), building on **StereoINR** (*ACM Multimedia 2025*, `arXiv:2505.05509`).

## Overview
- **Problem:** Meta Quest 3S color passthrough (~`20 PPD`) blurs fine text below `12 pt` at reading distance (`35 cm`), while `90 Hz` VR frames allow a strict **`11.11 ms`** end-to-end latency budget for both eyes.
- **Approach:** Adapts implicit neural representations (INR) for continuous stereo super-resolution with hardware-aware optimization, benchmarking, and visual ablation studies.

## Repository Structure
| Path | Description |
| :--- | :--- |
| `src/`, `external/` | Core model implementation and reference baselines |
| `configs/`, `scripts/`, `deployment/` | Training configs, evaluation scripts, and deployment assets |
| `datasets/`, `weights/` | Dataset configs and pretrained weights |
| `notebooks/`, `outputs/`, `logs/` | Experiment notebooks, generated figures, and training logs |
| `papers/`, `reports/`, `tests/` | Paper drafts, audit tables, and tests |
| `docs/` | Detailed technical documentation and reports |

## Documentation
- [**Full Technical Report (Vietnamese)**](docs/TECHNICAL_REPORT_VI.md) — complete hardware benchmarks, dataset specs, visual comparison gallery, and limitation analysis.

## License
Licensed under the Apache License 2.0 — see [`LICENSE`](LICENSE).