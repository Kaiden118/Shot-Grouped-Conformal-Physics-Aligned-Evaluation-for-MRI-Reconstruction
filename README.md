# SCOPE-MRI

**Physics-Aligned Shot-Grouped Holdout Risk for Heterogeneous MRI Reconstruction Selection and Certified Abstention**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

SCOPE-MRI is a ground-truth-free evaluation, per-case solver selection, and certified abstention framework for accelerated multi-coil Cartesian MRI under potential subject motion. Instead of relying on full-data consistency (`Full-DC`) or naive random k-space holdout, SCOPE-MRI uses **shot-grouped, shared-pose motion-aligned, mid-band SNR-weighted holdout risk** together with **unobservable-subspace gating** and **Selection-aware Conformal Risk Control (SCRC)** to select case-by-case across heterogeneous reconstruction solvers or abstain when measurement evidence is insufficient.

---

## Why Naive Ground-Truth-Free Metrics Fail

We formalize and unit-test four core failure modes in measurement-domain model selection (`src/unit_tests_math.py`):

1. **Same-Shot Neighbor Leakage (Random Holdout):** When motion errors correlate within an acquisition shot, random line-level holdout leaks perturbed neighbors between train and validation folds (`0.805 < 1.012` mis-selection in random holdout vs. `2.008 > 1.008` in shot-grouped holdout).
2. **Unaligned Holdout Motion-Blur Bias:** Unaligned L2 holdout targets the motion-averaged blurry expectation ($E[e^{-iks}] = e^{-k^2\sigma^2/2}$; verified for $k=1..3$: theoretical `[0.8353, 0.4868, 0.1979]` vs. Monte Carlo `[0.8339, 0.4837, 0.1951]`), penalizing sharp/motion-compensated reconstructions (`2.67 > 1.33` unaligned vs. `0.00 < 1.33` after pose alignment).
3. **Free-Parameter Absorption Overfitting:** Optimizing per-candidate free motion parameters during scoring allows structural reconstruction errors to be absorbed into spurious pose shifts (`0.0000` free-pose residual vs. `1.5853` under shared TV-anchored pose).
4. **Ill-Conditioned Subspace Identifiability Bound:** Even full-rank multi-coil sub-operators (`cond = 40.0`, weak singular value `0.0353`) can exhibit large image errors (`1.00`) along weakly encoded directions while leaving smaller residuals (`0.0789`) than near-true solutions (`0.10` error, `0.1415` residual). SCOPE-MRI flags high unobservable candidate disagreement (`unobs = 0.9740`) instead of making blind selections.

---

## Framework Overview

1. **TV-Anchored Shared Motion Estimation (`Shared-theta`):** Estimates per-shot rigid translational shifts jointly across shots using a TV/CG-SENSE zero-pose anchor once per scan, shared across all candidates to prevent free-pose error absorption.
2. **Shot-Grouped Mid-Band SNR-Weighted Holdout Risk:** Holds out one acquisition shot at a time, aligns candidate k-space predictions via the shared shot shift, and weights held-out residuals by mid-band empirical coil-noise SNR (`w_mid`) to suppress noise-floor bias in low-SNR sequences (`CORPDFS_FBK`, `0.3T` MRI).
3. **Heterogeneous Candidate Pool:**
   - **Classical PI & TV:** `zf_sense`, `cg_sense_reg`, `fista_tv_weak`, `fista_tv_strong`
   - **Motion-Compensated Physics:** `moco_tv_weak`, `moco_tv_strong`, `moco_varnet`
   - **Deep Learning (Image / Unrolled / E2E):** `complex_unet`, `unrolled_modl`, `official_varnet` (`fastmri.models.VarNet`)
4. **Certified Abstention (`SCRC` + Unobservable Gating):** Abstains when top-candidate disagreement falls primarily in weakly encoded k-space directions or when calibrated holdout risk exceeds the threshold.

---

## Verified Benchmark Highlights

### 1. FastMRI Multi-Coil Knee + fastMRI+ Lesion ROIs (`n = 210` test scans, 6 regimes, 8 candidates)
Results from `src/exp_scope_final.py` (`outputs/scope_knee_8cand.csv`):

| Method / Selector | SSIM | PSNR (dB) | Mean Regret | p95 Regret | Lesion ROI SSIM |
|---|---:|---:|---:|---:|---:|
| **SCOPE-MRI (Ours)** | **0.7363** | **29.88** | **0.0134** | **0.0597** | **0.7831** |
| Shot + Shared-θ (NoW) | 0.7357 | — | — | — | — |
| Random-Holdout | 0.7338 | — | — | — | — |
| Unaligned-Shot | 0.7338 | — | — | — | — |
| Always-MoCo-Weak | 0.7295 | — | — | — | — |
| Always-MoDL | 0.7268 | — | — | — | — |
| Always-TV-Weak | 0.7261 | — | — | — | — |
| Full-DC | 0.7167 | — | — | — | — |
| Always-UNet | 0.7092 | — | — | — | — |

- **Certified Abstention (`SCRC`):** At `64.8%` acceptance coverage, accepted-case SSIM improves from `0.7363` to `0.7771` and low-quality failure rate (`SSIM < 0.75`) drops from `51.4%` to `31.6%`.
- **Pure-PyTorch GPU ESPIRiT:** `0.1732 s/slice` on GPU vs. `26.51 s/slice` CPU `sigpy` (`153x` speedup).

*(Extended 10-candidate benchmarks including `fastmri.models.VarNet` / `MoCo-VarNet` and zero-shot cross-anatomy evaluation on `0.3T` `M4Raw` brain scans are provided in `src/exp_scope_knee_9cand.py` and `src/exp_m4raw_cross_domain.py`.)*

---

## Repository Structure

```text
src/
├── unit_tests_math.py          # Mathematical unit verification of C1, C3, C10, C11
├── exp_plan_a_core.py          # GPU ESPIRiT, Roemer combination, FISTA-TV, CG-SENSE, fastMRI+ ROI eval
├── exp_plan_a_full.py          # TV-anchored shared-theta shift estimator & multi-regime knee pipeline
├── exp_scope_final.py          # 8-candidate SCOPE-MRI benchmark + SCRC abstention & 2x2 ablations
├── train_unrolled_mc.py        # Unrolled MoDL training on probe_train
├── train_unet_mc.py            # Pure image-domain ComplexUNet training on probe_train
├── train_varnet_mc.py          # Official fastmri.models.VarNet training & complex k-space forward
├── exp_scope_knee_9cand.py     # Extended fastMRI Knee benchmark (with VarNet & MoCo-VarNet)
└── exp_m4raw_cross_domain.py   # Zero-shot cross-anatomy (Knee -> 0.3T M4Raw Brain) & real intra-scan motion
```

---

## Quick Start

```bash
# 1. Run mathematical mechanism unit tests (C1, C3, C10, C11)
PYTHONPATH=src python src/unit_tests_math.py

# 2. Train deep learning candidates on probe_train
PYTHONPATH=src python src/train_unrolled_mc.py
PYTHONPATH=src python src/train_unet_mc.py
PYTHONPATH=src python src/train_varnet_mc.py

# 3. Run SCOPE-MRI 8-candidate Knee + fastMRI+ benchmark
PYTHONPATH=src python src/exp_scope_final.py

# 4. Run extended VarNet / MoCo-VarNet Knee and M4Raw cross-domain evaluations
PYTHONPATH=src python src/exp_scope_knee_9cand.py
PYTHONPATH=src python src/exp_m4raw_cross_domain.py
```

---

## Acknowledgements

Built using public MRI datasets and open-source components including [fastMRI](https://github.com/facebookresearch/fastMRI), [fastMRI+](https://github.com/microsoft/fastmri-plus), and [M4Raw](https://huggingface.co/datasets/mylyu/M4Raw_brain).