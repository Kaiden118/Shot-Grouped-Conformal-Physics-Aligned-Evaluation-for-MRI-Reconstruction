# SCOPE-MRI

**In-Scan Pose-Aligned Shot-Grouped Holdout Risk for Failure Ranking and Abstention in Accelerated Motion-Compensated MRI**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

SCOPE-MRI is a ground-truth-free failure ranking and abstention framework for accelerated multi-coil Cartesian MRI reconstruction under potential subject motion. Instead of relying on full-data consistency (`Full-DC`), unaligned random k-space holdout, or naive shift-magnitude heuristics, SCOPE-MRI uses **in-scan shared-pose aligned, shot-grouped, mid-band SNR-weighted holdout residuals** to rank residual reconstruction failures of a deployed motion-compensated solver (`MoCo-VarNet`) without ground truth and calibrate risk-controlled abstention via volume-clustered Conformal Risk Control (CRC).

---

## Why Pivot From Heterogeneous Selection to Failure Ranking?

In our 10-solver fastMRI multi-coil knee benchmark (`35` test volumes $\times$ `6` simulated regimes = `210` volume-regime observations, `src/exp_scope_knee_9cand.py`), adding strong deep learning baselines (`Official VarNet` and `MoCo-VarNet`) revealed a sharp negative result for per-case solver selection:

* **Single strong solver near-dominance:** Fixed `Always-MoCo-VarNet` achieves `SSIM = 0.7921` (`PSNR = 31.56 dB`, `ROI_SSIM = 0.8100`), leaving a 10-solver Oracle gap of only `+0.0092` (`Oracle = 0.8013`; 2-solver `{VarNet, MoCo-VarNet}` Oracle gap `+0.0091`, 95% CI `[+0.0060, +0.0128]`).
* **Cross-architecture mis-selection:** Per-case selection drops to `SSIM = 0.7799` in the 10-solver pool (`-0.0122` vs `Always-MoCo-VarNet`, 95% CI `[-0.0186, -0.0062]`) and `0.7840` even in a 4-strong-solver pool (`-0.0081`), driven by cross-architecture forward-operator calibration bias (`VarNet` native `k_pred` vs ESPIRiT-reencoded `MoDL`/`TV`, which turns `MoCo-VarNet` failure correlation negative if forced through ESPIRiT re-encoding: `AURC 0.3817, Rho = -0.390` vs native `0.0914, +0.711`).
* **Real deployment bottleneck:** Even with `MoCo-VarNet`, **`29.5%`** of scans under the 6 original regimes (and **`40.0%`** under mismatched 2D rotation / ACS motion) still fail (`SSIM < 0.75`). Reliably flagging those failure cases without ground truth—rather than switching among weaker solvers—is the actionable bottleneck.

---

## Mathematical Failure Modes (`src/unit_tests_math.py`)

We unit-test four measurement-domain failure mechanisms (`PYTHONPATH=src python src/unit_tests_math.py`):

1. **Same-Shot Neighbor Leakage (Random Holdout):** Under shot-correlated perturbations, random line-level holdout leaks perturbed neighbors across folds (`0.805 < 1.012` mis-selection in random holdout vs `2.008 > 1.008` in shot-grouped holdout).
2. **Unaligned Holdout Motion-Blur Bias:** Unaligned L2 holdout targets the motion-averaged blurry expectation ($E[e^{-iks}] = e^{-k^2\sigma^2/2}$; verified for $k=1..3$: theoretical `[0.8353, 0.4868, 0.1979]` vs Monte Carlo `[0.8339, 0.4837, 0.1951]`), penalizing sharp reconstructions (`2.67 > 1.33` unaligned vs `0.00 < 1.33` after pose alignment).
3. **Free-Parameter Absorption Overfitting:** Per-candidate free pose optimization absorbs structural errors into spurious shifts (`0.0000` free-pose residual vs `1.5853` under locked shared pose).
4. **Ill-Conditioned Subspace Identifiability Bound:** Even full-rank multi-coil sub-operators (`cond = 40.0`, weakest right singular value `0.0353`) yield smaller measurement residuals (`0.0353`) for large errors (`1.00` along `Vh[-1].conj()`) than for near-true solutions (`0.10` error along `Vh[0].conj()`, `0.1415` residual), motivating caution on weakly observed disagreement (`0.9789` unobservable fraction).

---

## Framework Overview (`src/exp_r1_failure_ranking.py`)

1. **ACS-Anchored CG-SENSE In-Scan Shared Pose Estimation (`Shared-theta`):** Estimates per-shot 1D readout shifts once per scan using leave-shot-out CG-SENSE references and a low-frequency ACS zero-pose anchor (`estimate_shifts_tv_anchored` in `src/exp_plan_a_full.py`; note `img_tv_norm` is unused in the estimator). Because all shots' observations contribute to in-scan pose fitting, we explicitly validate non-reuse via a **readout-split ablation (`RO-split`)** that fits shifts strictly on even readout samples (`kx` even) and scores residuals strictly on odd readout samples (`kx` odd), plus a non-CG **FISTA-TV pose ablation (`FISTA-pose`)**.
2. **Shot-Grouped Mid-Band SNR-Weighted Holdout Risk:** Holds out one acquisition shot at a time, aligns the deployed solver's native `k_pred` prediction via the shared shot shift, and weights held-out residuals by mid-band empirical coil-noise SNR (`w_mid`).
3. **Volume-Clustered Conformal Risk Control (CRC):** Evaluates empirical risk-coverage curves (`AURC`, `Fail@70/80/90%`) and volume-clustered CRC over disjoint volume splits (`Loss_v(tau) = mean_r 1[SSIM_{v,r} < 0.75 and S_{v,r} <= tau]`). We report empirical Risk-Coverage and disjoint cross-validated CRC rather than claiming distribution-free conditional Learn-then-Test certification, which requires a larger dedicated external calibration cohort.

---

## Benchmark Results

### 1. FastMRI Multi-Coil Knee — Fixed `MoCo-VarNet` (`35` test volumes, `src/exp_r1_failure_ranking.py`)

Evaluated on `35` held-out volumes (`CORPD_FBK`: 132, `CORPDFS_FBK`: 78 in the 6 original regimes; `gt_sense` is single-slice ESPIRiT coil-combined reference; `ROI` denotes bounding-box neighborhood `SSIM >= 32x32` on `fastMRI+`). Confidence intervals are 35-volume clustered paired Bootstraps (`1,000` resamples).

#### Original 6 Simulated Regimes (`n = 210`, mean `SSIM = 0.7921`, `ROI_SSIM = 0.8100`, base failure `< 0.75`: `29.5%`)

| Risk Scorer | Fail-AURC ↓ | Loss-AURC ↓ | Fail@70% ↓ | SSIM@70% ↑ | ROI@70% ↑ | Pool $\rho$ ↑ | Mean Regime $\rho$ ↑ | $\Delta$ Fail-AURC vs Ours (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours (`Shared-theta + MidBand`)** | **0.0914** | **0.1590** | **12.2%** | **0.8270** | **0.8463** | **+0.711** | **+0.689** | — |
| `Ours (FISTA-pose)` | 0.0907 | 0.1613 | 12.9% | 0.8252 | 0.8412 | +0.666 | +0.640 | `+0.0007 [-0.0102, +0.0119]` |
| `Ours (RO-split pose)` | 0.0948 | 0.1594 | 12.9% | 0.8263 | 0.8429 | +0.700 | +0.674 | `-0.0035 [-0.0078, -0.0003]` |
| `Random + Shared-theta + MidBand` | 0.0984 | 0.1627 | 12.2% | 0.8255 | 0.8448 | +0.659 | +0.638 | **`-0.0070 [-0.0158, -0.0002]`** |
| `Shot + Shared-theta (NoW)` | 0.1163 | 0.1644 | 17.0% | 0.8183 | 0.8410 | +0.600 | +0.561 | **`-0.0249 [-0.0412, -0.0120]`** |
| `Unaligned-Shot` | 0.1239 | 0.1682 | 21.1% | 0.8085 | 0.8365 | +0.497 | +0.415 | **`-0.0326 [-0.0610, -0.0086]`** |
| `Random-Holdout (Raw)` | 0.1259 | 0.1693 | 18.4% | 0.8130 | 0.8343 | +0.499 | +0.431 | **`-0.0346 [-0.0584, -0.0126]`** |
| `Full-DC (Native)` | 0.1311 | 0.1683 | 17.0% | 0.8167 | 0.8338 | +0.535 | +0.552 | **`-0.0397 [-0.0817, -0.0074]`** |
| `Shot-Median` (EventMC-inspired) | 0.1348 | — | 23.8% | 0.8028 | — | +0.493 | +0.369 | **`-0.0435 [-0.0747, -0.0164]`** |
| `Pose-Aligned Full-DC` | 0.1574 | 0.1724 | 18.4% | 0.8164 | 0.8352 | +0.490 | +0.552 | **`-0.0660 [-0.1357, -0.0228]`** |
| `Max-Est-Shift` (motion magnitude) | 0.2458 | 0.1986 | 26.5% | 0.7971 | 0.8128 | +0.098 | -0.095 | **`-0.1544 [-0.2901, -0.0806]`** |
| `Noise-Sigma` | 0.3206 | — | 30.6% | 0.7932 | — | +0.033 | -0.121 | **`-0.2293 [-0.3402, -0.1261]`** |

* **Threshold-free `Loss-AURC` (`1 - SSIM`)** yields the same ranking: `Ours` (`0.1590`) significantly beats `Random+Aligned+Mid` (`-0.0038 [-0.0058, -0.0019]`), `Shot+NoW` (`-0.0054 [-0.0099, -0.0020]`), `Unaligned-Shot` (`-0.0093`), `Full-DC` (`-0.0093 [-0.0177, -0.0009]`), `Rand-Raw` (`-0.0103`), and `Max-Est-Shift` (`-0.0396`).
* **In-fold vs full-data consistency:** 3-shot leave-one-shot-out `SSIM` correlates tightly with 4-shot delivered `SSIM` (`Spearman = +0.935`, `Kendall tau = +0.800` for `MoCo-VarNet`; `+0.995` / `+0.946` for `Official VarNet`).
* **Disjoint Volume-Clustered CRC (`200` random `17/18` volume splits):** At target joint failure $\alpha = 0.15$ ($\alpha = 0.12$), `Ours` achieves mean coverage `73.1%` (`62.1%`) with empirical joint failure `10.2%` (`6.6%`) and conditional accepted failure `13.7%` (`10.1%`).

#### Per-Regime Breakdown & Mismatched Motion Stress Tests (`MoCo-VarNet`, `n = 35` each)

| Regime | Base Fail | `Ours` Fail-AURC ($\rho$) | `Rand+Aln+Mid` ($\rho$) | `Shot+NoW` ($\rho$) | `Unaligned-Shot` ($\rho$) | `Full-DC` ($\rho$) |
|---|---:|---:|---:|---:|---:|---:|
| `static_clean` | 8.6% | **0.0157** (+0.691) | **0.0157** (+0.694) | 0.0218 (+0.561) | 0.0218 (+0.561) | 0.0172 (+0.698) |
| `sparse_motion` | 31.4% | **0.1113** (+0.681) | 0.1316 (+0.589) | 0.1554 (+0.548) | 0.1502 (+0.471) | 0.1609 (+0.592) |
| `segmented_motion` | 28.6% | **0.0612** (+0.752) | 0.0633 (+0.697) | 0.0801 (+0.727) | 0.1022 (+0.535) | 0.0951 (+0.539) |
| `jitter_motion` | 42.9% | 0.1827 (**+0.670**) | 0.2059 (+0.534) | 0.2072 (+0.548) | 0.2341 (+0.108) | **0.1716** (+0.656) |
| `severe_compound` | 45.7% | 0.2071 (**+0.645**) | **0.1993** (+0.636) | 0.2642 (+0.353) | 0.3144 (+0.255) | 0.3227 (+0.258) |
| `block_seg_motion` | 20.0% | 0.0351 (**+0.694**) | **0.0323** (+0.680) | 0.0588 (+0.629) | 0.0662 (+0.557) | 0.0473 (+0.569) |
| `mismatch_2d_rot` | 45.7% | **0.2095** (+0.456) | 0.2213 (+0.421) | 0.2366 (+0.316) | 0.2841 (+0.234) | 0.2626 (+0.510) |
| `mismatch_acs_motion` | 34.3% | 0.1310 (+0.606) | **0.1197** (+0.622) | 0.1463 (+0.473) | 0.1687 (+0.396) | 0.1586 (+0.596) |

* **Important nuance on `MISMATCH-2` (`n = 70`) and uncompensated `Official VarNet`:**
  * On `MISMATCH-2` (`MoCo-VarNet`), `Ours` (`0.1839`) remains markedly better than `Pose-Aligned Full-DC` (`0.2842`), `Unaligned-Shot` (`0.2251`, significant `-0.0411 [-0.0856, -0.0099]`), `Full-DC` (`0.2288`), and `Max-Shift` (`0.3382`), but **does not outperform `Random+Aligned+Mid` (`0.1761`, diff `+0.0078 [-0.0101, +0.0282]`)**, indicating that when 2D rotation or ACS corruption violates the 1D shot model, the main drivers of ranking gain are **shared-pose alignment** and **mid-band SNR weighting**, whereas shot grouping adds significant extra value specifically under matched segmented/sparse 1D motion (`ORIGINAL-6`).
  * On uncompensated **`Official VarNet`**, `Ours` (`0.1194` on `ORIGINAL-6`) beats `Full-DC` (`0.1563`), `Shot+NoW` (`0.1480`), and `Max-Shift` (`0.2453`), but ties `Random+Aligned+Mid` (`0.1166`) and **loses to `Full-DC` on `MISMATCH-2` (`0.1874` vs `0.1501`)**, because subtracting shared rigid shifts hides raw motion inconsistency when the solver itself lacks motion compensation.

---

### 2. Zero-Shot Cross-Anatomy (`0.3T` M4Raw Brain) & Real In-Vivo Motion (`src/exp_r1_m4raw.py`)

Evaluated zero-shot with knee-trained `MoCo-VarNet` (`r1_m4raw_failure_ranking.csv`, `n = 65`):
* `val_static_real_0.3T` (`n = 24`, 12 subjects $\times$ AXT1/AXT2): `rep01` input evaluated against **disjoint** `0.5 * (rep02 + rep03)` reference (eliminating self-measurement leakage).
* `val_brain_seg_motion` (`n = 24`): simulated segmented brain motion (`etl = 3`).
* `real_intra_scan_motion` (`n = 17`, T1 real living-subject motion): evaluated against `inter_rep_ssim` (`mean = 0.5600`, `median = 0.5753`). Because zero-shot 0.3T SSIM lies around `0.43–0.56`, we report threshold-free **`Loss-AURC`** and **median-split `MedFail-AURC`** alongside Spearman $\rho$.

| Subset (`MoCo-VarNet`) | `Ours (w_mid)` LossAURC / MedFail / $\rho$ | `Shot+NoW` LossAURC / MedFail / $\rho$ | `Rand+Aln+Mid` LossAURC / MedFail / $\rho$ | `Rand-Raw` LossAURC / MedFail / $\rho$ | `Full-DC` LossAURC / MedFail / $\rho$ | `Noise-Sigma` LossAURC / MedFail / $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| `val_static_real_0.3T` (`n=24`) | 0.4955 / 0.3633 / +0.370 | **0.4489 / 0.2234 / +0.647** | 0.5175 / 0.4059 / +0.165 | **0.4456 / 0.2188 / +0.651** | 0.5283 / 0.5413 / +0.174 | 0.4736 / 0.2797 / +0.459 |
| `val_brain_seg_motion` (`n=24`) | 0.3669 / 0.2638 / +0.625 | **0.3564 / 0.2243 / +0.717** | 0.3688 / 0.2560 / +0.583 | 0.3850 / 0.3152 / +0.350 | 0.4328 / 0.4784 / +0.036 | 0.3973 / 0.3147 / +0.048 |
| `real_intra_scan_motion` (`n=17`) | 0.3862 / 0.1774 / +0.721 | **0.3853 / 0.1756 / +0.743** | 0.3889 / 0.2848 / +0.652 | 0.3900 / 0.2882 / +0.701 | 0.4201 / 0.4745 / -0.127 | 0.4181 / 0.4794 / -0.125 |

* **Real in-vivo motion (`n = 17`):** Shot-grouped holdout (`Shot+NoW` / `Ours`) cuts `MedFail-AURC` from `0.4745` (`Full-DC`, $\rho = -0.127$) and `0.2882` (`Rand-Raw`) down to **`0.1756–0.1774`** ($\rho = +0.721\text{ to }+0.743$; `Shot+NoW` vs `Full-DC` Loss-AURC diff `-0.0349 [-0.0586, -0.0027]`).
* **Negative cross-field transfer findings:** On 4-coil `0.3T` M4Raw (`195/256` PE support, much lower SNR than `3T` knee), the knee-tuned hard spatial window in `midband_snr_weight` degrades `Ours` relative to unweighted `Shot+NoW` (`val_static_real_0.3T`: `+0.370` vs `+0.647`; `val_brain_seg_motion`: `+0.625` vs `+0.717`), and the conservative `n_coils <= 6` shift gate (`min_req = 0.040`) does not trigger on `real_intra_scan_motion` (`0/17` shifts detected).

---

## Positioning & Related Work

* **EventMC** (Jiang et al., arXiv `2611.01902`, 2026) uses sub-window holdout prediction and robust z-scores for intra-scan motion detection/reconstruction; our `Pose-Aligned Full-DC` and `Shot-Median` baselines are inspired by its full-DC and per-shot ideas, whereas SCOPE-MRI targets **post-reconstruction failure ranking and risk-controlled abstention** via shared-pose alignment and mid-band weighting.
* **Haselbeck et al.** (arXiv `2612.13957`, 2026) hold out 5% k-space to benchmark heterogeneous solvers on static acquisitions; **Osei et al.** (MRI, 2026) and **Yu, Fessler, Jiang** (IEEE TMI, 2026) use random k-space splits for single-solver tuning/assessment; **Ward** (arXiv `0803.1845`, 2009) analyzes cross-validated measurement selection under random splits. SCOPE-MRI isolates when structured shot grouping, shared pose alignment, and mid-band SNR weighting improve case-level failure ranking under motion.
* **Conformal Risk Control** (Angelopoulos et al., ICLR 2024) provides the finite-sample unconditional risk bound used in our volume-clustered CRC evaluation (distinct from Selective Conformal Risk Control / SCRC in Xu et al., arXiv `2512.12844`, 2025, which we do not use).

---

## Limitations

1. **Simulated knee motion & fixed test split:** All `35` knee test volumes use retrospective simulated motion (`1D` readout shifts in `ORIGINAL-6`; `2D` + rotation / ACS shifts in `MISMATCH-2`), and the `35` volume IDs were fixed from the original `splits_mc.json` split (`100` multi-coil fastMRI+ volumes total).
2. **Scope of applicability:** The shared-pose holdout score targets **motion-compensated solvers (`MoCo-VarNet`)**; for uncompensated solvers (`Official VarNet`), pose alignment partially masks raw motion inconsistencies under mismatched motion.
3. **Field-strength / coil-count sensitivity:** `midband_snr_weight` and the `n_coils <= 6` shift threshold (`min_req = 0.040`) were chosen for `3T` multi-coil knee MRI and are sub-optimal zero-shot on `0.3T` 4-coil `M4Raw`.
4. **Statistical guarantee scope:** Our CRC evaluation controls **unconditional joint failure risk** ($\mathbb{E}[\mathbf{1}\{\text{fail} \land \text{accept}\}] \le \alpha$) over disjoint `17/18` volume splits rather than providing a high-probability finite-sample conditional LTT guarantee (which requires a larger held-out calibration cohort).

---

## Repository Structure & Quick Start

```text
src/
├── unit_tests_math.py          # Mathematical unit verification of 4 failure modes
├── exp_plan_a_core.py          # GPU ESPIRiT, Roemer combination, FISTA-TV, CG-SENSE, fastMRI+ ROI eval
├── exp_plan_a_full.py          # ACS-anchored CG-SENSE shared-theta shift estimator & knee simulation
├── train_varnet_mc.py          # Local fastMRI VarNet training (8 cascades, 320x320 crop loss)
├── exp_r1_failure_ranking.py   # Primary R1 knee benchmark (ORIGINAL-6 + MISMATCH-2 + C003/C009/C013/C014/CRC)
├── exp_r1_m4raw.py             # R1 zero-shot 0.3T M4Raw & real intra-scan motion evaluation
├── make_r1_calib_split.py      # Helper to split additional unused .h5 volumes for disjoint calibration
├── exp_scope_final.py          # Legacy 8-candidate selection benchmark (retained for provenance)
└── exp_scope_knee_9cand.py     # Legacy 10-candidate selection benchmark showing single-solver dominance
```

```bash
# 1. Run mathematical mechanism unit tests
PYTHONPATH=src python src/unit_tests_math.py

# 2. Run primary R1 failure-ranking benchmark on fastMRI Knee
PYTHONPATH=src python src/exp_r1_failure_ranking.py \
  --splits data/splits_mc.json \
  --eval-splits test \
  --out-csv outputs/r1_knee_failure_ranking.csv

# 3. Run R1 cross-domain & real intra-scan motion benchmark on 0.3T M4Raw
PYTHONPATH=src python src/exp_r1_m4raw.py \
  --m4raw-dir /scratch1/zechuanl/m4raw \
  --out-csv outputs/r1_m4raw_failure_ranking.csv
```

---

## Acknowledgements

Built using public MRI datasets and open-source components including [fastMRI](https://github.com/facebookresearch/fastMRI), [fastMRI+](https://github.com/microsoft/fastmri-plus), and [M4Raw](https://huggingface.co/datasets/mylyu/M4Raw_brain).
