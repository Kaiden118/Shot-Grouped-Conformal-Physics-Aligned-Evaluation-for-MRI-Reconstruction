# SCOPE-MRI

**When Does Measurement-Domain Holdout Improve Quality Control for Motion-Corrupted MRI Reconstruction?**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

SCOPE-MRI investigates ground-truth-free quality control (failure ranking and risk-controlled abstention) for deployed multi-coil Cartesian MRI reconstructors under motion. Rather than pitching k-space holdout as universally superior or claiming per-case solver selection, this repository systematically characterizes **when in-scan pose-aligned k-space holdout (`Shot-Holdout`) adds incremental value over a zero-holdout baseline (`GD`: image gradient entropy + single-pass native full-data consistency `Full-DC`), and when pose-model mismatch or forward-model alignment causes holdout to fail**.

---

## Key Empirical Findings (Zero-Overlap 249-Volume Knee + 0.3T M4Raw Cohort)

Across `249` zero-overlap fastMRI knee volumes (`50` train / `15` val / `35` legacy diagnostic / `45` disjoint calibration [`15` standardization + `30` CRC threshold] / `54` dev-evaluation `test_unseen` / `50` frozen `blind_confirm` from `multicoil_train`) plus `65` `0.3T` M4Raw brain scans across `4` locally trained reconstructors (`Motion-VarNet`, `MoCo-VarNet`, `Official VarNet`, `MoCo-MoDL`):

1. **Incremental Value Is Solver- and Regime-Conditional (`Tri - GD` vs `GD`):**
   * On pre-aligned iterative pipelines where native `Full-DC` treats corrected motion shifts as residuals (`MoCo-VarNet`), adding pose-aligned holdout (`Tri = (z_shot + z_grad + z_fdc)/3`) improves failure ranking over `GD` under 1D-matched motion (`ORIGINAL-6` `FailAURC`: `0.1164` vs `0.1363`, `-0.0200 [-0.0404, -0.0050]` on 54-vol dev; `0.1221` vs `0.1461`, **`-0.0240 [-0.0533, -0.0044]`** on 50-vol blind confirmation) and improves threshold-free official `RSS LossAURC` across `ALL-8` regimes (`0.3069` vs `0.3337` dev; `0.3158` vs `0.3411` blind).
   * On native end-to-end `Motion-VarNet` (no test-time pose estimator), single-pass `GD` already captures most of the signal (`BLIND ALL-8`: `GD = 0.1052` vs `Tri = 0.1066`, `+0.0015 [-0.0122, +0.0149]`) at ~`6.6×` lower runtime (`0.111s` vs `0.735s/slice`).
2. **Motion-Model Mismatch Causes Interaction Reversal (`ORIG-6` vs `MISMATCH-2`):**
   * When 2D rotation or ACS corruption violates the 1D pose model (`MISMATCH-2`), 1D holdout produces high false-alarm residuals on well-reconstructed scans (`file1000108`, `SSIM = 0.8752`, `GD` pct `0.296` vs `Shot` pct `0.995`), degrading `Dual` and `Tri` relative to `GD` (`Motion-VarNet` `DEV Tri-GD = +0.0186 [+0.0055, +0.0363]`; `BLIND Dual-GD = +0.0478 [+0.0168, +0.0871]`).
   * The regime-interaction $\Delta = (\text{Tri}-\text{GD})_{\text{MIS-2}} - (\text{Tri}-\text{GD})_{\text{ORIG-6}}$ replicates in direction across all 4 models in both cohorts (`DEV Motion-VarNet`: `+0.0293 [+0.0129, +0.0510]`; `BLIND MoCo-VarNet`: `+0.0271 [+0.0040, +0.0538]`; `BLIND MoCo-MoDL`: `+0.0496 [+0.0128, +0.0832]`), and survives removing static-fail `CORPDFS` volumes (`PASS46` / `PASS41`). Note: existing `MISMATCH-2` vs `ORIG-6` groups also differ in failure rate and ETL (`jitter_motion` `etl=1` shows `+0.0363` on `BLIND Motion-VarNet`); `src/exp_controlled_mechanism.py` provides single-factor controlled sweeps to isolate rotation, ACS motion, and ETL cleanly.
3. **Whole-Shot Grouping vs Pose-Aligned Random Holdout (`Tri` vs `TriRand`):**
   * While `Tri` slightly outperformed `TriRand` on `54`-vol dev (`MoCo-VarNet`: `-0.0060 [-0.0101, -0.0024]`), **on the 50-volume frozen blind cohort `Tri` and `TriRand` are indistinguishable across all 4 models** (`+0.0000` to `+0.0015` on `ALL-8`), and **`TriRand - GD` exhibits essentially the same interaction $\Delta$**. The effect stems from **pose-aligned k-space holdout + mid-band SNR weighting**, not interleaved shot grouping alone.
4. **Cross-Domain `0.3T` M4Raw & Real Intra-Scan Motion (`n = 65`):**
   * On real living-subject motion (`real_intra_scan_motion`, `n = 17`, target `inter_rep_ssim`), `Full-DC` fails (`Rho = -0.127 ~ -0.184`), dragging down `GD` (`Motion-VarNet`: `MedFail = 0.3204, Rho = +0.240`), whereas unaligned grouped holdout (`Shot+NoW`) maintains strong failure ranking (`0.1774, +0.797` on `Motion-VarNet`; `0.1756, +0.743` and `Tri = 0.1474, +0.814` on `MoCo-VarNet`). Note that the 1D pose estimator returned `0.0` shifts on all 17 real-motion scans (below the 4% gate on 4-coil `0.3T` non-1D motion), so `M4Raw` supports unaligned holdout consistency rather than 1D pose alignment.
5. **Disjoint-Volume Split CRC (`500` random `15 norm + 30 calib` splits $\rightarrow$ `50 blind`):**
   * On `blind_confirm ALL-8`, all frozen scorers achieve empirical mean joint failure $\le \alpha$ at both $\alpha=0.15$ and $\alpha=0.12$: e.g., at $\alpha=0.12$ on `MoCo-VarNet`, `Tri` achieves higher coverage (`54.4%`, `JointFail = 6.1%`, `CondFail = 11.1%`) than `GD` (`47.3%`, `JointFail = 5.2%`); on `Motion-VarNet`, `GD` achieves `71.7%` (`JointFail = 11.2%`) vs `Tri` `69.1%` (`10.0%`).

---

## Frozen Benchmark Summary (`15 calib_norm` standardization)

### 1. 54-Volume Dev (`test_unseen`, `n=432`) & 50-Volume Blind Confirmation (`blind_confirm`, `n=400`)

`FailAURC` ($\downarrow$, threshold `SSIM < 0.75`). Both `GD`, `Dual`, and `Tri` use unweighted equal-variance z-score averages fixed solely on `15` `calib_only` volumes.

| Cohort & Subset | Model (`SSIM` / `BaseFail`) | `Grad` | `Full-DC` | `Shot` | **`GD`** | **`Dual`** | **`Tri`** | `TriRand` | `Tri - GD` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `DEV ORIG-6` (`n=324`) | `Motion-VarNet` (`0.7885`/`28.7%`) | 0.0973 | 0.0979 | 0.0982 | 0.0843 | 0.0755 | **0.0737** | 0.0755 | **`-0.0107 [-0.0236, -0.0018]`** |
| `DEV ORIG-6` (`n=324`) | `MoCo-VarNet` (`0.7823`/`32.1%`) | 0.1393 | 0.1919 | 0.1293 | 0.1363 | **0.1134** | 0.1164 | 0.1217 | **`-0.0200 [-0.0404, -0.0050]`** |
| `DEV MIS-2` (`n=108`) | `Motion-VarNet` (`0.7713`/`31.5%`) | 0.1068 | 0.1346 | 0.1960 | **0.0899** | 0.1246 | 0.1085 | 0.1090 | **`+0.0186 [+0.0055, +0.0363]`** |
| `DEV MIS-2` (`n=108`) | `MoCo-VarNet` (`0.7572`/`43.5%`) | **0.2180** | 0.3339 | 0.3130 | 0.2290 | 0.2418 | 0.2444 | 0.2524 | `+0.0154 [-0.0295, +0.0599]` |
| `BLIND ORIG-6` (`n=300`) | `Motion-VarNet` (`0.7772`/`33.0%`) | 0.1303 | 0.1443 | 0.1357 | 0.0980 | 0.1031 | **0.0961** | 0.0962 | `-0.0019 [-0.0165, +0.0107]` |
| `BLIND ORIG-6` (`n=300`) | `MoCo-VarNet` (`0.7702`/`39.0%`) | 0.1613 | 0.2224 | 0.1509 | 0.1461 | 0.1271 | **0.1221** | 0.1223 | **`-0.0240 [-0.0533, -0.0044]`** |
| `BLIND MIS-2` (`n=100`) | `Motion-VarNet` (`0.7582`/`40.0%`) | 0.1836 | 0.1761 | 0.2266 | **0.1278** | 0.1756 | 0.1452 | 0.1405 | `+0.0174 [-0.0046, +0.0454]` |
| `BLIND MIS-2` (`n=100`) | `MoCo-VarNet` (`0.7425`/`48.0%`) | 0.2372 | 0.2529 | 0.2692 | **0.1987** | 0.2245 | 0.2018 | 0.1977 | `+0.0031 [-0.0316, +0.0307]` |
| `BLIND ALL-8` (`n=400`) | `Motion-VarNet` (`0.7724`/`34.8%`) | 0.1426 | 0.1523 | 0.1551 | **0.1052** | 0.1191 | 0.1066 | 0.1059 | `+0.0015 [-0.0122, +0.0149]` |
| `BLIND ALL-8` (`n=400`) | `MoCo-VarNet` (`0.7633`/`41.2%`) | 0.1780 | 0.2325 | 0.1763 | 0.1580 | 0.1486 | 0.1403 | **0.1388** | `-0.0177 [-0.0467, +0.0013]` |
| `BLIND ALL-8` (`n=400`) | `Official VarNet` (`0.7640`/`38.5%`) | 0.1617 | 0.2145 | 0.1770 | 0.1298 | 0.1369 | **0.1277** | **0.1277** | `-0.0021 [-0.0176, +0.0117]` |
| `BLIND ALL-8` (`n=400`) | `MoCo-MoDL` (`0.7053`/`63.7%`) | 0.3710 | 0.4862 | 0.4051 | 0.3819 | **0.3644** | 0.3699 | 0.3707 | `-0.0120 [-0.0369, +0.0079]` |

### 2. Regime Interaction $\Delta = (\text{AURC}_{\text{MIS-2}} - \text{AURC}_{\text{ORIG-6}})$ (10,000 Volume-Clustered Bootstraps)

| Cohort | Model | `Tri - GD` $\Delta$ [95% CI] | `TriRand - GD` $\Delta$ [95% CI] | `Dual - GD` $\Delta$ [95% CI] |
|---|---|---:|---:|---:|
| `DEV` (`54` vols) | `Motion-VarNet` | **`+0.0293 [+0.0129, +0.0510]`** | **`+0.0279 [+0.0119, +0.0495]`** | — |
| `DEV` (`54` vols) | `MoCo-VarNet` | `+0.0353 [-0.0025, +0.0764]` | `+0.0380 [-0.0011, +0.0814]` | — |
| `BLIND` (`50` vols) | `Motion-VarNet` | `+0.0193 [-0.0032, +0.0451]` | `+0.0145 [-0.0053, +0.0373]` | **`+0.0427 [+0.0152, +0.0749]`** |
| `BLIND` (`50` vols) | `MoCo-VarNet` | **`+0.0271 [+0.0040, +0.0538]`** | **`+0.0228 [+0.0027, +0.0452]`** | **`+0.0449 [+0.0152, +0.0809]`** |
| `BLIND` (`50` vols) | `Official VarNet` | `+0.0130 [-0.0113, +0.0395]` | `+0.0081 [-0.0165, +0.0355]` | **`+0.0406 [+0.0114, +0.0755]`** |
| `BLIND` (`50` vols) | `MoCo-MoDL` | **`+0.0496 [+0.0128, +0.0832]`** | **`+0.0473 [+0.0108, +0.0805]`** | **`+0.0511 [+0.0141, +0.0841]`** |

### 3. `M4Raw` `0.3T` Cross-Domain & Real Intra-Scan Motion (Scan-ID-Grouped LOO Z-Score)

| Subset (`n_rows / unique_scans`) | Model | `Shot+NoW` MedFail ($\rho$) | `GD` (scan-LOO) MedFail ($\rho$) | `Dual` (scan-LOO) MedFail ($\rho$) | `Tri` (scan-LOO) MedFail ($\rho$) |
|---|---|---:|---:|---:|---:|
| `val_static_real_0.3T` (`24 / 12`) | `Motion-VarNet` | **0.2282 (+0.634)** | 0.3334 (+0.423) | 0.2376 (+0.610) | 0.2768 (+0.570) |
| `val_static_real_0.3T` (`24 / 12`) | `MoCo-VarNet` | **0.2234 (+0.647)** | 0.2997 (+0.480) | 0.2860 (+0.501) | 0.2628 (+0.590) |
| `val_brain_seg_motion` (`24 / 12`) | `Motion-VarNet` | 0.2254 (+0.661) | **0.1532 (+0.955)** | 0.1787 (+0.917) | 0.1567 (+0.950) |
| `val_brain_seg_motion` (`24 / 12`) | `MoCo-VarNet` | 0.2243 (+0.717) | **0.1895 (+0.907)** | 0.1946 (+0.867) | 0.1935 (+0.889) |
| `real_intra_scan_motion` (`17 / 17`) | `Motion-VarNet` | **0.1774 (+0.797)** | 0.3204 (+0.240) | 0.2176 (+0.748) | 0.2169 (+0.632) |
| `real_intra_scan_motion` (`17 / 17`) | `MoCo-VarNet` | 0.1756 (+0.743) | 0.2364 (+0.475) | 0.2045 (+0.757) | **0.1474 (+0.814)** |

---

## Limitations & Audit Notes

1. **Non-replication of shot grouping on blind confirmation:** `Tri` vs `TriRand` showed no advantage on `blind_confirm` (`+0.0000` to `+0.0015`), and `TriRand - GD` yields the same interaction pattern; the mechanism is pose-aligned k-space holdout rather than interleaved shot grouping per se.
2. **Confounding across broad `ORIG-6` vs `MISMATCH-2` buckets:** The pooled interaction mixes acceleration (`4x` vs `6x`), additive noise, ETL (`1` vs `3`), and motion severity; `src/exp_controlled_mechanism.py` isolates pure rotation, ACS corruption, and ETL under matched conditions.
3. **Locally trained checkpoints & computational cost:** All 4 evaluated reconstructors were trained on `50` `probe_train` volumes (external full-train checkpoint support is included via `--nyu-ckpt` in `exp_controlled_mechanism.py`). Multi-fold holdout incurs ~`6.6×` runtime overhead on `Motion-VarNet` (`0.735s` vs `0.111s`) and `4×` on `MoCo-VarNet` (`1.605s` vs `0.401s`).
4. **M4Raw constraints:** The 1D pose estimator returned `0.0` shifts across all `17` real-motion scans, `inter_rep_ssim` measures physical scan-to-scan consistency rather than radiologist diagnostic grading, and zero-shot `3T`-to-`0.3T` `Motion-VarNet` reconstructions exhibit a corner artifact.
5. **Split CRC scope:** CRC bounds unconditional joint failure risk $\mathbb{P}(\text{accept} \land \text{SSIM}<0.75) \le \alpha$, not conditional accepted failure rate, and can exceed $\alpha$ on high-failure solvers (`MoCo-MoDL`, `59.3%–63.7%` base fail) under `n=30` calibration slack.

---

## Repository Structure & Quick Start

```text
src/
├── unit_tests_math.py             # Mathematical unit checks (leakage, blur bias, pose absorption, SVD bound)
├── exp_plan_a_core.py             # GPU ESPIRiT, Roemer combination, FISTA-TV, CG-SENSE, fastMRI+ ROI eval
├── exp_plan_a_full.py             # ACS-anchored CG-SENSE pose estimator & knee simulation
├── train_varnet_mc.py             # Local fastMRI VarNet training (8 cascades)
├── train_varnet_motion.py         # End-to-end Motion-Augmented VarNet (inference-time pose-free)
├── make_r1_calib_split.py         # Zero-overlap split generator (calib_only/test_unseen & --blind-only)
├── exp_r1_failure_ranking.py      # Main multi-model knee benchmark (ORIG-6 + MISMATCH-2 + ablations)
├── exp_r1_m4raw.py                # 0.3T M4Raw cross-anatomy & real intra-scan motion benchmark
├── exp_controlled_mechanism.py    # Controlled single-factor sweeps (rotation, ACS motion, ETL) + optional --nyu-ckpt
├── audit_paper_results.py         # Pure-stdlib frozen evaluation (15/30/54/50 splits, 10k boot, 500 CRC, case export)
└── export_paper_cases.py          # Reproducible 2x4 qualitative case panels (.png + .npz)
```

```bash
# 1. Run mathematical unit checks
PYTHONPATH=src python3 src/unit_tests_math.py

# 2. Run frozen paper audit on existing CSVs (pure Python 3 stdlib, zero GPU)
python3 src/audit_paper_results.py \
  --knee-csv outputs/r1_knee_clean_99.csv \
  --m4raw-csv outputs/r1_m4raw_clean.csv \
  --blind-csv outputs/r1_knee_p2_blind.csv

# 3. Run controlled single-factor mechanism sweeps on 50 blind volumes (GPU)
PYTHONPATH=src $PY src/exp_controlled_mechanism.py \
  --splits data/splits_p2_blind.json \
  --eval-split blind_confirm \
  --calib-csv outputs/r1_knee_clean_99.csv \
  --out-csv outputs/controlled_mechanism_blind50.csv

# 4. Export qualitative case panels (GPU/CPU)
PYTHONPATH=src $PY src/export_paper_cases.py \
  --splits data/splits_r1_clean.json \
  --m4raw-dir /scratch1/zechuanl/m4raw \
  --out-dir outputs/paper_cases
```
