import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import sigpy as sp
import sigpy.mri as mr

from degradation_sim import (
    center_crop,
    compute_psnr,
    compute_ssim,
    fft2c,
    ifft2c,
    make_shot_grouped_holdout_folds,
    simulate_compound_scan,
)
from physics_features import extract_phase_sensitive_diagnostics


def sigpy_recon(kspace_2d: np.ndarray, mask_2d: np.ndarray, method: str, lamda: float = 0.001, max_iter: int = 30) -> np.ndarray:
    """Run SigPy single-coil reconstruction returning complex 2D image (H, W) in original scale."""
    if method == "zf":
        return ifft2c(kspace_2d).astype(np.complex64)

    img_zf = ifft2c(kspace_2d)
    scale = float(np.max(np.abs(img_zf))) + 1e-12
    y_norm = (kspace_2d / scale).astype(np.complex64)[None, ...]
    mps = np.ones_like(y_norm, dtype=np.complex64)
    weights = mask_2d.astype(np.float32)[None, ...]

    device = sp.Device(-1)
    if method == "l1_wavelet":
        app = mr.app.L1WaveletRecon(
            y=y_norm, mps=mps, lamda=lamda, weights=weights, wave_name="db4", max_iter=max_iter, device=device, show_pbar=False
        )
    elif method == "tv":
        app = mr.app.TotalVariationRecon(
            y=y_norm, mps=mps, lamda=lamda, weights=weights, max_iter=max_iter, device=device, show_pbar=False
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    recon_norm = np.asarray(app.run())
    if recon_norm.ndim == 3:
        recon_norm = recon_norm[0]
    return (recon_norm * scale).astype(np.complex64)


def _ifft1c_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(arr, axes=(axis,)), axis=axis, norm="ortho"),
        axes=(axis,),
    )


def estimate_and_correct_shot_shifts_from_input(
    k_input: np.ndarray,
    t_mask: np.ndarray,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    search_range_px: float = 8.0,
    n_passes: int = 2,
    crop_shape: Tuple[int, int] = (320, 320),
) -> Tuple[np.ndarray, Dict[int, float]]:
    """
    Phase-0: Estimate per-shot rigid shift strictly from input subset T (NEVER touching V)
    by coordinate-descent minimization of image-domain Total Variation (TV).
    Uses exact linear decomposition on shot columns for speed.
    """
    h, w = k_input.shape
    th, tw = crop_shape
    h0, w0 = max(0, (h - th) // 2), max(0, (w - tw) // 2)

    fe_coords = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    grid_shifts = np.linspace(-search_range_px, search_range_px, 49, dtype=np.float32)
    # 补偿阶段是乘以 exp(+i 2pi s f) 来抵消前向退化的 exp(-i 2pi s f)
    ramps = np.exp(+1j * 2.0 * np.pi * grid_shifts[:, None] * fe_coords[None, :]).astype(np.complex64)

    k_corr = k_input.copy()
    t_1d = t_mask[0] > 0.5
    unique_shots = [int(s) for s in np.unique(shot_ids) if s >= 0]
    total_shifts: Dict[int, float] = {sid: 0.0 for sid in unique_shots}

    # 预先缓存每个 shot 在中心裁剪区域上的 PE-IDFT 基底矩阵
    shot_cols_map = {}
    shot_basis_map = {}
    eye_w = np.eye(w, dtype=np.complex64)
    for sid in unique_shots:
        cols = np.where((shot_ids == sid) & t_1d & (~acs_1d))[0]
        if len(cols) == 0:
            continue
        shot_cols_map[sid] = cols
        b_pe = _ifft1c_axis(eye_w[cols], axis=-1)[:, w0 : w0 + tw]  # (C_g, tw)
        shot_basis_map[sid] = b_pe

    for _ in range(n_passes):
        for sid, cols in shot_cols_map.items():
            k_g = k_corr[:, cols]  # (H, C_g)
            k_other = k_corr.copy()
            k_other[:, cols] = 0.0
            img_other_crop = ifft2c(k_other)[h0 : h0 + th, w0 : w0 + tw]  # (th, tw)

            # (S, H, C_g) -> 沿 FE 做 1D IFFT -> 裁剪 -> 乘以 PE 基底 -> (S, th, tw)
            a_s = ramps[:, :, None] * k_g[None, :, :]
            a_fe = _ifft1c_axis(a_s, axis=-2)[:, h0 : h0 + th, :]
            img_g_crop = a_fe @ shot_basis_map[sid]
            mag = np.abs(img_other_crop[None, :, :] + img_g_crop)

            # 图像总变差 (TV)：位移抵消越准，鬼影越少，TV 越小
            tv = np.mean(np.abs(mag[:, 1:, :] - mag[:, :-1, :]), axis=(1, 2)) + np.mean(
                np.abs(mag[:, :, 1:] - mag[:, :, :-1]), axis=(1, 2)
            )
            best_s = float(grid_shifts[int(np.argmin(tv))])
            if best_s != 0.0:
                corr_ramp = np.exp(+1j * 2.0 * np.pi * best_s * fe_coords).astype(np.complex64)
                k_corr[:, cols] *= corr_ramp[:, None]
                total_shifts[sid] += best_s

    return k_corr, total_shifts


def compute_whitened_holdout_risk(
    x_cand_complex: np.ndarray,
    k_measured: np.ndarray,
    v_mask: np.ndarray,
    shot_ids: np.ndarray,
    est_shifts: Dict[int, float],
    sigma_c_hat: float,
) -> float:
    """
    Compute whitened holdout measurement prediction risk R_V(m):
      (1 / |V|) * || A_{theta_hat(T), V} x_cand - y_V ||^2 / sigma_c_hat^2
    """
    h, _ = k_measured.shape
    k_pred = fft2c(x_cand_complex).copy()
    fe_coords = np.linspace(-0.5, 0.5, h, dtype=np.float32)

    v_1d = v_mask[0] > 0.5
    v_cols = np.where(v_1d)[0]
    if len(v_cols) == 0:
        return float("nan")

    for col in v_cols:
        sid = int(shot_ids[col])
        shift = est_shifts.get(sid, 0.0)
        if shift != 0.0:
            ramp = np.exp(-1j * 2.0 * np.pi * shift * fe_coords).astype(np.complex64)
            k_pred[:, col] *= ramp

    diff = k_pred[:, v_cols] - k_measured[:, v_cols]
    mse_v = float(np.mean(np.abs(diff) ** 2))
    return float(mse_v / (sigma_c_hat ** 2 + 1e-16))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--split-name", type=str, default="test", choices=["probe_train", "probe_val", "test"])
    parser.add_argument("--max-volumes", type=int, default=5)
    parser.add_argument("--slices-per-vol", type=int, default=2)
    parser.add_argument("--accel", type=float, default=4.0)
    parser.add_argument("--motion-std", type=float, default=3.0)
    parser.add_argument("--noise-rel", type=float, default=0.05)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/baseline_results.csv"))
    args = parser.parse_args()

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)

    vol_ids: List[str] = splits[args.split_name][: args.max_volumes]
    id_to_path: Dict[str, str] = splits["id_to_path"]

    methods = [
        ("zf", False, {}),
        ("l1_wavelet", False, {"lamda": 0.001, "max_iter": 30}),
        ("tv", False, {"lamda": 0.001, "max_iter": 30}),
        ("mc_l1_wavelet", True, {"lamda": 0.001, "max_iter": 30}),
    ]

    records = []
    for v_idx, fid in enumerate(vol_ids):
        h5_path = Path(id_to_path[fid])
        with h5py.File(h5_path, "r") as hf:
            kspace_vol = hf["kspace"][:]

        num_slices = kspace_vol.shape[0]
        mid_indices = np.linspace(num_slices // 4, 3 * num_slices // 4, args.slices_per_vol, dtype=int)

        for s_idx in mid_indices:
            full_k = kspace_vol[int(s_idx)].astype(np.complex64)
            sim = simulate_compound_scan(
                full_k,
                accel=args.accel,
                motion_std_px=args.motion_std,
                noise_rel_std=args.noise_rel,
                seed=v_idx * 100 + int(s_idx),
            )
            _, diag = extract_phase_sensitive_diagnostics(sim.kspace_measured, sim.mask_2d, sim.acs_1d)
            folds = make_shot_grouped_holdout_folds(
                sim.mask_2d, sim.acs_1d, sim.shot_ids, n_folds=args.n_folds, seed=v_idx * 100 + int(s_idx)
            )

            # 在全观测 Omega 上做一次 Phase-0 运动校正（供 mc_l1_wavelet 使用）
            k_full_mc, shifts_full = estimate_and_correct_shot_shifts_from_input(
                sim.kspace_measured, sim.mask_2d, sim.acs_1d, sim.shot_ids
            )
            # 计算运动估计准确度 MAE (px)
            shift_mae = float(
                np.mean([abs(shifts_full[s] - sim.true_shifts[s]) for s in sim.true_shifts])
            )

            row: Dict[str, float] = {
                "file": fid,
                "slice": int(s_idx),
                "sigma_c_true": sim.sigma_c_true,
                "sigma_c_hat": diag["sigma_c_hat"],
                "shift_mae_px": shift_mae,
            }

            # 预先算好每折输入 T 上的 Phase-0 运动估计（严格不碰 V）
            fold_mc_cache = []
            for t_mask, v_mask in folds:
                k_t = (sim.kspace_measured * t_mask).astype(np.complex64)
                k_t_mc, est_shifts = estimate_and_correct_shot_shifts_from_input(
                    k_t, t_mask, sim.acs_1d, sim.shot_ids
                )
                fold_mc_cache.append((t_mask, v_mask, k_t, k_t_mc, est_shifts))

            for m_name, use_mc, m_kwargs in methods:
                k_in_full = k_full_mc if use_mc else sim.kspace_measured
                base_m = "l1_wavelet" if m_name == "mc_l1_wavelet" else m_name
                x_full = sigpy_recon(k_in_full, sim.mask_2d, base_m, **m_kwargs)
                mag_full = center_crop(np.abs(x_full), sim.img_gt.shape).astype(np.float32)
                row[f"{m_name}_psnr"] = compute_psnr(mag_full, sim.img_gt)
                row[f"{m_name}_ssim"] = compute_ssim(mag_full, sim.img_gt)

                fold_risks_static = []
                fold_risks_motion_est = []
                zero_shifts = {int(s): 0.0 for s in sim.true_shifts}
                for t_mask, v_mask, k_t, k_t_mc, est_shifts in fold_mc_cache:
                    k_in_t = k_t_mc if use_mc else k_t
                    x_t = sigpy_recon(k_in_t, t_mask, base_m, **m_kwargs)
                    fold_risks_static.append(
                        compute_whitened_holdout_risk(
                            x_t, sim.kspace_measured, v_mask, sim.shot_ids, zero_shifts, diag["sigma_c_hat"]
                        )
                    )
                    fold_risks_motion_est.append(
                        compute_whitened_holdout_risk(
                            x_t, sim.kspace_measured, v_mask, sim.shot_ids, est_shifts, diag["sigma_c_hat"]
                        )
                    )

                row[f"{m_name}_risk_static"] = float(np.mean(fold_risks_static))
                row[f"{m_name}_risk_motion_est"] = float(np.mean(fold_risks_motion_est))

            records.append(row)
            print(
                f"[{fid} s={s_idx} | shiftMAE={shift_mae:.2f}px] "
                f"ZF(SSIM={row['zf_ssim']:.3f}, R={row['zf_risk_motion_est']:.2f}) | "
                f"L1(SSIM={row['l1_wavelet_ssim']:.3f}, R={row['l1_wavelet_risk_motion_est']:.2f}) | "
                f"MC-L1(SSIM={row['mc_l1_wavelet_ssim']:.3f}, R={row['mc_l1_wavelet_risk_motion_est']:.2f})"
            )

    df_res = pd.DataFrame(records)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(args.out_csv, index=False)
    print("\n=== 平均汇总 ===")
    summary_cols = [
        c
        for c in df_res.columns
        if c in ("sigma_c_true", "sigma_c_hat", "shift_mae_px")
        or c.endswith(("_psnr", "_ssim", "_risk_static", "_risk_motion_est"))
    ]
    print(df_res[summary_cols].mean().round(4))
    print(f"\n结果已保存至: {args.out_csv}")


if __name__ == "__main__":
    main()