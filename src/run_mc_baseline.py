import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import sigpy as sp
import sigpy.mri as mr
import torch

from degradation_sim import (
    assign_shots,
    center_crop,
    compute_psnr,
    compute_ssim,
    make_1d_cartesian_mask,
    make_shot_grouped_holdout_folds,
)


def fft2c_t(img: torch.Tensor) -> torch.Tensor:
    """Centered 2D orthonormal FFT on last two dims (..., H, W)."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(img, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )


def ifft2c_t(kspace: torch.Tensor) -> torch.Tensor:
    """Centered 2D orthonormal IFFT on last two dims (..., H, W)."""
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )


def rss_from_kspace_np(kspace_mc: np.ndarray, crop_shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    img_c = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kspace_mc, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )
    rss = np.sqrt(np.sum(np.abs(img_c) ** 2, axis=0))
    return center_crop(rss, crop_shape).astype(np.float32)


def simulate_mc_compound_scan(
    full_k_mc: np.ndarray,
    accel: float = 4.0,
    mask_mode: str = "random",
    shot_size: int = 80,
    motion_std_px: float = 3.0,
    corrupt_shot_frac: float = 0.5,
    noise_rel_std: float = 0.015,
    seed: int = 0,
):
    """Simulate multi-coil compound scan: identical shot-grouped motion across all coils + noise + 1D mask."""
    rng = np.random.default_rng(seed)
    c, h, w = full_k_mc.shape
    img_gt = rss_from_kspace_np(full_k_mc)
    mask_2d, acs_1d = make_1d_cartesian_mask((h, w), accel=accel, mode=mask_mode, seed=seed)
    shot_ids = assign_shots(w, acs_1d, shot_size=shot_size)

    fe_coords = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    unique_shots = [int(s) for s in np.unique(shot_ids) if s >= 0]
    n_corrupt = max(1, int(round(len(unique_shots) * corrupt_shot_frac))) if motion_std_px > 0 else 0
    corrupt_shots = (
        set(rng.choice(unique_shots, size=min(n_corrupt, len(unique_shots)), replace=False).tolist())
        if n_corrupt > 0
        else set()
    )

    k_motion = full_k_mc.copy()
    true_shifts: Dict[int, float] = {}
    for sid in unique_shots:
        shift_px = float(rng.normal(0.0, motion_std_px)) if sid in corrupt_shots else 0.0
        true_shifts[sid] = shift_px
        if shift_px != 0.0:
            ramp = np.exp(-1j * 2.0 * np.pi * shift_px * fe_coords).astype(np.complex64)
            cols = np.where(shot_ids == sid)[0]
            k_motion[:, :, cols] *= ramp[None, :, None]

    # 按全 kspace RMS 加复高斯白噪（各线圈独立）
    rms = float(np.sqrt(np.mean(np.abs(k_motion) ** 2))) + 1e-12
    sigma_c = noise_rel_std * rms
    sigma_ri = sigma_c / np.sqrt(2.0)
    noise = (rng.normal(0.0, sigma_ri, k_motion.shape) + 1j * rng.normal(0.0, sigma_ri, k_motion.shape)).astype(
        np.complex64
    )
    k_meas = ((k_motion + noise) * mask_2d[None, :, :]).astype(np.complex64)

    return {
        "k_meas": k_meas,
        "mask_2d": mask_2d,
        "acs_1d": acs_1d,
        "shot_ids": shot_ids,
        "img_gt": img_gt,
        "sigma_c_true": float(sigma_c),
        "true_shifts": true_shifts,
    }


def estimate_mc_noise_sigma_c(k_meas: np.ndarray, mask_2d: np.ndarray) -> float:
    """Pool sampled high-freq k-space corners across all coils to estimate complex noise std."""
    _, h, w = k_meas.shape
    ch, cw = max(8, h // 8), max(8, w // 8)
    cmask = np.zeros_like(mask_2d, dtype=bool)
    cmask[:ch, :cw] = True
    cmask[:ch, -cw:] = True
    cmask[-ch:, :cw] = True
    cmask[-ch:, -cw:] = True
    pts = k_meas[:, cmask & (mask_2d > 0.5)]
    if pts.size < 64:
        return 1e-6
    vals = np.concatenate([pts.real.ravel(), pts.imag.ravel()])
    mad = float(np.median(np.abs(vals - np.median(vals))))
    return float(max(1e-8, (mad / 0.67448975) * np.sqrt(2.0)))


def compute_espirit_mps(k_meas: np.ndarray, acs_1d: np.ndarray) -> np.ndarray:
    """Estimate smooth coil sensitivity maps strictly from static center ACS lines."""
    k_acs = np.zeros_like(k_meas)
    k_acs[:, :, acs_1d] = k_meas[:, :, acs_1d]
    mps = mr.app.EspiritCalib(
        k_acs, calib_width=int(np.sum(acs_1d)), thresh=0.02, kernel_width=6, crop=0.0, max_iter=50, device=sp.Device(-1), show_pbar=False
    ).run()
    # 单位化保证 sum_c |S_c|^2 == 1
    rss_mps = np.sqrt(np.sum(np.abs(mps) ** 2, axis=0, keepdims=True)) + 1e-12
    return (mps / rss_mps).astype(np.complex64)


def cg_sense_gpu(
    k_in: torch.Tensor,
    mask: torch.Tensor,
    mps: torch.Tensor,
    lamda: float = 1e-3,
    max_iter: int = 15,
) -> torch.Tensor:
    """Fast GPU Conjugate-Gradient SENSE: min 0.5*||P F S x - y||^2 + 0.5*lamda*||x||^2."""
    def fwd(x: torch.Tensor) -> torch.Tensor:
        return fft2c_t(mps * x.unsqueeze(0)) * mask.unsqueeze(0)

    def adj(y: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.conj(mps) * ifft2c_t(y * mask.unsqueeze(0)), dim=0)

    b = adj(k_in)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rsold = torch.real(torch.sum(torch.conj(r) * r))

    for _ in range(max_iter):
        Ap = adj(fwd(p)) + lamda * p
        alpha = rsold / (torch.real(torch.sum(torch.conj(p) * Ap)) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = torch.real(torch.sum(torch.conj(r) * r))
        if rsnew < 1e-12:
            break
        p = r + (rsnew / (rsold + 1e-12)) * p
        rsold = rsnew
    return x


def fista_tv_mc_gpu(
    k_in: torch.Tensor,
    mask: torch.Tensor,
    mps: torch.Tensor,
    lamda: float = 5e-4,
    max_iter: int = 25,
) -> torch.Tensor:
    """Fast GPU FISTA with smooth Huber-TV gradient regularization for multi-coil MRI."""
    scale = torch.max(torch.abs(torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=0))) + 1e-12
    k_n = k_in / scale

    def fwd(x: torch.Tensor) -> torch.Tensor:
        return fft2c_t(mps * x.unsqueeze(0)) * mask.unsqueeze(0)

    def adj(y: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.conj(mps) * ifft2c_t(y * mask.unsqueeze(0)), dim=0)

    def tv_grad(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dy = torch.zeros_like(x)
        dx[:, :-1] = x[:, 1:] - x[:, :-1]
        dy[:-1, :] = x[1:, :] - x[:-1, :]
        denom = torch.sqrt(torch.abs(dx) ** 2 + torch.abs(dy) ** 2 + eps ** 2)
        px = dx / denom
        py = dy / denom
        div_x = torch.zeros_like(x)
        div_y = torch.zeros_like(x)
        div_x[:, :-1] -= px[:, :-1]
        div_x[:, 1:] += px[:, :-1]
        div_y[:-1, :] -= py[:-1, :]
        div_y[1:, :] += py[:-1, :]
        return div_x + div_y

    x = cg_sense_gpu(k_n, mask, mps, lamda=1e-3, max_iter=8)
    z = x.clone()
    t = 1.0
    step_size = 0.8

    for _ in range(max_iter):
        grad_dc = adj(fwd(z) - k_n)
        grad_reg = lamda * tv_grad(z)
        x_next = z - step_size * (grad_dc + grad_reg)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next

    return x * scale


def estimate_and_correct_shot_shifts_mc_gpu(
    k_input: torch.Tensor,
    t_mask: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    search_range_px: float = 8.0,
    n_passes: int = 2,
) -> Tuple[torch.Tensor, Dict[int, float]]:
    """
    Leave-One-Shot-Out Multi-Coil Phase-0 Motion Estimation strictly on T:
    For each shot g, reconstruct reference x_{-g} via CG-SENSE on T \ {g},
    then align shot g's multi-coil k-space phase against F S x_{-g}.
    """
    _, h, _ = k_input.shape
    device = k_input.device
    fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)
    grid_shifts = torch.linspace(-search_range_px, search_range_px, 65, device=device, dtype=torch.float32)
    # 预测端乘 exp(-i 2pi s f) 匹配退化，故取反号对比或直接对观测乘 exp(+i 2pi s f) 校正
    ramps_corr = torch.exp(+1j * 2.0 * np.pi * grid_shifts[:, None] * fe_coords[None, :]).to(torch.complex64)
    zero_idx = int(torch.argmin(torch.abs(grid_shifts)).item())

    k_corr = k_input.clone()
    t_1d = t_mask[0] > 0.5
    unique_shots = [int(s) for s in np.unique(shot_ids) if s >= 0]
    total_shifts: Dict[int, float] = {sid: 0.0 for sid in unique_shots}

    for _ in range(n_passes):
        for sid in unique_shots:
            cols = np.where((shot_ids == sid) & t_1d.cpu().numpy() & (~acs_1d))[0]
            if len(cols) == 0:
                continue
            cols_t = torch.as_tensor(cols, device=device, dtype=torch.long)
            mask_minus_g = t_mask.clone()
            mask_minus_g[:, cols_t] = 0.0
            k_minus_g = k_corr * mask_minus_g.unsqueeze(0)

            x_ref = cg_sense_gpu(k_minus_g, mask_minus_g, mps, lamda=1e-2, max_iter=12)
            k_pred_g = fft2c_t(mps * x_ref.unsqueeze(0))[:, :, cols_t]  # (C, H, C_g)
            y_obs_g = k_corr[:, :, cols_t]  # (C, H, C_g)

            # 对观测 y_obs_g 乘校正相位 ramp_corr 与静态预测 k_pred_g 对齐
            y_shifted = y_obs_g.unsqueeze(0) * ramps_corr[:, None, :, None]  # (S, C, H, C_g)
            errs = torch.sum(torch.abs(y_shifted - k_pred_g.unsqueeze(0)) ** 2, dim=(1, 2, 3))
            best_idx = int(torch.argmin(errs).item())
            # 0.5% 迟滞门限：无明显改善则保持 0，防止静态噪声误触发
            if errs[best_idx] < errs[zero_idx] * 0.995:
                best_s = float(grid_shifts[best_idx].item())
                k_corr[:, :, cols_t] *= ramps_corr[best_idx][None, :, None]
                total_shifts[sid] += best_s

    return k_corr, total_shifts


def compute_mc_whitened_holdout_risk(
    x_cand: torch.Tensor,
    k_measured: torch.Tensor,
    v_mask: torch.Tensor,
    mps: torch.Tensor,
    shot_ids: np.ndarray,
    est_shifts: Dict[int, float],
    sigma_c_hat: float,
) -> float:
    _, h, _ = k_measured.shape
    device = k_measured.device
    fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)

    k_pred = fft2c_t(mps * x_cand.unsqueeze(0))
    v_cols = np.where((v_mask[0] > 0.5).cpu().numpy())[0]
    if len(v_cols) == 0:
        return float("nan")

    for col in v_cols:
        sid = int(shot_ids[col])
        s = est_shifts.get(sid, 0.0)
        if s != 0.0:
            ramp = torch.exp(-1j * 2.0 * np.pi * s * fe_coords).to(torch.complex64)
            k_pred[:, :, col] *= ramp[None, :]

    cols_t = torch.as_tensor(v_cols, device=device, dtype=torch.long)
    diff = k_pred[:, :, cols_t] - k_measured[:, :, cols_t]
    mse_v = float(torch.mean(torch.abs(diff) ** 2).item())
    return float(mse_v / (sigma_c_hat ** 2 + 1e-16))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--split-name", type=str, default="test", choices=["probe_train", "probe_val", "test"])
    parser.add_argument("--max-volumes", type=int, default=5)
    parser.add_argument("--slices-per-vol", type=int, default=2)
    parser.add_argument("--accel", type=float, default=4.0)
    parser.add_argument("--motion-std", type=float, default=3.0)
    parser.add_argument("--noise-rel", type=float, default=0.015)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/mc_baseline_results.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Multi-Coil Baseline on device: {device}")

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)

    vol_ids: List[str] = splits[args.split_name][: args.max_volumes]
    id_to_path: Dict[str, str] = splits["id_to_path"]

    methods = [
        ("zf", False),
        ("cg_sense", False),
        ("fista_tv", False),
        ("mc_cg_sense", True),
        ("mc_fista_tv", True),
    ]

    records = []
    for v_idx, fid in enumerate(vol_ids):
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
        num_slices = k_vol.shape[0]
        mid_indices = np.linspace(num_slices // 4, 3 * num_slices // 4, args.slices_per_vol, dtype=int)

        for s_idx in mid_indices:
            full_k_mc = k_vol[int(s_idx)].astype(np.complex64)
            sim = simulate_mc_compound_scan(
                full_k_mc,
                accel=args.accel,
                motion_std_px=args.motion_std,
                noise_rel_std=args.noise_rel,
                seed=v_idx * 100 + int(s_idx),
            )
            sigma_c_hat = estimate_mc_noise_sigma_c(sim["k_meas"], sim["mask_2d"])
            mps_np = compute_espirit_mps(sim["k_meas"], sim["acs_1d"])
            folds = make_shot_grouped_holdout_folds(
                sim["mask_2d"], sim["acs_1d"], sim["shot_ids"], n_folds=args.n_folds, seed=v_idx * 100 + int(s_idx)
            )

            k_t_full = torch.from_numpy(sim["k_meas"]).to(device)
            mask_full_t = torch.from_numpy(sim["mask_2d"]).to(device)
            mps_t = torch.from_numpy(mps_np).to(device)

            with torch.no_grad():
                k_full_mc, shifts_full = estimate_and_correct_shot_shifts_mc_gpu(
                    k_t_full, mask_full_t, mps_t, sim["acs_1d"], sim["shot_ids"]
                )
                shift_mae = float(np.mean([abs(shifts_full[s] - sim["true_shifts"][s]) for s in sim["true_shifts"]]))

                row: Dict[str, float] = {
                    "file": fid,
                    "slice": int(s_idx),
                    "sigma_c_true": sim["sigma_c_true"],
                    "sigma_c_hat": sigma_c_hat,
                    "shift_mae_px": shift_mae,
                }

                # 预计算每折输入 T 的运动校正结果
                fold_cache = []
                for t_mask_np, v_mask_np in folds:
                    t_mask_t = torch.from_numpy(t_mask_np).to(device)
                    v_mask_t = torch.from_numpy(v_mask_np).to(device)
                    k_t = k_t_full * t_mask_t.unsqueeze(0)
                    k_t_mc, est_shifts = estimate_and_correct_shot_shifts_mc_gpu(
                        k_t, t_mask_t, mps_t, sim["acs_1d"], sim["shot_ids"]
                    )
                    fold_cache.append((t_mask_t, v_mask_t, k_t, k_t_mc, est_shifts))

                zero_shifts = {int(s): 0.0 for s in sim["true_shifts"]}
                for m_name, use_mc in methods:
                    k_in = k_full_mc if use_mc else k_t_full
                    if m_name == "zf":
                        x_full = torch.sum(torch.conj(mps_t) * ifft2c_t(k_in), dim=0)
                    elif "cg_sense" in m_name:
                        x_full = cg_sense_gpu(k_in, mask_full_t, mps_t, lamda=1e-3, max_iter=15)
                    else:
                        x_full = fista_tv_mc_gpu(k_in, mask_full_t, mps_t, lamda=5e-4, max_iter=25)

                    # 与 multi-coil RSS 目标同一幅值尺度对比
                    mag_full = center_crop(np.abs(x_full.cpu().numpy()), sim["img_gt"].shape).astype(np.float32)
                    row[f"{m_name}_psnr"] = compute_psnr(mag_full, sim["img_gt"])
                    row[f"{m_name}_ssim"] = compute_ssim(mag_full, sim["img_gt"])

                    risks_static, risks_mc = [], []
                    for t_mask_t, v_mask_t, k_t, k_t_mc, est_shifts in fold_cache:
                        k_in_t = k_t_mc if use_mc else k_t
                        if m_name == "zf":
                            x_t = torch.sum(torch.conj(mps_t) * ifft2c_t(k_in_t), dim=0)
                        elif "cg_sense" in m_name:
                            x_t = cg_sense_gpu(k_in_t, t_mask_t, mps_t, lamda=1e-3, max_iter=15)
                        else:
                            x_t = fista_tv_mc_gpu(k_in_t, t_mask_t, mps_t, lamda=5e-4, max_iter=25)

                        risks_static.append(
                            compute_mc_whitened_holdout_risk(
                                x_t, k_t_full, v_mask_t, mps_t, sim["shot_ids"], zero_shifts, sigma_c_hat
                            )
                        )
                        risks_mc.append(
                            compute_mc_whitened_holdout_risk(
                                x_t, k_t_full, v_mask_t, mps_t, sim["shot_ids"], est_shifts, sigma_c_hat
                            )
                        )

                    row[f"{m_name}_risk_static"] = float(np.mean(risks_static))
                    row[f"{m_name}_risk_motion_est"] = float(np.mean(risks_mc))

            records.append(row)
            print(
                f"[{fid} s={s_idx} | shiftMAE={shift_mae:.2f}px] "
                f"ZF({row['zf_ssim']:.3f}, R={row['zf_risk_motion_est']:.2f}) | "
                f"SENSE({row['cg_sense_ssim']:.3f}, R={row['cg_sense_risk_motion_est']:.2f}) | "
                f"MC-SENSE({row['mc_cg_sense_ssim']:.3f}, R={row['mc_cg_sense_risk_motion_est']:.2f}) | "
                f"MC-TV({row['mc_fista_tv_ssim']:.3f}, R={row['mc_fista_tv_risk_motion_est']:.2f})"
            )

    df_res = pd.DataFrame(records)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(args.out_csv, index=False)
    print("\n=== 多线圈平均汇总 ===")
    cols = [
        c
        for c in df_res.columns
        if c in ("sigma_c_true", "sigma_c_hat", "shift_mae_px")
        or c.endswith(("_psnr", "_ssim", "_risk_static", "_risk_motion_est"))
    ]
    print(df_res[cols].mean().round(4))
    print(f"\n结果已保存至: {args.out_csv}")


if __name__ == "__main__":
    main()