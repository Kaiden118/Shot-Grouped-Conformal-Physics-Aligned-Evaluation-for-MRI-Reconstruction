#!/usr/bin/env python3
"""
R1 Main Experiment: Ground-Truth-Free Failure Ranking & Risk-Coverage Evaluation
on Fixed Strong MRI Reconstructors (MoCo-VarNet, Motion-Augmented VarNet, MoCo-MoDL, Official VarNet).

Covers all methodological checks & baselines:
  - Intrinsic per-model risk scores (no cross-candidate top-1 proxy leakage)
  - Independent motion-robust solvers (`motion_varnet` with zero shared pose code, `moco_modl`)
  - Adaptive Wiener SNR weight (`ours_wiener`) with no hardcoded spatial crop vs legacy `w_mid` (`ours`)
  - Fast pose-reuse holdout (`ours_fast_reuse`) + wall-clock runtime profiling (s/slice)
  - Image-domain NR baselines (`img_grad_entropy`, `img_neg_tenengrad`) & 4-fold image disagreement (`infold_img_std`)
  - C013: Exact isolation of shot grouping via `random_aligned_mid` & `random_aligned_wiener`
  - C009: Native VarNet k_pred vs common ESPIRiT re-encoded k-space
  - C014: Consistency between in-fold (3-shot) and full-data (4-shot) quality
  - C003: Readout-split pose (`ours_ro_split`) & FISTA-TV pose (`ours_fista_pose`)
  - C011: Official fastMRI `reconstruction_rss` ground-truth SSIM cross-check (`*_ssim_rss`)
  - C006: Original 6 regimes + 2 mismatched motion regimes (`mismatch_2d_rot`, `mismatch_acs_motion`)
  - C001 / C008: Volume-clustered Bootstrap 95% CIs & disjoint-volume Conformal Risk Control (CRC)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastmri.models import VarNet

from exp_plan_a_core import (
    center_crop,
    cg_sense_gpu,
    compute_espirit_mps,
    compute_psnr,
    compute_ssim,
    estimate_mc_noise_sigma,
    eval_lesion_rois,
    fft2c_t,
    fista_tv_mc_gpu,
    ifft2c_t,
    pick_lesion_slice_and_boxes,
)
from exp_plan_a_full import estimate_shifts_tv_anchored, simulate_scan_etl
from exp_scope_final import ALL_REGIMES, midband_snr_weight
from train_unrolled_mc import UnrolledMoDL
from train_varnet_mc import varnet_forward_complex


MISMATCH_REGIMES = [
    {"name": "mismatch_2d_rot", "accel": 4.0, "mode": "random", "motion_std": 4.5, "corrupt_frac": 0.50, "noise_rel": 0.0, "etl": 3},
    {"name": "mismatch_acs_motion", "accel": 4.0, "mode": "random", "motion_std": 4.5, "corrupt_frac": 0.50, "noise_rel": 0.0, "etl": 3},
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def adaptive_wiener_weight(k_t: torch.Tensor, mask_t: torch.Tensor, sigma_c: float) -> torch.Tensor:
    """Pure data-driven Wiener SNR weight over acquired k-space support without hardcoded spatial boxes."""
    pow_2d = torch.mean(torch.abs(k_t) ** 2, dim=0, keepdim=True).unsqueeze(0)
    sm_pow = F.avg_pool2d(pow_2d, 7, 1, 3).squeeze() / (F.avg_pool2d(mask_t[None, None], 7, 1, 3).squeeze() + 1e-6)
    noise_pow = max(1e-16, sigma_c ** 2)
    snr = torch.clamp((sm_pow - noise_pow) / noise_pow, min=0.0)
    w_snr = torch.sqrt(snr / (snr + 1.5))
    sup_1d = (torch.sum(torch.abs(k_t), dim=(0, 1)) > 1e-12).to(torch.float32)
    return (torch.clamp(w_snr, min=0.05) * sup_1d[None, :]).to(torch.float32)


def compute_image_nr_metrics(p320: np.ndarray) -> Tuple[float, float]:
    """Return (normalized gradient entropy, negative normalized Tenengrad sharpness)."""
    gx = np.diff(p320, axis=1, prepend=p320[:, :1])
    gy = np.diff(p320, axis=0, prepend=p320[:1, :])
    g = np.sqrt(gx ** 2 + gy ** 2)
    p = g.ravel().astype(np.float64)
    p_sum = float(np.sum(p)) + 1e-12
    probs = p / p_sum
    nz = probs > 1e-15
    grad_entropy = float(-np.sum(probs[nz] * np.log(probs[nz])) / np.log(float(len(p))))
    neg_tenengrad = float(-np.mean(g ** 2) / (np.mean(p320 ** 2) + 1e-12))
    return grad_entropy, neg_tenengrad


def run_solver_r1(
    name: str,
    k_in: torch.Tensor,
    mask_in: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    varnet: VarNet,
    motion_varnet: Optional[VarNet],
    modl: Optional[UnrolledMoDL],
    cache: Optional[Dict] = None,
    precomputed_shifts: Optional[Dict[int, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run deployed reconstructor and return (coil_combined_img, kspace_pred)."""
    w = k_in.shape[-1]
    m1d = (mask_in[0] > 0.5).view(1, 1, 1, w, 1)

    if name == "official_varnet":
        k_pred, x_comb = varnet_forward_complex(varnet, k_in.unsqueeze(0), m1d)
        return x_comb.squeeze(0), k_pred.squeeze(0)

    if name == "motion_varnet":
        if motion_varnet is None:
            raise ValueError("motion_varnet requested but checkpoint not loaded.")
        k_pred, x_comb = varnet_forward_complex(motion_varnet, k_in.unsqueeze(0), m1d)
        return x_comb.squeeze(0), k_pred.squeeze(0)

    if name in ("moco_varnet", "moco_modl"):
        if precomputed_shifts is not None:
            _, h, _ = k_in.shape
            fe = torch.linspace(-0.5, 0.5, h, device=k_in.device, dtype=torch.float32)
            k_corr = k_in.clone()
            t1d = (mask_in[0] > 0.5).cpu().numpy()
            for sid, shift_px in precomputed_shifts.items():
                if sid < 0 or abs(shift_px) <= 1e-6:
                    continue
                cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
                if len(cols) == 0:
                    continue
                ct = torch.as_tensor(cols, device=k_in.device, dtype=torch.long)
                k_corr[:, :, ct] *= torch.exp(+1j * 2.0 * np.pi * float(shift_px) * fe).to(torch.complex64)[None, :, None]
        elif cache is not None and "k_corr" in cache:
            k_corr = cache["k_corr"]
        else:
            k_corr, _ = estimate_shifts_tv_anchored(k_in, mask_in, mps, acs_1d, shot_ids)
            if cache is not None:
                cache["k_corr"] = k_corr

        if name == "moco_varnet":
            k_pred, x_comb = varnet_forward_complex(varnet, k_corr.unsqueeze(0), m1d)
            return x_comb.squeeze(0), k_pred.squeeze(0)
        if modl is None:
            raise ValueError("moco_modl requested but checkpoint not loaded.")
        xf = modl(k_corr.unsqueeze(0), mask_in.unsqueeze(0).unsqueeze(0), mps.unsqueeze(0)).squeeze(0).squeeze(0)
        return xf, fft2c_t(mps * xf.unsqueeze(0))

    raise ValueError(f"Unsupported model for R1: {name}")


def simulate_scan_r1(full_k_mc: np.ndarray, cfg: Dict, n_shots: int, seed: int, device: torch.device) -> Dict:
    """Simulate original regimes identically to exp_scope_final, plus mismatched 2D+rot and ACS-motion regimes."""
    name = cfg["name"]
    if name not in ("mismatch_2d_rot", "mismatch_acs_motion"):
        return simulate_scan_etl(full_k_mc, cfg, n_shots=n_shots, seed=seed)

    base = simulate_scan_etl(full_k_mc, {**cfg, "motion_std": 0.0, "noise_rel": 0.0}, n_shots=n_shots, seed=seed)
    mask_2d, acs_1d, shot_ids = base["mask_2d"], base["acs_1d"], base["shot_ids"]
    _, h, w = full_k_mc.shape
    rng = np.random.default_rng(seed + 313)
    fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    pe = np.linspace(-0.5, 0.5, w, dtype=np.float32)

    sids = [int(s) for s in range(n_shots) if np.any(shot_ids == s)]
    n_cor = max(1, int(round(len(sids) * cfg["corrupt_frac"])))
    cor_s = set(rng.choice(sids, size=min(n_cor, len(sids)), replace=False).tolist())
    km = full_k_mc.copy()

    if name == "mismatch_2d_rot":
        with torch.no_grad():
            x_mc = ifft2c_t(torch.from_numpy(full_k_mc).to(device))
            x_ri = torch.cat([x_mc.real, x_mc.imag], dim=0).unsqueeze(0)
            c = full_k_mc.shape[0]
            for s in cor_s:
                sx_px = float(rng.normal(0.0, cfg["motion_std"]))
                sy_px = float(rng.normal(0.0, 3.0))
                angle_deg = float(rng.uniform(-3.5, 3.5))
                rad = np.deg2rad(angle_deg)
                ca, sa = float(np.cos(rad)), float(np.sin(rad))
                theta = torch.tensor(
                    [[[ca, -sa * (h / w), 0.0], [sa * (w / h), ca, 0.0]]],
                    dtype=torch.float32,
                    device=device,
                )
                grid = F.affine_grid(theta, x_ri.size(), align_corners=False)
                rot_ri = F.grid_sample(x_ri, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                x_rot = torch.complex(rot_ri[:c], rot_ri[c:])
                k_rot = fft2c_t(x_rot).cpu().numpy()
                cols = np.where(shot_ids == s)[0]
                ramp_2d = (
                    np.exp(-1j * 2.0 * np.pi * sx_px * fe)[:, None]
                    * np.exp(-1j * 2.0 * np.pi * sy_px * pe[cols])[None, :]
                ).astype(np.complex64)
                km[:, :, cols] = k_rot[:, :, cols] * ramp_2d[None, :, :]
    else:
        for s in cor_s:
            sx_px = float(rng.normal(0.0, cfg["motion_std"]))
            cols = np.where(shot_ids == s)[0]
            km[:, :, cols] *= np.exp(-1j * 2.0 * np.pi * sx_px * fe)[None, :, None].astype(np.complex64)
        acs_cols = np.where(acs_1d)[0]
        if len(acs_cols) >= 4:
            moved_acs = acs_cols[len(acs_cols) // 2 :]
            s_acs = float(rng.normal(0.0, 3.0))
            km[:, :, moved_acs] *= np.exp(-1j * 2.0 * np.pi * s_acs * fe)[None, :, None].astype(np.complex64)

    return {
        "k_meas": (km * mask_2d[None]).astype(np.complex64),
        "mask_2d": mask_2d,
        "acs_1d": acs_1d,
        "shot_ids": shot_ids,
    }


def estimate_shifts_custom(
    k_t: torch.Tensor,
    mask_t: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    ro_slice: Optional[slice] = None,
    use_fista_ref: bool = False,
    search_range: float = 10.0,
    n_passes: int = 2,
) -> Dict[int, float]:
    """Shared-pose variant supporting readout-split (`ro_slice`) and FISTA-TV reference (`use_fista_ref`)."""
    _, h, _ = k_t.shape
    dev = k_t.device
    fe = torch.linspace(-0.5, 0.5, h, device=dev)
    shifts = torch.linspace(-search_range, search_range, 161, device=dev)
    ramps = torch.exp(+1j * 2.0 * np.pi * shifts[:, None] * fe[None, :]).to(torch.complex64)
    zidx = int(torch.argmin(torch.abs(shifts)).item())
    b0, b1 = h // 4, 3 * h // 4
    ro = slice(b0, b1) if ro_slice is None else ro_slice

    k_corr = k_t.clone()
    t1d = (mask_t[0] > 0.5).cpu().numpy()
    sids = sorted([int(s) for s in np.unique(shot_ids) if s >= 0])
    est = {s: 0.0 for s in sids}
    min_req = 0.040 if k_t.shape[0] <= 6 else 0.015
    max_drop = 0.0

    def solve_ref(k_in, m_in):
        if use_fista_ref:
            return fista_tv_mc_gpu(k_in, m_in, mps, lamda=3e-3, max_iter=15)
        return cg_sense_gpu(k_in, m_in, mps, lamda=0.05, max_iter=12)

    for p_i in range(n_passes):
        thr = (1.0 - min_req) if p_i == 0 else 0.995
        for sid in sids:
            cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
            if len(cols) == 0:
                continue
            ct = torch.as_tensor(cols, device=dev, dtype=torch.long)
            m_mg = mask_t.clone()
            m_mg[:, ct] = 0.0
            xref = solve_ref(k_corr * m_mg.unsqueeze(0), m_mg)
            kpred = fft2c_t(mps * xref.unsqueeze(0))[:, ro, ct]
            yobs = k_corr[:, ro, ct]
            errs = torch.sum(torch.abs(yobs.unsqueeze(0) * ramps[:, None, ro, None] - kpred.unsqueeze(0)) ** 2, dim=(1, 2, 3))
            bi = int(torch.argmin(errs).item())
            max_drop = max(max_drop, float(1.0 - errs[bi].item() / (errs[zidx].item() + 1e-12)))
            if errs[bi] < errs[zidx] * thr:
                est[sid] += float(shifts[bi].item())
                k_corr[:, :, ct] *= ramps[bi][None, :, None]

    if max_drop < min_req or max((abs(v) for v in est.values()), default=0.0) < 0.2:
        return {s: 0.0 for s in sids}

    non_cols = np.where(t1d & (~acs_1d))[0]
    ct_all = torch.as_tensor(non_cols, device=dev, dtype=torch.long)
    m_acs = torch.zeros_like(mask_t)
    m_acs[:, torch.as_tensor(np.where(acs_1d)[0], device=dev, dtype=torch.long)] = 1.0
    x_acs = solve_ref(k_t * m_acs.unsqueeze(0), m_acs)
    kpred_acs = fft2c_t(mps * x_acs.unsqueeze(0))[:, ro, ct_all]
    best_d, best_err = 0.0, 1e30
    for d in [0.0] + [-est[s] for s in sids]:
        kc_sub = k_corr[:, ro, ct_all]
        if abs(d) > 1e-3:
            kc_sub = kc_sub * torch.exp(+1j * 2.0 * np.pi * d * fe[ro])[None, :, None].to(torch.complex64)
        err_acs = float(torch.sum(torch.abs(kc_sub - kpred_acs) ** 2).item())
        if err_acs < best_err:
            best_err, best_d = err_acs, d
    if abs(best_d) > 1e-3:
        for s in sids:
            est[s] += best_d
    return est


def evaluate_r1_split(
    vol_ids: List[str],
    id_to_path: Dict[str, str],
    df_csv: pd.DataFrame,
    file_col: str,
    split_name: str,
    models_list: List[str],
    varnet: VarNet,
    motion_varnet: Optional[VarNet],
    modl: Optional[UnrolledMoDL],
    device: torch.device,
    seed_base: int,
    regimes: List[Dict],
    run_pose_ablations: bool = True,
) -> pd.DataFrame:
    rows = []
    n_shots = 4

    for v_idx, fid in enumerate(vol_ids):
        df_f = df_csv[df_csv[file_col].astype(str) == fid]
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
            seq_name = str(hf.attrs.get("acquisition", "unknown"))
            s_idx, bboxes = pick_lesion_slice_and_boxes(df_f, k_vol.shape[0])
            gt_rss = (
                center_crop(hf["reconstruction_rss"][s_idx].astype(np.float32), (320, 320))
                if "reconstruction_rss" in hf
                else None
            )
        full_k = k_vol[s_idx].astype(np.complex64)
        _, h, w = full_k.shape
        n_low = max(4, int(round(w * 0.08)))
        pad = (w - n_low + 1) // 2
        gt_acs = np.zeros(w, dtype=bool)
        gt_acs[pad : pad + n_low] = True
        mps_gt = compute_espirit_mps(full_k, gt_acs, device)
        with torch.no_grad():
            gt_sense = center_crop(
                torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(full_k).to(device)), dim=0)).cpu().numpy(),
                (320, 320),
            ).astype(np.float32)

        for r_idx, cfg in enumerate(regimes):
            sim = simulate_scan_r1(full_k, cfg, n_shots=n_shots, seed=seed_base + v_idx * 100 + r_idx, device=device)
            k_meas_np, mask_np, acs_1d, shot_ids = sim["k_meas"], sim["mask_2d"], sim["acs_1d"], sim["shot_ids"]
            mps_t = compute_espirit_mps(k_meas_np, acs_1d, device)
            sigma_c = estimate_mc_noise_sigma(k_meas_np, mask_np)
            k_t = torch.from_numpy(k_meas_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)
            norm_k = float(torch.sum(torch.abs(k_t) ** 2).item()) + 1e-12

            with torch.no_grad():
                _sync(device)
                t0 = time.perf_counter()
                _, shared_shifts = estimate_shifts_tv_anchored(k_t, mask_t, mps_t, acs_1d, shot_ids)
                _sync(device)
                t_pose = time.perf_counter() - t0
                w_mid = midband_snr_weight(k_t, mask_t, sigma_c)
                w_wie = adaptive_wiener_weight(k_t, mask_t, sigma_c)
                if run_pose_ablations:
                    b0, b1 = h // 4, 3 * h // 4
                    ro_shifts = estimate_shifts_custom(k_t, mask_t, mps_t, acs_1d, shot_ids, ro_slice=slice(b0, b1, 2), use_fista_ref=False)
                    fista_shifts = estimate_shifts_custom(k_t, mask_t, mps_t, acs_1d, shot_ids, ro_slice=None, use_fista_ref=True)
                else:
                    ro_shifts, fista_shifts = shared_shifts, shared_shifts

            shift_vals = [abs(float(v)) for v in shared_shifts.values()]
            row: Dict = {
                "split": split_name,
                "file": fid,
                "seq": seq_name,
                "slice": s_idx,
                "regime": cfg["name"],
                "noise_sigma": sigma_c,
                "max_est_shift": max(shift_vals, default=0.0),
                "mean_abs_shift": float(np.mean(shift_vals)) if shift_vals else 0.0,
                "runtime_pose_s": t_pose,
            }

            fc_cache = {}
            full_dc_nat, full_dc_esp, pose_fdc = {}, {}, {}
            acs_ct = torch.as_tensor(np.where(acs_1d)[0], device=device, dtype=torch.long)
            shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]
            full_imgs_320 = {}

            for mname in models_list:
                with torch.no_grad():
                    _sync(device)
                    tm0 = time.perf_counter()
                    xf, kf = run_solver_r1(mname, k_t, mask_t, mps_t, acs_1d, shot_ids, varnet, motion_varnet, modl, fc_cache)
                    _sync(device)
                    row[f"{mname}_runtime_full_s"] = time.perf_counter() - tm0

                    k_esp = fft2c_t(mps_t * xf.unsqueeze(0))
                    p320 = center_crop(torch.abs(xf).cpu().numpy(), (320, 320)).astype(np.float32)
                    full_imgs_320[mname] = p320
                    row[f"{mname}_ssim"] = compute_ssim(p320, gt_sense)
                    row[f"{mname}_ssim_rss"] = compute_ssim(p320, gt_rss) if gt_rss is not None else float("nan")
                    row[f"{mname}_psnr"] = compute_psnr(p320, gt_sense)
                    rp, rs = eval_lesion_rois(p320, gt_sense, bboxes)
                    row[f"{mname}_roi_psnr"], row[f"{mname}_roi_ssim"] = rp, rs
                    ge, nten = compute_image_nr_metrics(p320)
                    row[f"{mname}_img_grad_entropy"] = ge
                    row[f"{mname}_img_neg_tenengrad"] = nten

                    full_dc_nat[mname] = float(torch.sum(torch.abs(kf * mask_t.unsqueeze(0) - k_t) ** 2).item() / norm_k)
                    full_dc_esp[mname] = float(torch.sum(torch.abs(k_esp * mask_t.unsqueeze(0) - k_t) ** 2).item() / norm_k)

                    al_e = float(torch.sum(torch.abs((kf - k_t)[:, :, acs_ct]) ** 2).item())
                    for g, gc in enumerate(shot_folds):
                        if len(gc) == 0:
                            continue
                        ct = torch.as_tensor(gc, device=device, dtype=torch.long)
                        rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_coords).to(torch.complex64)[None, :, None]
                        al_e += float(torch.sum(torch.abs(kf[:, :, ct] * rg - k_t[:, :, ct]) ** 2).item())
                    pose_fdc[mname] = min(full_dc_nat[mname], al_e / norm_k)

                    row[f"{mname}_fulldc"] = full_dc_nat[mname]
                    row[f"{mname}_fulldc_esp"] = full_dc_esp[mname]
                    row[f"{mname}_pose_aligned_fulldc"] = pose_fdc[mname]

            # Random-holdout folds (raw + aligned+mid + aligned+wiener)
            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rand_folds = np.array_split(np.random.default_rng(seed_base + v_idx * 100 + r_idx + 777).permutation(non_acs_cols), n_shots)
            sc_rand_raw = {m: 0.0 for m in models_list}
            sc_rand_aligned_mid = {m: 0.0 for m in models_list}
            sc_rand_aligned_wie = {m: 0.0 for m in models_list}
            tot_r_raw, tot_r_mid, tot_r_wie = 1e-12, 1e-12, 1e-12

            for fc in rand_folds:
                if len(fc) == 0:
                    continue
                ct = torch.as_tensor(fc, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                yv = k_t[:, :, ct]
                wm = w_mid[:, ct]
                ww = w_wie[:, ct]
                f_shifts = torch.as_tensor([shared_shifts.get(int(shot_ids[int(c)]), 0.0) for c in fc], device=device, dtype=torch.float32)
                rg_rand = torch.exp(-1j * 2.0 * np.pi * fe_coords[:, None] * f_shifts[None, :]).to(torch.complex64).unsqueeze(0)
                tot_r_raw += float(torch.sum(torch.abs(yv) ** 2).item())
                tot_r_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                tot_r_wie += float(torch.sum((ww[None] ** 2) * (torch.abs(yv) ** 2)).item())
                cvc = {}
                for mname in models_list:
                    with torch.no_grad():
                        _, kf_cv = run_solver_r1(mname, k_tr, m_tr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, modl, cvc)
                        kp = kf_cv[:, :, ct]
                        diff_al = torch.abs(kp * rg_rand - yv) ** 2
                        sc_rand_raw[mname] += float(torch.sum(torch.abs(kp - yv) ** 2).item())
                        sc_rand_aligned_mid[mname] += float(torch.sum((wm[None] ** 2) * diff_al).item())
                        sc_rand_aligned_wie[mname] += float(torch.sum((ww[None] ** 2) * diff_al).item())

            # Shot-holdout folds
            sc_unalign = {m: 0.0 for m in models_list}
            sc_shot_align_now = {m: 0.0 for m in models_list}
            sc_ours = {m: 0.0 for m in models_list}
            sc_ours_wie = {m: 0.0 for m in models_list}
            sc_ours_esp = {m: 0.0 for m in models_list}
            sc_ours_ro_split = {m: 0.0 for m in models_list}
            sc_ours_fista_pose = {m: 0.0 for m in models_list}
            sc_ours_fast_reuse = {m: 0.0 for m in models_list}
            sc_shot_med = {m: [] for m in models_list}
            infold_ssims = {m: [] for m in models_list}
            infold_imgs = {m: [] for m in models_list}
            runtime_fold_s = {m: 0.0 for m in models_list}
            runtime_fast_s = {m: 0.0 for m in models_list}
            tot_s_raw, tot_s_mid, tot_s_wie, tot_s_odd_mid = 1e-12, 1e-12, 1e-12, 1e-12

            for g, gc in enumerate(shot_folds):
                if len(gc) == 0:
                    continue
                ct = torch.as_tensor(gc, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                yv = k_t[:, :, ct]
                wm = w_mid[:, ct]
                ww = w_wie[:, ct]
                wm_odd = w_mid[1::2, ct]
                yv_odd = yv[:, 1::2, :]
                rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_coords).to(torch.complex64)[None, :, None]
                rg_ro = torch.exp(-1j * 2.0 * np.pi * ro_shifts.get(g, 0.0) * fe_coords).to(torch.complex64)[None, :, None]
                rg_fi = torch.exp(-1j * 2.0 * np.pi * fista_shifts.get(g, 0.0) * fe_coords).to(torch.complex64)[None, :, None]

                e_yv_raw = float(torch.sum(torch.abs(yv) ** 2).item())
                tot_s_raw += e_yv_raw
                tot_s_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                tot_s_wie += float(torch.sum((ww[None] ** 2) * (torch.abs(yv) ** 2)).item())
                tot_s_odd_mid += float(torch.sum((wm_odd[None] ** 2) * (torch.abs(yv_odd) ** 2)).item())

                cvc = {}
                for mname in models_list:
                    with torch.no_grad():
                        _sync(device)
                        tf0 = time.perf_counter()
                        xcv, kf_cv = run_solver_r1(mname, k_tr, m_tr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, modl, cvc)
                        _sync(device)
                        runtime_fold_s[mname] += time.perf_counter() - tf0

                        p_cv = center_crop(torch.abs(xcv).cpu().numpy(), (320, 320)).astype(np.float32)
                        infold_imgs[mname].append(p_cv)
                        infold_ssims[mname].append(compute_ssim(p_cv, gt_sense))

                        kp_nat = kf_cv[:, :, ct]
                        kp_esp = fft2c_t(mps_t * xcv.unsqueeze(0))[:, :, ct]
                        diff_al = torch.abs(kp_nat * rg - yv) ** 2
                        e_unalign = float(torch.sum(torch.abs(kp_nat - yv) ** 2).item())
                        sc_unalign[mname] += e_unalign
                        sc_shot_med[mname].append(e_unalign / (e_yv_raw + 1e-12))
                        sc_shot_align_now[mname] += float(torch.sum(diff_al).item())
                        sc_ours[mname] += float(torch.sum((wm[None] ** 2) * diff_al).item())
                        sc_ours_wie[mname] += float(torch.sum((ww[None] ** 2) * diff_al).item())
                        sc_ours_esp[mname] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp_esp * rg - yv) ** 2)).item())
                        sc_ours_ro_split[mname] += float(torch.sum((wm_odd[None] ** 2) * (torch.abs((kp_nat * rg_ro)[:, 1::2, :] - yv_odd) ** 2)).item())
                        sc_ours_fista_pose[mname] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp_nat * rg_fi - yv) ** 2)).item())

                        # Fast pose-reuse for MoCo solvers (no repeated inner pose search)
                        if mname in ("moco_varnet", "moco_modl"):
                            _sync(device)
                            tfs0 = time.perf_counter()
                            _, kf_fast = run_solver_r1(
                                mname, k_tr, m_tr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, modl,
                                cache=None, precomputed_shifts=shared_shifts,
                            )
                            _sync(device)
                            runtime_fast_s[mname] += time.perf_counter() - tfs0
                            sc_ours_fast_reuse[mname] += float(torch.sum((ww[None] ** 2) * (torch.abs(kf_fast[:, :, ct] * rg - yv) ** 2)).item())
                        else:
                            runtime_fast_s[mname] = runtime_fold_s[mname]
                            sc_ours_fast_reuse[mname] = sc_ours_wie[mname]

            for mname in models_list:
                row[f"{mname}_random_holdout_raw"] = sc_rand_raw[mname] / tot_r_raw
                row[f"{mname}_random_aligned_mid"] = sc_rand_aligned_mid[mname] / tot_r_mid
                row[f"{mname}_random_aligned_wiener"] = sc_rand_aligned_wie[mname] / tot_r_wie
                row[f"{mname}_unaligned_shot"] = sc_unalign[mname] / tot_s_raw
                row[f"{mname}_shot_aligned_now"] = sc_shot_align_now[mname] / tot_s_raw
                row[f"{mname}_shot_median"] = float(np.median(sc_shot_med[mname])) if sc_shot_med[mname] else 1e9
                row[f"{mname}_ours"] = sc_ours[mname] / tot_s_mid
                row[f"{mname}_ours_wiener"] = sc_ours_wie[mname] / tot_s_wie
                row[f"{mname}_ours_fast_reuse"] = sc_ours_fast_reuse[mname] / tot_s_wie
                row[f"{mname}_ours_esp"] = sc_ours_esp[mname] / tot_s_mid
                row[f"{mname}_ours_ro_split"] = sc_ours_ro_split[mname] / tot_s_odd_mid
                row[f"{mname}_ours_fista_pose"] = sc_ours_fista_pose[mname] / tot_s_mid
                row[f"{mname}_infold_mean_ssim"] = float(np.mean(infold_ssims[mname])) if infold_ssims[mname] else float("nan")
                row[f"{mname}_runtime_ours_s"] = t_pose + runtime_fold_s[mname]
                row[f"{mname}_runtime_fast_s"] = t_pose + runtime_fast_s[mname]

                if len(infold_imgs[mname]) >= 2:
                    stack = np.stack(infold_imgs[mname], axis=0)
                    rms_img = float(np.sqrt(np.mean(full_imgs_320[mname] ** 2))) + 1e-12
                    row[f"{mname}_infold_img_std"] = float(np.mean(np.std(stack, axis=0)) / rms_img)
                else:
                    row[f"{mname}_infold_img_std"] = float("nan")

            rows.append(row)

        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[{split_name}] 已完成 {v_idx + 1}/{len(vol_ids)}", flush=True)
    return pd.DataFrame(rows)


def _spearman_fail(scores: np.ndarray, ssim: np.ndarray) -> float:
    if len(scores) < 3 or np.std(scores) < 1e-15 or np.std(ssim) < 1e-15:
        return float("nan")
    rx = pd.Series(scores).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    ry = pd.Series(-ssim).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-15 else float("nan")


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    conc, disc = 0, 0
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        prod = dx * dy
        conc += int(np.sum(prod > 0))
        disc += int(np.sum(prod < 0))
    tot = conc + disc
    return float((conc - disc) / tot) if tot > 0 else float("nan")


def _rc_metrics(scores: np.ndarray, ssim: np.ndarray, fail_thr: float = 0.75) -> Dict[str, float]:
    order = np.argsort(scores, kind="mergesort")
    s_sorted = ssim[order]
    n = len(s_sorted)
    fails = (s_sorted < fail_thr).astype(np.float64)
    losses = 1.0 - s_sorted
    cum_fail = np.cumsum(fails) / np.arange(1, n + 1, dtype=np.float64)
    cum_loss = np.cumsum(losses) / np.arange(1, n + 1, dtype=np.float64)
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    aurc = float(trap(cum_fail, covs))
    aurc_loss = float(trap(cum_loss, covs))
    out = {"aurc": aurc, "aurc_loss": aurc_loss}
    for c in (0.90, 0.80, 0.70):
        k = max(1, min(n, int(round(c * n))))
        pct = int(round(c * 100))
        out[f"fail_{pct}"] = float(cum_fail[k - 1] * 100.0)
        out[f"ssim_{pct}"] = float(np.mean(s_sorted[:k]))
    return out


def _clustered_aurc_ci(df: pd.DataFrame, sa: np.ndarray, sb: np.ndarray, ssim: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    clusters = df["file"].astype(str).unique()
    pos_map = {idx: pos for pos, idx in enumerate(df.index)}
    pos_by_c = [np.array([pos_map[i] for i in df.index[df["file"].astype(str) == c]], dtype=int) for c in clusters]
    n_c = len(clusters)
    pt = _rc_metrics(sa, ssim)["aurc"] - _rc_metrics(sb, ssim)["aurc"]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([pos_by_c[p] for p in rng.integers(0, n_c, size=n_c)])
        boots[b] = _rc_metrics(sa[idx], ssim[idx])["aurc"] - _rc_metrics(sb[idx], ssim[idx])["aurc"]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _evaluate_crc_splits(df: pd.DataFrame, score_col: str, ssim_col: str, alphas=(0.15, 0.12), n_splits: int = 200, seed: int = 42) -> None:
    vols = df["file"].astype(str).unique()
    n_v = len(vols)
    if n_v < 10:
        return
    rng = np.random.default_rng(seed)
    n_cal = n_v // 2
    print(f"\n  [Volume-Clustered CRC | {n_splits} random disjoint {n_cal}/{n_v - n_cal} volume splits | {score_col}]")
    for alpha in alphas:
        covs, joint_fails, cond_fails = [], [], []
        for _ in range(n_splits):
            perm = rng.permutation(vols)
            cal_v, te_v = set(perm[:n_cal]), set(perm[n_cal:])
            cal_df = df[df["file"].astype(str).isin(cal_v)]
            te_df = df[df["file"].astype(str).isin(te_v)]
            cand_taus = np.sort(np.unique(cal_df[score_col].to_numpy()))
            cal_groups = [g for _, g in cal_df.groupby("file")]
            chosen_tau = float("-inf")
            for tau in cand_taus:
                v_losses = [float(((g[ssim_col] < 0.75) & (g[score_col] <= tau)).mean()) for g in cal_groups]
                crc_ub = (n_cal * float(np.mean(v_losses)) + 1.0) / (n_cal + 1.0)
                if crc_ub <= alpha:
                    chosen_tau = float(tau)
                else:
                    break
            acc = te_df[te_df[score_col] <= chosen_tau]
            covs.append(len(acc) / len(te_df))
            joint_fails.append(float(((te_df[ssim_col] < 0.75) & (te_df[score_col] <= chosen_tau)).mean()))
            if len(acc) > 0:
                cond_fails.append(float((acc[ssim_col] < 0.75).mean()))
        print(
            f"    target joint-fail <= {alpha:.2f} | mean_Cov={np.mean(covs)*100:5.1f}% | "
            f"achieved joint-fail={np.mean(joint_fails)*100:5.1f}% (p95={np.percentile(joint_fails, 95)*100:5.1f}%) | "
            f"cond-fail(acc)={np.mean(cond_fails)*100:5.1f}%"
        )


def _evaluate_disjoint_crc(df_cal: pd.DataFrame, df_te: pd.DataFrame, score_col: str, ssim_col: str, alphas=(0.15, 0.12)) -> None:
    cal_groups = [g for _, g in df_cal.groupby("file")]
    n_cal = len(cal_groups)
    if n_cal < 5 or df_te.empty:
        return
    cand_taus = np.sort(np.unique(df_cal[score_col].to_numpy()))
    print(f"\n  [Disjoint-Volume CRC | calib vols={n_cal} -> test vols={df_te['file'].nunique()} | {score_col}]")
    for alpha in alphas:
        chosen_tau = float("-inf")
        for tau in cand_taus:
            v_losses = [float(((g[ssim_col] < 0.75) & (g[score_col] <= tau)).mean()) for g in cal_groups]
            crc_ub = (n_cal * float(np.mean(v_losses)) + 1.0) / (n_cal + 1.0)
            if crc_ub <= alpha:
                chosen_tau = float(tau)
            else:
                break
        acc = df_te[df_te[score_col] <= chosen_tau]
        cov = len(acc) / len(df_te)
        jf = float(((df_te[ssim_col] < 0.75) & (df_te[score_col] <= chosen_tau)).mean())
        cf = float((acc[ssim_col] < 0.75).mean()) if len(acc) > 0 else float("nan")
        print(
            f"    target joint-fail <= {alpha:.2f} | tau={chosen_tau:.4f} | Cov={cov*100:5.1f}% ({len(acc)}/{len(df_te)}) | "
            f"achieved joint-fail={jf*100:5.1f}% | cond-fail(acc)={cf*100:5.1f}%"
        )


def analyze_r1_csv(df_all: pd.DataFrame, models_list: List[str], split_name: str = "test") -> None:
    df_split = df_all[df_all["split"] == split_name].copy().reset_index(drop=True)
    orig_names = {c["name"] for c in ALL_REGIMES}
    subsets = [("ORIGINAL-6", df_split[df_split["regime"].isin(orig_names)].copy().reset_index(drop=True))]
    mis_df = df_split[~df_split["regime"].isin(orig_names)].copy().reset_index(drop=True)
    if not mis_df.empty:
        subsets.append(("MISMATCH-2", mis_df))
        subsets.append(("ALL-REGIMES", df_split))

    scorer_suffixes = [
        ("Ours (Adaptive Wiener)", "ours_wiener"),
        ("Ours (Fast Pose-Reuse + Wiener)", "ours_fast_reuse"),
        ("Ours (Legacy MidBand Box)", "ours"),
        ("Ours (ESPIRiT forward, C009)", "ours_esp"),
        ("Ours (RO-split pose, C003)", "ours_ro_split"),
        ("Ours (FISTA pose, C003)", "ours_fista_pose"),
        ("Shot + Shared-theta (NoW)", "shot_aligned_now"),
        ("Unaligned-Shot-Holdout", "unaligned_shot"),
        ("Shot-Median (EventMC-style)", "shot_median"),
        ("Random + Shared-theta + Wiener", "random_aligned_wiener"),
        ("Random + Shared-theta + MidBand", "random_aligned_mid"),
        ("Random-Holdout (Raw)", "random_holdout_raw"),
        ("Pose-Aligned Full-DC", "pose_aligned_fulldc"),
        ("Full-DC (Native)", "fulldc"),
        ("Full-DC (ESPIRiT, C009)", "fulldc_esp"),
        ("Image NR: 4-Fold Img Std", "infold_img_std"),
        ("Image NR: Grad Entropy", "img_grad_entropy"),
        ("Image NR: Neg Tenengrad", "img_neg_tenengrad"),
    ]
    global_baselines = [
        ("Baseline: Max-Est-Shift", "max_est_shift"),
        ("Baseline: Mean-Abs-Shift", "mean_abs_shift"),
        ("Baseline: Noise-Sigma", "noise_sigma"),
    ]

    for sub_label, df in subsets:
        if df.empty:
            continue
        regimes = list(df["regime"].unique())
        print(f"\n==================== [{split_name.upper()} | {sub_label}] (n={len(df)}, vols={df['file'].nunique()}) ====================")
        if "runtime_pose_s" in df.columns:
            print(f"  Avg shared-pose time: {df['runtime_pose_s'].mean():.3f} s/slice")
        for mname in models_list:
            ssim_col = f"{mname}_ssim"
            if ssim_col not in df.columns:
                continue
            target = df[ssim_col].to_numpy()
            base_fail = float((target < 0.75).mean() * 100.0)
            rt_str = ""
            if f"{mname}_runtime_full_s" in df.columns and f"{mname}_runtime_ours_s" in df.columns:
                rt_str = (
                    f" | runtime: full={df[f'{mname}_runtime_full_s'].mean():.3f}s, "
                    f"ours={df[f'{mname}_runtime_ours_s'].mean():.3f}s, fast={df[f'{mname}_runtime_fast_s'].mean():.3f}s"
                )
            print(f"\n--- Fixed Model: {mname} | SSIM={target.mean():.4f} | Base Fail(<0.75)={base_fail:.1f}%{rt_str} ---")
            if f"{mname}_infold_mean_ssim" in df.columns:
                infold = df[f"{mname}_infold_mean_ssim"].to_numpy()
                print(f"  [C014] In-fold (3-shot) vs Full-data (4-shot): Spearman={_spearman_fail(-infold, target):+.3f}, Kendall_tau={_kendall_tau(infold, target):+.3f}")

            print(f"  {'Risk Scorer':38s} | {'FailAURC':8s} | {'LossAURC':8s} | {'Fail@70':7s} | {'SSIM@70':7s} | {'PoolRho':7s} | {'RegRho':7s}")
            cache = {}
            all_cols = [(lbl, f"{mname}_{sfx}") for lbl, sfx in scorer_suffixes if f"{mname}_{sfx}" in df.columns] + [
                (lbl, col) for lbl, col in global_baselines if col in df.columns
            ]
            for lbl, col in all_cols:
                sc = df[col].to_numpy()
                if np.all(np.isnan(sc)):
                    continue
                rc = _rc_metrics(sc, target, 0.75)
                prho = _spearman_fail(sc, target)
                rrhos = [_spearman_fail(sc[df["regime"] == r], target[df["regime"] == r]) for r in regimes]
                mrho = float(np.nanmean(rrhos))
                cache[col] = (lbl, sc, rc)
                print(
                    f"  {lbl:38s} | {rc['aurc']:8.4f} | {rc['aurc_loss']:8.4f} | {rc['fail_70']:6.1f}% | "
                    f"{rc['ssim_70']:7.4f} | {prho:+7.3f} | {mrho:+7.3f}"
                )

            anchor_col = f"{mname}_ours_wiener" if f"{mname}_ours_wiener" in cache else f"{mname}_ours"
            if anchor_col in cache and df["file"].nunique() >= 5:
                print(f"\n  Volume-Clustered Bootstrap 95% CI (AURC({cache[anchor_col][0]}) - AURC(Baseline); <0 better):")
                sa = cache[anchor_col][1]
                for col, (lbl, sb, _) in cache.items():
                    if col == anchor_col:
                        continue
                    pt, lo, hi = _clustered_aurc_ci(df, sa, sb, target, n_boot=1000, seed=42)
                    print(f"    vs {lbl:38s}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")

            # Official reconstruction_rss cross-check (C011)
            rss_col = f"{mname}_ssim_rss"
            if rss_col in df.columns and df[rss_col].notna().all() and anchor_col in cache:
                rss_target = df[rss_col].to_numpy()
                rss_thr = float(np.median(rss_target))
                print(f"  [C011 RSS Cross-Check] mean_SSIM_RSS={rss_target.mean():.4f} (median={rss_thr:.4f}):")
                for col in [anchor_col, f"{mname}_ours", f"{mname}_shot_aligned_now", f"{mname}_random_aligned_wiener", f"{mname}_fulldc"]:
                    if col in cache:
                        rc_r = _rc_metrics(cache[col][1], rss_target, fail_thr=rss_thr)
                        rho_r = _spearman_fail(cache[col][1], rss_target)
                        print(f"    {cache[col][0]:36s} | LossAURC={rc_r['aurc_loss']:.4f} | MedFailAURC={rc_r['aurc']:.4f} | Rho={rho_r:+.3f}")

            if sub_label == "ORIGINAL-6" and anchor_col in df.columns:
                _evaluate_crc_splits(df, anchor_col, ssim_col)


def main() -> None:
    parser = argparse.ArgumentParser(description="R1 Failure Ranking & Risk-Coverage Evaluation.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--models", type=str, default="moco_varnet,motion_varnet,moco_modl,official_varnet")
    parser.add_argument("--varnet-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    parser.add_argument("--motion-varnet-ckpt", type=Path, default=Path("outputs/checkpoints/motion_varnet.pt"))
    parser.add_argument("--modl-ckpt", type=Path, default=Path("outputs/checkpoints/unrolled_modl.pt"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/r1_knee_failure_ranking.csv"))
    parser.add_argument("--eval-splits", type=str, default="test")
    parser.add_argument("--calib-split", type=str, default=None)
    parser.add_argument("--include-mismatch", action="store_true", default=True)
    parser.add_argument("--no-mismatch", action="store_false", dest="include_mismatch")
    parser.add_argument("--no-pose-ablations", action="store_false", dest="pose_ablations", default=True)
    parser.add_argument("--analyze-only", type=Path, default=None)
    args = parser.parse_args()

    models_list = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.analyze_only is not None:
        df_all = pd.read_csv(args.analyze_only)
        uniq = list(df_all["split"].unique())
        for sp in uniq:
            if sp != "probe_val" or len(uniq) == 1:
                analyze_r1_csv(df_all, models_list, split_name=sp)
        if args.calib_split and args.calib_split in uniq:
            orig_names = {c["name"] for c in ALL_REGIMES}
            df_cal = df_all[(df_all["split"] == args.calib_split) & (df_all["regime"].isin(orig_names))]
            for te_sp in [s for s in uniq if s not in ("probe_val", args.calib_split)]:
                df_te = df_all[(df_all["split"] == te_sp) & (df_all["regime"].isin(orig_names))]
                for mname in models_list:
                    col = f"{mname}_ours_wiener" if f"{mname}_ours_wiener" in df_cal.columns else f"{mname}_ours"
                    if col in df_cal.columns:
                        _evaluate_disjoint_crc(df_cal, df_te, col, f"{mname}_ssim")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    varnet.load_state_dict(torch.load(args.varnet_ckpt, map_location=dev, weights_only=True)["model"])
    varnet.eval()

    motion_varnet = None
    if "motion_varnet" in models_list:
        if args.motion_varnet_ckpt.exists():
            motion_varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
            motion_varnet.load_state_dict(torch.load(args.motion_varnet_ckpt, map_location=dev, weights_only=True)["model"])
            motion_varnet.eval()
        else:
            print(f"[Warning] {args.motion_varnet_ckpt} not found; dropping 'motion_varnet' from --models.")
            models_list = [m for m in models_list if m != "motion_varnet"]

    modl = None
    if "moco_modl" in models_list:
        if args.modl_ckpt.exists():
            modl = UnrolledMoDL(6, 5, 48).to(dev)
            modl.load_state_dict(torch.load(args.modl_ckpt, map_location=dev, weights_only=True)["model"])
            modl.eval()
        else:
            print(f"[Warning] {args.modl_ckpt} not found; dropping 'moco_modl' from --models.")
            models_list = [m for m in models_list if m != "moco_modl"]

    splits = json.load(open(args.splits, "r", encoding="utf-8"))
    df_csv = pd.read_csv(args.knee_csv)
    fcol = "file" if "file" in df_csv.columns else df_csv.columns[0]
    regimes = ALL_REGIMES + (MISMATCH_REGIMES if args.include_mismatch else [])

    dfs = []
    seed_map = {"probe_val": 1000, "test": 5000, "calib_only": 9000, "test_unseen": 13000}
    for idx, sp_name in enumerate([s.strip() for s in args.eval_splits.split(",") if s.strip()]):
        if sp_name not in splits:
            print(f"[Warning] Split '{sp_name}' not found in {args.splits}; skipping.")
            continue
        df_sp = evaluate_r1_split(
            splits[sp_name],
            splits["id_to_path"],
            df_csv,
            fcol,
            sp_name,
            models_list,
            varnet,
            motion_varnet,
            modl,
            dev,
            seed_map.get(sp_name, 20000 + idx * 4000),
            regimes,
            run_pose_ablations=args.pose_ablations,
        )
        dfs.append(df_sp)
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        part_path = args.out_csv.with_name(f"{args.out_csv.stem}_{sp_name}{args.out_csv.suffix}")
        df_sp.to_csv(part_path, index=False)
        print(f"已缓存分片结果: {part_path}", flush=True)

    df_all = pd.concat(dfs, ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(args.out_csv, index=False)
    print(f"\nR1 评测明细已保存: {args.out_csv}", flush=True)

    for sp_name in df_all["split"].unique():
        if sp_name != "probe_val" or len(df_all["split"].unique()) == 1:
            analyze_r1_csv(df_all, models_list, split_name=sp_name)
    if args.calib_split and args.calib_split in df_all["split"].unique():
        orig_names = {c["name"] for c in ALL_REGIMES}
        df_cal = df_all[(df_all["split"] == args.calib_split) & (df_all["regime"].isin(orig_names))]
        for te_sp in [s for s in df_all["split"].unique() if s not in ("probe_val", args.calib_split)]:
            df_te = df_all[(df_all["split"] == te_sp) & (df_all["regime"].isin(orig_names))]
            for mname in models_list:
                col = f"{mname}_ours_wiener" if f"{mname}_ours_wiener" in df_cal.columns else f"{mname}_ours"
                if col in df_cal.columns:
                    _evaluate_disjoint_crc(df_cal, df_te, col, f"{mname}_ssim")


if __name__ == "__main__":
    main()
