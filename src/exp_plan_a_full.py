import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity as ssim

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
    make_mask_and_interleaved_shots,
    pick_lesion_slice_and_boxes,
    simulate_scan,
    build_well_conditioned_weight,
)
from train_unrolled_mc import UnrolledMoDL


CANDIDATES = [
    "zf_sense",
    "cg_sense_reg",
    "fista_tv_weak",
    "fista_tv_strong",
    "moco_tv_weak",
    "moco_tv_strong",
    "unrolled_modl",
]

REGIMES = [
    {"name": "static_clean", "accel": 4.0, "mode": "random", "motion_std": 0.0, "corrupt_frac": 0.0, "noise_rel": 0.0, "etl": 1},
    {"name": "sparse_motion", "accel": 4.0, "mode": "random", "motion_std": 4.5, "corrupt_frac": 0.50, "noise_rel": 0.0, "etl": 1},
    {"name": "segmented_motion", "accel": 4.0, "mode": "random", "motion_std": 5.0, "corrupt_frac": 0.50, "noise_rel": 0.0, "etl": 3},
    {"name": "jitter_motion", "accel": 4.0, "mode": "random", "motion_std": 4.5, "corrupt_frac": 1.00, "noise_rel": 0.0, "etl": 1},
    {"name": "severe_compound", "accel": 6.0, "mode": "random", "motion_std": 8.5, "corrupt_frac": 0.75, "noise_rel": 0.08, "etl": 3},
]


def simulate_scan_etl(full_k_mc, cfg, n_shots=4, seed=0):
    sim = simulate_scan(full_k_mc, cfg, n_shots=n_shots, seed=seed)
    etl = cfg.get("etl", 1)
    if etl <= 1:
        return sim
    # 重新按回波链长度 etl 分配连续采样线到同一 shot 并重新加运动+噪声
    rng = np.random.default_rng(seed + 13)
    _, h, w = full_k_mc.shape
    mask_2d, acs_1d = sim["mask_2d"], sim["acs_1d"]
    shot_ids = np.full(w, -1, dtype=np.int32)
    non_acs = np.where((mask_2d[0] > 0.5) & (~acs_1d))[0]
    for rank, col in enumerate(non_acs):
        shot_ids[col] = int((rank // etl) % n_shots)
    fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    sids = [int(s) for s in range(n_shots) if np.any(shot_ids == s)]
    n_cor = int(round(len(sids) * cfg["corrupt_frac"])) if cfg["motion_std"] > 0 else 0
    cor_s = set(rng.choice(sids, size=min(n_cor, len(sids)), replace=False).tolist()) if n_cor > 0 else set()
    km = full_k_mc.copy()
    true_s = {s: 0.0 for s in sids}
    for s in sids:
        if s in cor_s:
            sp_px = float(rng.normal(0.0, cfg["motion_std"]))
            true_s[s] = sp_px
            km[:, :, shot_ids == s] *= np.exp(-1j * 2.0 * np.pi * sp_px * fe)[None, :, None].astype(np.complex64)
    if cfg["noise_rel"] > 0:
        rms = float(np.sqrt(np.mean(np.abs(km) ** 2))) + 1e-12
        sig = (cfg["noise_rel"] * rms) / np.sqrt(2.0)
        km = km + (rng.normal(0.0, sig, km.shape) + 1j * rng.normal(0.0, sig, km.shape)).astype(np.complex64)
    sim["k_meas"] = (km * mask_2d[None]).astype(np.complex64)
    sim["shot_ids"] = shot_ids
    sim["true_shifts"] = true_s
    return sim


def img_tv_norm(x_abs: torch.Tensor, h0: int, w0: int) -> float:
    roi = x_abs[h0 : h0 + 320, w0 : w0 + 320]
    tv = torch.sum(torch.abs(roi[:, 1:] - roi[:, :-1])) + torch.sum(torch.abs(roi[1:, :] - roi[:-1, :]))
    return float(tv.item() / (torch.mean(roi).item() + 1e-12))


def estimate_shifts_tv_anchored(
    k_t: torch.Tensor,
    mask_t: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    search_range: float = 10.0,
    n_passes: int = 2,
) -> Tuple[torch.Tensor, Dict[int, float]]:
    _, h, w = k_t.shape
    dev = k_t.device
    fe = torch.linspace(-0.5, 0.5, h, device=dev)
    shifts = torch.linspace(-search_range, search_range, 161, device=dev)
    ramps = torch.exp(+1j * 2.0 * np.pi * shifts[:, None] * fe[None, :]).to(torch.complex64)
    zidx = int(torch.argmin(torch.abs(shifts)).item())
    b0, b1 = h // 4, 3 * h // 4
    h0, w0 = max(0, (h - 320) // 2), max(0, (w - 320) // 2)

    k_corr = k_t.clone()
    t1d = (mask_t[0] > 0.5).cpu().numpy()
    sids = sorted([int(s) for s in np.unique(shot_ids) if s >= 0])
    est = {s: 0.0 for s in sids}

    n_coils = k_t.shape[0]
    min_req = 0.040 if n_coils <= 6 else 0.015
    max_drop = 0.0
    for p_i in range(n_passes):
        thr = (1.0 - min_req) if p_i == 0 else 0.995
        for sid in sids:
            cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
            if len(cols) == 0:
                continue
            ct = torch.as_tensor(cols, device=dev, dtype=torch.long)
            m_mg = mask_t.clone()
            m_mg[:, ct] = 0.0
            xref = cg_sense_gpu(k_corr * m_mg.unsqueeze(0), m_mg, mps, lamda=0.05, max_iter=12)
            kpred = fft2c_t(mps * xref.unsqueeze(0))[:, b0:b1, ct]
            yobs = k_corr[:, b0:b1, ct]
            errs = torch.sum(
                torch.abs(yobs.unsqueeze(0) * ramps[:, None, b0:b1, None] - kpred.unsqueeze(0)) ** 2,
                dim=(1, 2, 3),
            )
            bi = int(torch.argmin(errs).item())
            drop = float(1.0 - errs[bi].item() / (errs[zidx].item() + 1e-12))
            max_drop = max(max_drop, drop)
            if errs[bi] < errs[zidx] * thr:
                est[sid] += float(shifts[bi].item())
                k_corr[:, :, ct] *= ramps[bi][None, :, None]

    # 若没有任何 shot 通过误差降幅阈值，则判定静止无需修正
    if max_drop < min_req or max((abs(v) for v in est.values()), default=0.0) < 0.2:
        return k_t.clone(), {s: 0.0 for s in sids}

    # 真 ACS 0位锚定：直接重建纯 acs_1d 的 0 位低频参考，选使非 ACS 采样线与 ACS 外推最一致的聚类偏移 d
    non_cols = np.where(t1d & (~acs_1d))[0]
    ct_all = torch.as_tensor(non_cols, device=dev, dtype=torch.long)
    m_acs = torch.zeros_like(mask_t)
    m_acs[:, torch.as_tensor(np.where(acs_1d)[0], device=dev, dtype=torch.long)] = 1.0
    x_acs = cg_sense_gpu(k_t * m_acs.unsqueeze(0), m_acs, mps, lamda=0.05, max_iter=12)
    kpred_acs = fft2c_t(mps * x_acs.unsqueeze(0))[:, b0:b1, ct_all]
    cand_deltas = [0.0] + [-est[s] for s in sids]
    best_d, best_err = 0.0, 1e30
    for d in cand_deltas:
        kc_sub = k_corr[:, b0:b1, ct_all]
        if abs(d) > 1e-3:
            kc_sub = kc_sub * torch.exp(+1j * 2.0 * np.pi * d * fe[b0:b1])[None, :, None].to(torch.complex64)
        err_acs = float(torch.sum(torch.abs(kc_sub - kpred_acs) ** 2).item())
        if err_acs < best_err:
            best_err, best_d = err_acs, d

    if abs(best_d) > 1e-3:
        k_corr[:, :, ct_all] *= torch.exp(+1j * 2.0 * np.pi * best_d * fe)[None, :, None].to(torch.complex64)
        for s in sids:
            est[s] += best_d
    return k_corr, est


def run_candidate_full(
    name: str,
    k_in: torch.Tensor,
    mask_in: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    modl_model: UnrolledMoDL,
    k_corr_cache: Dict[str, torch.Tensor] = None,
) -> torch.Tensor:
    if name == "zf_sense":
        return torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=0)
    if name == "cg_sense_reg":
        return cg_sense_gpu(k_in, mask_in, mps, lamda=0.05, max_iter=15)
    if name == "fista_tv_weak":
        return fista_tv_mc_gpu(k_in, mask_in, mps, lamda=3e-3, max_iter=25)
    if name == "fista_tv_strong":
        return fista_tv_mc_gpu(k_in, mask_in, mps, lamda=1.2e-2, max_iter=25)
    if name in ("moco_tv_weak", "moco_tv_strong"):
        if k_corr_cache is not None and "k_corr" in k_corr_cache:
            k_corr = k_corr_cache["k_corr"]
        else:
            k_corr, _ = estimate_shifts_tv_anchored(k_in, mask_in, mps, acs_1d, shot_ids)
            if k_corr_cache is not None:
                k_corr_cache["k_corr"] = k_corr
        lam = 3e-3 if name == "moco_tv_weak" else 1.2e-2
        return fista_tv_mc_gpu(k_corr, mask_in, mps, lamda=lam, max_iter=25)
    if name == "unrolled_modl":
        out = modl_model(k_in.unsqueeze(0), mask_in.unsqueeze(0).unsqueeze(0), mps.unsqueeze(0))
        return out.squeeze(0).squeeze(0)
    raise ValueError(f"Unknown candidate: {name}")


def evaluate_split(
    vol_ids: List[str],
    id_to_path: Dict[str, str],
    df_csv: pd.DataFrame,
    file_col: str,
    split_name: str,
    modl_model: UnrolledMoDL,
    device: torch.device,
    seed_base: int,
) -> pd.DataFrame:
    rows = []
    n_shots = 4

    for v_idx, fid in enumerate(vol_ids):
        df_f = df_csv[df_csv[file_col].astype(str) == fid]
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
            seq_name = str(hf.attrs.get("acquisition", "unknown"))
        s_idx, bboxes = pick_lesion_slice_and_boxes(df_f, k_vol.shape[0])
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

        for r_idx, cfg in enumerate(REGIMES):
            sim = simulate_scan_etl(full_k, cfg, n_shots=n_shots, seed=seed_base + v_idx * 100 + r_idx)
            k_meas_np, mask_np, acs_1d, shot_ids = sim["k_meas"], sim["mask_2d"], sim["acs_1d"], sim["shot_ids"]
            mps_t = compute_espirit_mps(k_meas_np, acs_1d, device)
            sigma_c = estimate_mc_noise_sigma(k_meas_np, mask_np)

            k_t = torch.from_numpy(k_meas_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)

            cand_imgs_t, cand_ssim, cand_psnr, cand_roi_psnr, cand_roi_ssim, full_dc_scores = {}, {}, {}, {}, {}, {}
            norm_k_t = float(torch.sum(torch.abs(k_t) ** 2).item()) + 1e-12

            fc_cache = {}
            for cname in CANDIDATES:
                with torch.no_grad():
                    x_full = run_candidate_full(cname, k_t, mask_t, mps_t, acs_1d, shot_ids, modl_model, fc_cache)
                    cand_imgs_t[cname] = x_full
                    pred_320 = center_crop(torch.abs(x_full).cpu().numpy(), (320, 320)).astype(np.float32)
                    cand_ssim[cname] = compute_ssim(pred_320, gt_sense)
                    cand_psnr[cname] = compute_psnr(pred_320, gt_sense)
                    rp, rs = eval_lesion_rois(pred_320, gt_sense, bboxes)
                    cand_roi_psnr[cname], cand_roi_ssim[cname] = rp, rs
                    res_full = fft2c_t(mps_t * x_full.unsqueeze(0)) * mask_t.unsqueeze(0) - k_t
                    full_dc_scores[cname] = float(torch.sum(torch.abs(res_full) ** 2).item() / norm_k_t)

            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rng_fold = np.random.default_rng(seed_base + v_idx * 100 + r_idx + 777)
            rand_folds = np.array_split(rng_fold.permutation(non_acs_cols), n_shots)
            shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]

            with torch.no_grad():
                _, shared_shifts = estimate_shifts_tv_anchored(k_t, mask_t, mps_t, acs_1d, shot_ids)
                w_spec = build_well_conditioned_weight(k_t, sigma_c)

            rand_scores = {c: 0.0 for c in CANDIDATES}
            unaligned_shot_scores = {c: 0.0 for c in CANDIDATES}
            ours_scores = {c: 0.0 for c in CANDIDATES}

            tot_rand = 1e-12
            for f_cols in rand_folds:
                if len(f_cols) == 0:
                    continue
                cols_t = torch.as_tensor(f_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, cols_t] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                y_val = k_t[:, :, cols_t]
                tot_rand += float(torch.sum(torch.abs(y_val) ** 2).item())
                cv_cache = {}
                for cname in CANDIDATES:
                    with torch.no_grad():
                        x_cv = run_candidate_full(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, cv_cache)
                        k_pred_val = fft2c_t(mps_t * x_cv.unsqueeze(0))[:, :, cols_t]
                        rand_scores[cname] += float(torch.sum(torch.abs(k_pred_val - y_val) ** 2).item())

            tot_shot_raw, tot_shot_w = 1e-12, 1e-12
            for g, g_cols in enumerate(shot_folds):
                if len(g_cols) == 0:
                    continue
                cols_t = torch.as_tensor(g_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, cols_t] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                y_val = k_t[:, :, cols_t]
                w_val = w_spec[:, cols_t]
                tot_shot_raw += float(torch.sum(torch.abs(y_val) ** 2).item())
                tot_shot_w += float(torch.sum((w_val[None, :, :] ** 2) * (torch.abs(y_val) ** 2)).item())

                s_g = shared_shifts.get(g, 0.0)
                ramp_g = torch.exp(-1j * 2.0 * np.pi * s_g * fe_coords).to(torch.complex64)[None, :, None]
                cv_cache = {}
                for cname in CANDIDATES:
                    with torch.no_grad():
                        x_cv = run_candidate_full(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, cv_cache)
                        k_pred_g = fft2c_t(mps_t * x_cv.unsqueeze(0))[:, :, cols_t]
                        unaligned_shot_scores[cname] += float(torch.sum(torch.abs(k_pred_g - y_val) ** 2).item())
                        k_pred_aligned = k_pred_g * ramp_g
                        ours_scores[cname] += float(torch.sum((w_val[None, :, :] ** 2) * (torch.abs(k_pred_aligned - y_val) ** 2)).item())

            for cname in CANDIDATES:
                rand_scores[cname] /= tot_rand
                unaligned_shot_scores[cname] /= tot_shot_raw
                ours_scores[cname] /= tot_shot_w

            oracle_best = max(CANDIDATES, key=lambda c: cand_ssim[c])
            sel_fulldc = min(CANDIDATES, key=lambda c: full_dc_scores[c])
            sel_rand = min(CANDIDATES, key=lambda c: rand_scores[c])
            sel_unalign = min(CANDIDATES, key=lambda c: unaligned_shot_scores[c])
            ours_sorted = sorted(CANDIDATES, key=lambda c: ours_scores[c])
            sel_ours, sel_ours_2 = ours_sorted[0], ours_sorted[1]

            with torch.no_grad():
                diff_img = cand_imgs_t[sel_ours] - cand_imgs_t[sel_ours_2]
                diff_k = fft2c_t(mps_t * diff_img.unsqueeze(0))
                obs_w = (mask_t * (w_spec ** 2))[None, :, :]
                diff_tot = float(torch.sum(torch.abs(diff_k) ** 2).item()) + 1e-12
                diff_obs = float(torch.sum(obs_w * (torch.abs(diff_k) ** 2)).item())
                unobs_frac = max(0.0, 1.0 - diff_obs / diff_tot)
                uncertainty_score = float(ours_scores[sel_ours] + 0.15 * unobs_frac)

            row = {
                "split": split_name,
                "file": fid,
                "seq": seq_name,
                "slice": s_idx,
                "regime": cfg["name"],
                "oracle_cand": oracle_best,
                "oracle_ssim": cand_ssim[oracle_best],
                "oracle_psnr": cand_psnr[oracle_best],
                "oracle_roi_ssim": cand_roi_ssim[oracle_best],
                "oracle_roi_psnr": cand_roi_psnr[oracle_best],
                "ours_risk": ours_scores[sel_ours],
                "unobs_frac": unobs_frac,
                "uncertainty_score": uncertainty_score,
            }
            for tag, chosen in [
                ("fixed_modl", "unrolled_modl"),
                ("fixed_tv_weak", "fista_tv_weak"),
                ("fixed_moco_weak", "moco_tv_weak"),
                ("fulldc", sel_fulldc),
                ("random_holdout", sel_rand),
                ("unaligned_shot", sel_unalign),
                ("ours", sel_ours),
            ]:
                row[f"{tag}_cand"] = chosen
                row[f"{tag}_ssim"] = cand_ssim[chosen]
                row[f"{tag}_psnr"] = cand_psnr[chosen]
                row[f"{tag}_roi_ssim"] = cand_roi_ssim[chosen]
                row[f"{tag}_roi_psnr"] = cand_roi_psnr[chosen]
                row[f"{tag}_regret_ssim"] = cand_ssim[oracle_best] - cand_ssim[chosen]
                row[f"{tag}_regret_psnr"] = cand_psnr[oracle_best] - cand_psnr[chosen]
            rows.append(row)

        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[{split_name}] 已完成病例 {v_idx + 1}/{len(vol_ids)}", flush=True)

    return pd.DataFrame(rows)


def print_summary(df_val: pd.DataFrame, df_test: pd.DataFrame) -> None:
    selectors = [
        ("Always-MoDL (Deep Learning)", "fixed_modl"),
        ("Always-TV-Weak", "fixed_tv_weak"),
        ("Always-MoCo-Weak (TV-Anchored)", "fixed_moco_weak"),
        ("Full-DC", "fulldc"),
        ("Random-Holdout (Osei/Yu-style)", "random_holdout"),
        ("Unaligned-Shot-Holdout", "unaligned_shot"),
        ("Ours (Shared-theta + WellCond Shot)", "ours"),
    ]
    print("\n================ [TEST SET] 全局汇总对比 (含 DL + 物理 + 运动校正 7 候选) ================")
    for label, tag in selectors:
        print(
            f"{label:38s} | SSIM={df_test[f'{tag}_ssim'].mean():.4f} | "
            f"PSNR={df_test[f'{tag}_psnr'].mean():.2f} | "
            f"Regret(SSIM)={df_test[f'{tag}_regret_ssim'].mean():.4f} (p95={np.percentile(df_test[f'{tag}_regret_ssim'], 95):.4f}) | "
            f"ROI_SSIM={df_test[f'{tag}_roi_ssim'].mean():.4f} | ROI_PSNR={df_test[f'{tag}_roi_psnr'].mean():.2f}"
        )

    print("\n================ [TEST SET] 分序列 (CORPD vs CORPDFS) 对比 ================")
    for seq_n, sub in df_test.groupby("seq"):
        print(f"--- Seq: {seq_n} (n={len(sub)}, Oracle={sub['oracle_ssim'].mean():.4f}) ---")
        for label, tag in selectors:
            print(f"  {label:38s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | PSNR={sub[f'{tag}_psnr'].mean():.2f} | Regret={sub[f'{tag}_regret_ssim'].mean():.4f}")

    print("\n================ [TEST SET] 分退化场景 SSIM / Selection Regret ================")
    for reg in [c["name"] for c in REGIMES]:
        sub = df_test[df_test["regime"] == reg]
        print(f"\n--- Regime: {reg} (n={len(sub)}, Oracle={sub['oracle_ssim'].mean():.4f}, Oracle分布={sub['oracle_cand'].value_counts().to_dict()}) ---")
        for label, tag in selectors:
            top_pick = sub[f"{tag}_cand"].value_counts().index[0]
            print(
                f"  {label:38s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | "
                f"PSNR={sub[f'{tag}_psnr'].mean():.2f} | Regret={sub[f'{tag}_regret_ssim'].mean():.4f} | 最常选={top_pick}"
            )

    print("\n================ [SCRC 校准] Risk-Coverage 拒收曲线 (probe_val -> test) ================")
    val_u = df_val["uncertainty_score"].values
    for cov in [1.00, 0.85, 0.70, 0.55]:
        tau = float(np.quantile(val_u, cov)) if cov < 1.0 else float("inf")
        acc = df_test[df_test["uncertainty_score"] <= tau]
        fail_rate = float((acc["ours_ssim"] < 0.75).mean()) if len(acc) > 0 else float("nan")
        severe_reg = float((acc["ours_regret_ssim"] > 0.03).mean()) if len(acc) > 0 else float("nan")
        print(
            f"Target Cov={cov*100:5.1f}% | Test Cov={len(acc)/len(df_test)*100:5.1f}% ({len(acc)}/{len(df_test)}) | "
            f"Accepted SSIM={acc['ours_ssim'].mean():.4f} | Fail(SSIM<0.75)={fail_rate*100:5.1f}% | "
            f"SevereRegret(>0.03)={severe_reg*100:5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--modl-ckpt", type=Path, default=Path("outputs/checkpoints/unrolled_modl.pt"))
    parser.add_argument("--val-vols", type=int, default=15)
    parser.add_argument("--test-vols", type=int, default=35)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/plan_a_full_results.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Plan A Full 7-Candidate Router on device: {device}", flush=True)

    modl = UnrolledMoDL(n_cascades=6, cg_iters=5, ch=48).to(device)
    modl.load_state_dict(torch.load(args.modl_ckpt, map_location=device, weights_only=True)["model"])
    modl.eval()

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)
    df_csv = pd.read_csv(args.knee_csv)
    file_col = "file" if "file" in df_csv.columns else df_csv.columns[0]

    df_val = evaluate_split(splits["probe_val"][: args.val_vols], splits["id_to_path"], df_csv, file_col, "probe_val", modl, device, seed_base=1000)
    df_test = evaluate_split(splits["test"][: args.test_vols], splits["id_to_path"], df_csv, file_col, "test", modl, device, seed_base=5000)

    df_all = pd.concat([df_val, df_test], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(args.out_csv, index=False)
    print(f"\n完整明细已保存: {args.out_csv}", flush=True)
    print_summary(df_val, df_test)


if __name__ == "__main__":
    main()
