#!/usr/bin/env python3
"""
R1 Cross-Domain (Knee -> 0.3T M4Raw Brain) & Real Intra-Scan Motion Failure Ranking.

Includes:
  - Disjoint 0.5*(rep02 + rep03) reference for static rep01 input (C015 fix)
  - Adaptive Wiener SNR weight (`ours_wiener`) vs legacy spatial box (`ours`) vs unweighted (`shot_aligned_now`)
  - Independent `motion_varnet` (when checkpoint exists) + `moco_varnet` + `official_varnet`
  - Image-domain NR baselines (`img_grad_entropy`, `img_neg_tenengrad`) & 4-fold disagreement (`infold_img_std`)
  - Threshold-free Loss-AURC & median-split MedFail-AURC reporting
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import pandas as pd
import torch
from fastmri.models import VarNet

from exp_m4raw_cross_domain import make_support_mask_and_shots
from exp_plan_a_core import (
    center_crop,
    compute_espirit_mps,
    compute_psnr,
    compute_ssim,
    estimate_mc_noise_sigma,
    ifft2c_t,
)
from exp_plan_a_full import estimate_shifts_tv_anchored
from exp_r1_failure_ranking import (
    _rc_metrics,
    _spearman_fail,
    adaptive_wiener_weight,
    compute_image_nr_metrics,
    run_solver_r1,
)
from exp_scope_final import midband_snr_weight


def eval_m4raw_r1_case(
    k_input_full: np.ndarray,
    k_gt_full: np.ndarray,
    accel: float,
    etl: int,
    motion_std: float,
    corrupt_frac: float,
    models_list: List[str],
    varnet: VarNet,
    motion_varnet: Optional[VarNet],
    device: torch.device,
    seed: int,
) -> Dict:
    _, h, w = k_input_full.shape
    n_shots = 4
    mask_np, acs_1d, shot_ids, _ = make_support_mask_and_shots(k_input_full, accel=accel, n_shots=n_shots, etl=etl, seed=seed)

    km = k_input_full.copy()
    if motion_std > 0 and corrupt_frac > 0:
        rng = np.random.default_rng(seed + 99)
        fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
        sids = [s for s in range(n_shots) if np.any(shot_ids == s)]
        cor_s = set(rng.choice(sids, size=max(1, int(round(len(sids) * corrupt_frac))), replace=False).tolist())
        for s in cor_s:
            sp_px = float(rng.normal(0.0, motion_std))
            km[:, :, shot_ids == s] *= np.exp(-1j * 2.0 * np.pi * sp_px * fe)[None, :, None].astype(np.complex64)

    k_meas = (km * mask_np[None]).astype(np.complex64)
    mps_gt = compute_espirit_mps(k_gt_full, acs_1d, device)
    mps_t = compute_espirit_mps(k_meas, acs_1d, device)
    sigma_c = estimate_mc_noise_sigma(k_meas, mask_np)

    crop_sz = (min(320, h), min(320, w))
    with torch.no_grad():
        gt_sense = center_crop(
            torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(k_gt_full).to(device)), dim=0)).cpu().numpy(),
            crop_sz,
        ).astype(np.float32)

    kt = torch.from_numpy(k_meas).to(device)
    mt = torch.from_numpy(mask_np).to(device)
    fe_t = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)
    norm_k = float(torch.sum(torch.abs(kt) ** 2).item()) + 1e-12

    with torch.no_grad():
        _, shared_shifts = estimate_shifts_tv_anchored(kt, mt, mps_t, acs_1d, shot_ids)
        w_mid = midband_snr_weight(kt, mt, sigma_c)
        w_wie = adaptive_wiener_weight(kt, mt, sigma_c)

    shift_vals = [abs(float(v)) for v in shared_shifts.values()]
    out: Dict = {
        "noise_sigma": sigma_c,
        "max_est_shift": max(shift_vals, default=0.0),
        "mean_abs_shift": float(np.mean(shift_vals)) if shift_vals else 0.0,
    }

    acs_ct = torch.as_tensor(np.where(acs_1d)[0], device=device, dtype=torch.long)
    shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]
    non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
    rand_folds = np.array_split(np.random.default_rng(seed + 777).permutation(non_acs_cols), n_shots)

    fc_cache = {}
    full_imgs = {}
    for mname in models_list:
        with torch.no_grad():
            xf, kf = run_solver_r1(mname, kt, mt, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None, fc_cache)
            p = center_crop(torch.abs(xf).cpu().numpy(), crop_sz).astype(np.float32)
            full_imgs[mname] = p
            out[f"{mname}_ssim"] = compute_ssim(p, gt_sense)
            out[f"{mname}_psnr"] = compute_psnr(p, gt_sense)
            ge, nten = compute_image_nr_metrics(p)
            out[f"{mname}_img_grad_entropy"] = ge
            out[f"{mname}_img_neg_tenengrad"] = nten
            fdc = float(torch.sum(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2).item() / norm_k)
            al_e = float(torch.sum(torch.abs((kf - kt)[:, :, acs_ct]) ** 2).item())
            for g, gc in enumerate(shot_folds):
                if len(gc) == 0:
                    continue
                ct = torch.as_tensor(gc, device=device, dtype=torch.long)
                rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_t).to(torch.complex64)[None, :, None]
                al_e += float(torch.sum(torch.abs(kf[:, :, ct] * rg - kt[:, :, ct]) ** 2).item())
            out[f"{mname}_fulldc"] = fdc
            out[f"{mname}_pose_aligned_fulldc"] = min(fdc, al_e / norm_k)

    sc_rand_raw = {m: 0.0 for m in models_list}
    sc_rand_aligned_mid = {m: 0.0 for m in models_list}
    sc_rand_aligned_wie = {m: 0.0 for m in models_list}
    tot_r_raw, tot_r_mid, tot_r_wie = 1e-12, 1e-12, 1e-12
    for fc in rand_folds:
        if len(fc) == 0:
            continue
        ct = torch.as_tensor(fc, device=device, dtype=torch.long)
        mtr = mt.clone()
        mtr[:, ct] = 0.0
        ktr = kt * mtr.unsqueeze(0)
        yv = kt[:, :, ct]
        wm = w_mid[:, ct]
        ww = w_wie[:, ct]
        f_shifts = torch.as_tensor([shared_shifts.get(int(shot_ids[int(c)]), 0.0) for c in fc], device=device, dtype=torch.float32)
        rg_rand = torch.exp(-1j * 2.0 * np.pi * fe_t[:, None] * f_shifts[None, :]).to(torch.complex64).unsqueeze(0)
        tot_r_raw += float(torch.sum(torch.abs(yv) ** 2).item())
        tot_r_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
        tot_r_wie += float(torch.sum((ww[None] ** 2) * (torch.abs(yv) ** 2)).item())
        cvc = {}
        for mname in models_list:
            with torch.no_grad():
                kp = run_solver_r1(mname, ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None, cvc)[1][:, :, ct]
                diff_al = torch.abs(kp * rg_rand - yv) ** 2
                sc_rand_raw[mname] += float(torch.sum(torch.abs(kp - yv) ** 2).item())
                sc_rand_aligned_mid[mname] += float(torch.sum((wm[None] ** 2) * diff_al).item())
                sc_rand_aligned_wie[mname] += float(torch.sum((ww[None] ** 2) * diff_al).item())

    sc_unalign = {m: 0.0 for m in models_list}
    sc_shot_now = {m: 0.0 for m in models_list}
    sc_ours = {m: 0.0 for m in models_list}
    sc_ours_wie = {m: 0.0 for m in models_list}
    infold_imgs = {m: [] for m in models_list}
    tot_s_raw, tot_s_mid, tot_s_wie = 1e-12, 1e-12, 1e-12
    for g, gc in enumerate(shot_folds):
        if len(gc) == 0:
            continue
        ct = torch.as_tensor(gc, device=device, dtype=torch.long)
        mtr = mt.clone()
        mtr[:, ct] = 0.0
        ktr = kt * mtr.unsqueeze(0)
        yv = kt[:, :, ct]
        wm = w_mid[:, ct]
        ww = w_wie[:, ct]
        rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_t).to(torch.complex64)[None, :, None]
        tot_s_raw += float(torch.sum(torch.abs(yv) ** 2).item())
        tot_s_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
        tot_s_wie += float(torch.sum((ww[None] ** 2) * (torch.abs(yv) ** 2)).item())
        cvc = {}
        for mname in models_list:
            with torch.no_grad():
                xcv, kf_cv = run_solver_r1(mname, ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None, cvc)
                infold_imgs[mname].append(center_crop(torch.abs(xcv).cpu().numpy(), crop_sz).astype(np.float32))
                kp = kf_cv[:, :, ct]
                diff_al = torch.abs(kp * rg - yv) ** 2
                sc_unalign[mname] += float(torch.sum(torch.abs(kp - yv) ** 2).item())
                sc_shot_now[mname] += float(torch.sum(diff_al).item())
                sc_ours[mname] += float(torch.sum((wm[None] ** 2) * diff_al).item())
                sc_ours_wie[mname] += float(torch.sum((ww[None] ** 2) * diff_al).item())

    for mname in models_list:
        out[f"{mname}_random_holdout_raw"] = sc_rand_raw[mname] / tot_r_raw
        out[f"{mname}_random_aligned_mid"] = sc_rand_aligned_mid[mname] / tot_r_mid
        out[f"{mname}_random_aligned_wiener"] = sc_rand_aligned_wie[mname] / tot_r_wie
        out[f"{mname}_unaligned_shot"] = sc_unalign[mname] / tot_s_raw
        out[f"{mname}_shot_aligned_now"] = sc_shot_now[mname] / tot_s_raw
        out[f"{mname}_ours"] = sc_ours[mname] / tot_s_mid
        out[f"{mname}_ours_wiener"] = sc_ours_wie[mname] / tot_s_wie
        if len(infold_imgs[mname]) >= 2:
            rms_img = float(np.sqrt(np.mean(full_imgs[mname] ** 2))) + 1e-12
            out[f"{mname}_infold_img_std"] = float(np.mean(np.std(np.stack(infold_imgs[mname], axis=0), axis=0)) / rms_img)
        else:
            out[f"{mname}_infold_img_std"] = float("nan")
    return out


def summarize_m4raw(df: pd.DataFrame, models_list: List[str]) -> None:
    print("\n================ [R1 M4RAW] 0.3T Cross-Anatomy & Real Motion Failure Ranking ================")
    for sub_name in ["val_static_real_0.3T", "val_brain_seg_motion", "real_intra_scan_motion"]:
        sub = df[df["subset"] == sub_name]
        if sub.empty:
            continue
        print(f"\n--- {sub_name} (n={len(sub)}) ---")
        for mname in models_list:
            target_col = "inter_rep_ssim" if (sub_name == "real_intra_scan_motion" and "inter_rep_ssim" in sub.columns) else f"{mname}_ssim"
            if target_col not in sub.columns:
                continue
            target = sub[target_col].to_numpy()
            med_thr = float(np.median(target))
            print(f"  Target: {mname} (metric={target_col}, mean={target.mean():.4f}, median={med_thr:.3f})")
            for lbl, col in [
                ("Ours (Adaptive Wiener)", f"{mname}_ours_wiener"),
                ("Ours (Legacy MidBand)", f"{mname}_ours"),
                ("Shot+Shared-theta (NoW)", f"{mname}_shot_aligned_now"),
                ("Unaligned-Shot", f"{mname}_unaligned_shot"),
                ("Random+Aligned+Wiener", f"{mname}_random_aligned_wiener"),
                ("Random+Aligned+Mid", f"{mname}_random_aligned_mid"),
                ("Random-Raw", f"{mname}_random_holdout_raw"),
                ("Pose-Aligned Full-DC", f"{mname}_pose_aligned_fulldc"),
                ("Full-DC", f"{mname}_fulldc"),
                ("Image: 4-Fold Std", f"{mname}_infold_img_std"),
                ("Image: Grad Entropy", f"{mname}_img_grad_entropy"),
                ("Image: Neg Tenengrad", f"{mname}_img_neg_tenengrad"),
                ("Noise-Sigma", "noise_sigma"),
            ]:
                if col not in sub.columns:
                    continue
                sc = sub[col].to_numpy()
                if np.all(np.isnan(sc)):
                    continue
                rc = _rc_metrics(sc, target, fail_thr=med_thr)
                rho = _spearman_fail(sc, target)
                print(f"    {lbl:25s} | LossAURC={rc['aurc_loss']:.4f} | MedFailAURC={rc['aurc']:.4f} | FailMed@70={rc['fail_70']:5.1f}% | Rho={rho:+.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m4raw-dir", type=Path, default=Path("/scratch1/zechuanl/m4raw"))
    parser.add_argument("--varnet-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    parser.add_argument("--motion-varnet-ckpt", type=Path, default=Path("outputs/checkpoints/motion_varnet.pt"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/r1_m4raw_failure_ranking.csv"))
    parser.add_argument("--models", type=str, default="moco_varnet,motion_varnet,official_varnet")
    args = parser.parse_args()

    models_list = [m.strip() for m in args.models.split(",") if m.strip()]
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
            print(f"[Warning] {args.motion_varnet_ckpt} not found; dropping 'motion_varnet'.")
            models_list = [m for m in models_list if m != "motion_varnet"]

    t1_df = pd.read_csv(args.m4raw_dir / "metadata/T1_manifest.tsv", sep="\t")
    t2_df = pd.read_csv(args.m4raw_dir / "metadata/T2_manifest.tsv", sep="\t")

    rows = []
    val_rows = pd.concat([t1_df[t1_df["participant_split"] == "validation"].head(12), t2_df[t2_df["participant_split"] == "validation"].head(12)])
    for i, (_, r) in enumerate(val_rows.iterrows()):
        p1, p2, p3 = args.m4raw_dir / r["h5_rep01"], args.m4raw_dir / r["h5_rep02"], args.m4raw_dir / r["h5_rep03"]
        if not (p1.exists() and p2.exists() and p3.exists()):
            continue
        with h5py.File(p1, "r") as h1, h5py.File(p2, "r") as h2, h5py.File(p3, "r") as h3:
            s_idx = h1["kspace"].shape[0] // 2
            k1 = h1["kspace"][s_idx].astype(np.complex64)
            k2 = h2["kspace"][s_idx].astype(np.complex64)
            k3 = h3["kspace"][s_idx].astype(np.complex64)
            k_ref_disjoint = (0.5 * (k2 + k3)).astype(np.complex64)
            k_avg3 = ((k1 + k2 + k3) / 3.0).astype(np.complex64)
            seq = str(h1.attrs.get("acquisition", ""))

        res_st = eval_m4raw_r1_case(k1, k_ref_disjoint, accel=3.0, etl=1, motion_std=0.0, corrupt_frac=0.0, models_list=models_list, varnet=varnet, motion_varnet=motion_varnet, device=dev, seed=100 + i)
        res_st.update({"subset": "val_static_real_0.3T", "scan_id": r["scan_id"], "seq": seq})
        rows.append(res_st)

        res_mo = eval_m4raw_r1_case(k_avg3, k_avg3, accel=3.0, etl=3, motion_std=3.5, corrupt_frac=0.50, models_list=models_list, varnet=varnet, motion_varnet=motion_varnet, device=dev, seed=200 + i)
        res_mo.update({"subset": "val_brain_seg_motion", "scan_id": r["scan_id"], "seq": seq})
        rows.append(res_mo)

    mo_df = t1_df[t1_df["participant_split"] == "motion_intra_scan"]
    for i, (_, r) in enumerate(mo_df.iterrows()):
        p1, p2 = args.m4raw_dir / r["h5_rep01"], args.m4raw_dir / r["h5_rep02"]
        if not (p1.exists() and p2.exists()):
            continue
        with h5py.File(p1, "r") as h1, h5py.File(p2, "r") as h2:
            s_idx = h1["kspace"].shape[0] // 2
            k1 = h1["kspace"][s_idx].astype(np.complex64)
            k2 = h2["kspace"][s_idx].astype(np.complex64)
            rss1, rss2 = h1["reconstruction_rss"][s_idx].astype(np.float32), h2["reconstruction_rss"][s_idx].astype(np.float32)
        inter_rep_ssim = compute_ssim(rss1, rss2)
        res_real = eval_m4raw_r1_case(k1, k2, accel=3.0, etl=0, motion_std=0.0, corrupt_frac=0.0, models_list=models_list, varnet=varnet, motion_varnet=motion_varnet, device=dev, seed=300 + i)
        res_real.update({"subset": "real_intra_scan_motion", "scan_id": r["scan_id"], "seq": "T1_real_motion", "inter_rep_ssim": inter_rep_ssim})
        rows.append(res_real)

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"R1 M4Raw 结果已保存: {args.out_csv}", flush=True)
    summarize_m4raw(df, models_list)


if __name__ == "__main__":
    main()
