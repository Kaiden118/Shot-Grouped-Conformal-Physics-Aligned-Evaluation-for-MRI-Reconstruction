import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from exp_plan_a_core import (
    center_crop,
    compute_espirit_mps,
    compute_psnr,
    compute_ssim,
    estimate_mc_noise_sigma,
    eval_lesion_rois,
    fft2c_t,
    ifft2c_t,
    pick_lesion_slice_and_boxes,
)
from exp_plan_a_full import (
    CANDIDATES as BASE_CANDS,
    REGIMES as BASE_REGIMES,
    estimate_shifts_tv_anchored,
    run_candidate_full,
    simulate_scan_etl,
)
from train_unet_mc import ComplexUNet
from train_unrolled_mc import UnrolledMoDL


ALL_CANDIDATES = BASE_CANDS + ["complex_unet"]
ALL_REGIMES = BASE_REGIMES + [
    {"name": "block_seg_motion", "accel": 4.0, "mode": "random", "motion_std": 5.0, "corrupt_frac": 0.50, "noise_rel": 0.0, "etl": 6},
]


def midband_snr_weight(k_t: torch.Tensor, mask_t: torch.Tensor, sigma_c: float) -> torch.Tensor:
    _, h, w = k_t.shape
    dev = k_t.device
    pow_2d = torch.mean(torch.abs(k_t) ** 2, dim=0, keepdim=True).unsqueeze(0)
    sm_pow = F.avg_pool2d(pow_2d, 7, 1, 3).squeeze() / (F.avg_pool2d(mask_t[None, None], 7, 1, 3).squeeze() + 1e-6)
    noise_pow = max(1e-16, sigma_c ** 2)
    snr = torch.clamp((sm_pow - noise_pow) / noise_pow, min=0.0)
    w_snr = torch.sqrt(snr / (snr + 1.5))
    yy = torch.linspace(-1.0, 1.0, h, device=dev)[:, None]
    xx = torch.linspace(-1.0, 1.0, w, device=dev)[None, :]
    core = ((torch.abs(yy) <= 0.35) & (torch.abs(xx) <= 0.45)).float()
    return (w_snr * core + 0.02 * core).to(torch.float32)


def run_cand_8(name, k_in, mask_in, mps, acs_1d, shot_ids, modl_model, unet_model, cache=None):
    if name == "complex_unet":
        return unet_model(k_in.unsqueeze(0), mask_in.unsqueeze(0).unsqueeze(0), mps.unsqueeze(0)).squeeze(0).squeeze(0)
    return run_candidate_full(name, k_in, mask_in, mps, acs_1d, shot_ids, modl_model, cache)


def evaluate_split(
    vol_ids: List[str],
    id_to_path: Dict[str, str],
    df_csv: pd.DataFrame,
    file_col: str,
    split_name: str,
    modl_model: UnrolledMoDL,
    unet_model: ComplexUNet,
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

        for r_idx, cfg in enumerate(ALL_REGIMES):
            sim = simulate_scan_etl(full_k, cfg, n_shots=n_shots, seed=seed_base + v_idx * 100 + r_idx)
            k_meas_np, mask_np, acs_1d, shot_ids = sim["k_meas"], sim["mask_2d"], sim["acs_1d"], sim["shot_ids"]
            mps_t = compute_espirit_mps(k_meas_np, acs_1d, device)
            sigma_c = estimate_mc_noise_sigma(k_meas_np, mask_np)

            k_t = torch.from_numpy(k_meas_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)

            cand_imgs, cand_ssim, cand_psnr, cand_roi_ssim, cand_roi_psnr, full_dc = {}, {}, {}, {}, {}, {}
            norm_k_t = float(torch.sum(torch.abs(k_t) ** 2).item()) + 1e-12
            fc_cache = {}
            for cname in ALL_CANDIDATES:
                with torch.no_grad():
                    xf = run_cand_8(cname, k_t, mask_t, mps_t, acs_1d, shot_ids, modl_model, unet_model, fc_cache)
                    cand_imgs[cname] = xf
                    p320 = center_crop(torch.abs(xf).cpu().numpy(), (320, 320)).astype(np.float32)
                    cand_ssim[cname] = compute_ssim(p320, gt_sense)
                    cand_psnr[cname] = compute_psnr(p320, gt_sense)
                    rp, rs = eval_lesion_rois(p320, gt_sense, bboxes)
                    cand_roi_psnr[cname], cand_roi_ssim[cname] = rp, rs
                    res_f = fft2c_t(mps_t * xf.unsqueeze(0)) * mask_t.unsqueeze(0) - k_t
                    full_dc[cname] = float(torch.sum(torch.abs(res_f) ** 2).item() / norm_k_t)

            with torch.no_grad():
                _, shared_shifts = estimate_shifts_tv_anchored(k_t, mask_t, mps_t, acs_1d, shot_ids)
                w_mid = midband_snr_weight(k_t, mask_t, sigma_c)

            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rng_fold = np.random.default_rng(seed_base + v_idx * 100 + r_idx + 777)
            rand_folds = np.array_split(rng_fold.permutation(non_acs_cols), n_shots)
            shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]

            sc_rand = {c: 0.0 for c in ALL_CANDIDATES}
            sc_shot_unalign = {c: 0.0 for c in ALL_CANDIDATES}
            sc_shot_align_now = {c: 0.0 for c in ALL_CANDIDATES}
            sc_ours = {c: 0.0 for c in ALL_CANDIDATES}

            tot_r = 1e-12
            for f_cols in rand_folds:
                if len(f_cols) == 0:
                    continue
                ct = torch.as_tensor(f_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone(); m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                yv = k_t[:, :, ct]
                tot_r += float(torch.sum(torch.abs(yv) ** 2).item())
                cv_cache = {}
                for cname in ALL_CANDIDATES:
                    with torch.no_grad():
                        xcv = run_cand_8(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, unet_model, cv_cache)
                        kp = fft2c_t(mps_t * xcv.unsqueeze(0))[:, :, ct]
                        sc_rand[cname] += float(torch.sum(torch.abs(kp - yv) ** 2).item())

            tot_s_raw, tot_s_mid = 1e-12, 1e-12
            for g, g_cols in enumerate(shot_folds):
                if len(g_cols) == 0:
                    continue
                ct = torch.as_tensor(g_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone(); m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                yv = k_t[:, :, ct]
                wm = w_mid[:, ct]
                s_g = shared_shifts.get(g, 0.0)
                rg = torch.exp(-1j * 2.0 * np.pi * s_g * fe_coords).to(torch.complex64)[None, :, None]
                tot_s_raw += float(torch.sum(torch.abs(yv) ** 2).item())
                tot_s_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                cv_cache = {}
                for cname in ALL_CANDIDATES:
                    with torch.no_grad():
                        xcv = run_cand_8(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, unet_model, cv_cache)
                        kp = fft2c_t(mps_t * xcv.unsqueeze(0))[:, :, ct]
                        sc_shot_unalign[cname] += float(torch.sum(torch.abs(kp - yv) ** 2).item())
                        kpa = kp * rg
                        sc_shot_align_now[cname] += float(torch.sum(torch.abs(kpa - yv) ** 2).item())
                        sc_ours[cname] += float(torch.sum((wm[None] ** 2) * (torch.abs(kpa - yv) ** 2)).item())

            for c in ALL_CANDIDATES:
                sc_rand[c] /= tot_r
                sc_shot_unalign[c] /= tot_s_raw
                sc_shot_align_now[c] /= tot_s_raw
                sc_ours[c] /= tot_s_mid

            oracle_best = max(ALL_CANDIDATES, key=lambda c: cand_ssim[c])
            methods = {
                "fulldc": full_dc,
                "random_holdout": sc_rand,
                "unaligned_shot": sc_shot_unalign,
                "shot_align_now": sc_shot_align_now,
                "ours": sc_ours,
            }
            row = {
                "split": split_name, "file": fid, "seq": seq_name, "slice": s_idx, "regime": cfg["name"],
                "oracle_cand": oracle_best, "oracle_ssim": cand_ssim[oracle_best],
                "oracle_psnr": cand_psnr[oracle_best], "oracle_roi_ssim": cand_roi_ssim[oracle_best],
            }
            for c in ALL_CANDIDATES:
                row[f"ssim_{c}"] = cand_ssim[c]
            for tag, chosen in [("fixed_modl", "unrolled_modl"), ("fixed_unet", "complex_unet"), ("fixed_tv_weak", "fista_tv_weak"), ("fixed_moco_weak", "moco_tv_weak")]:
                row[f"{tag}_cand"] = chosen
                row[f"{tag}_ssim"] = cand_ssim[chosen]
                row[f"{tag}_psnr"] = cand_psnr[chosen]
                row[f"{tag}_roi_ssim"] = cand_roi_ssim[chosen]
                row[f"{tag}_roi_psnr"] = cand_roi_psnr[chosen]
                row[f"{tag}_regret"] = cand_ssim[oracle_best] - cand_ssim[chosen]
            for mtag, sd in methods.items():
                ranked = sorted(ALL_CANDIDATES, key=lambda c: sd[c])
                t1, t2 = ranked[0], ranked[1]
                s1, s2 = sd[t1], sd[t2]
                row[f"{mtag}_cand"] = t1
                row[f"{mtag}_ssim"] = cand_ssim[t1]
                row[f"{mtag}_psnr"] = cand_psnr[t1]
                row[f"{mtag}_roi_ssim"] = cand_roi_ssim[t1]
                row[f"{mtag}_roi_psnr"] = cand_roi_psnr[t1]
                row[f"{mtag}_regret"] = cand_ssim[oracle_best] - cand_ssim[t1]
                row[f"{mtag}_s1"] = s1
                row[f"{mtag}_margin"] = (s2 - s1) / (s1 + 1e-12)
                with torch.no_grad():
                    diff_k = fft2c_t(mps_t * (cand_imgs[t1] - cand_imgs[t2]).unsqueeze(0))
                    obs_w = (mask_t * (w_mid ** 2))[None, :, :]
                    dtot = float(torch.sum(torch.abs(diff_k) ** 2).item()) + 1e-12
                    dobs = float(torch.sum(obs_w * (torch.abs(diff_k) ** 2)).item())
                    row[f"{mtag}_unobs"] = max(0.0, 1.0 - dobs / dtot)
            rows.append(row)

        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[{split_name}] 已完成 {v_idx + 1}/{len(vol_ids)}", flush=True)
    return pd.DataFrame(rows)


def print_summary(df_val: pd.DataFrame, df_test: pd.DataFrame) -> None:
    selectors = [
        ("Always-UNet (Image DL)", "fixed_unet"),
        ("Always-MoDL (Physics DL)", "fixed_modl"),
        ("Always-TV-Weak", "fixed_tv_weak"),
        ("Always-MoCo-Weak (TV-Anchored)", "fixed_moco_weak"),
        ("Full-DC", "fulldc"),
        ("Random-Holdout (Osei/Yu-style)", "random_holdout"),
        ("Unaligned-Shot-Holdout", "unaligned_shot"),
        ("Shot-Holdout + Shared-theta (No W)", "shot_align_now"),
        ("Ours (Shared-theta + MidBand Shot)", "ours"),
    ]
    print(f"\n================ [TEST SET] 8选手全局汇总 (n={len(df_test)}, Oracle SSIM={df_test['oracle_ssim'].mean():.4f}) ================")
    for label, tag in selectors:
        print(
            f"{label:38s} | SSIM={df_test[f'{tag}_ssim'].mean():.4f} | PSNR={df_test[f'{tag}_psnr'].mean():.2f} | "
            f"Regret={df_test[f'{tag}_regret'].mean():.4f} (p95={np.percentile(df_test[f'{tag}_regret'],95):.4f}) | "
            f"ROI_SSIM={df_test[f'{tag}_roi_ssim'].mean():.4f} | ROI_PSNR={df_test[f'{tag}_roi_psnr'].mean():.2f}"
        )

    print("\n================ [TEST SET] 分场景 SSIM / Regret ================")
    for reg in [c["name"] for c in ALL_REGIMES]:
        sub = df_test[df_test["regime"] == reg]
        print(f"\n--- {reg} (n={len(sub)}, Oracle={sub['oracle_ssim'].mean():.4f}, Oracle={sub['oracle_cand'].value_counts().to_dict()}) ---")
        for label, tag in selectors:
            top_c = sub[f"{tag}_cand"].value_counts().index[0]
            print(f"  {label:38s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | Regret={sub[f'{tag}_regret'].mean():.4f} | 最常选={top_c}")

    print("\n================ [SCRC 校准] MidBand 门控 Risk-Coverage (probe_val -> test) ================")
    vs = df_val["ours_s1"] + 0.05 * df_val["ours_unobs"]
    ts = df_test["ours_s1"] + 0.05 * df_test["ours_unobs"]
    for cov in [1.00, 0.85, 0.70, 0.55]:
        tau = float(np.quantile(vs, cov)) if cov < 1.0 else float("inf")
        acc = df_test[ts <= tau]
        fail = float((acc["ours_ssim"] < 0.75).mean()) * 100
        sreg = float((acc["ours_regret"] > 0.03).mean()) * 100
        print(f"  Cov={len(acc)/len(df_test)*100:5.1f}% ({len(acc):3d}/{len(df_test)}) | Accepted SSIM={acc['ours_ssim'].mean():.4f} | Fail(<0.75)={fail:5.1f}% | SevereRegret(>0.03)={sreg:5.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--modl-ckpt", type=Path, default=Path("outputs/checkpoints/unrolled_modl.pt"))
    parser.add_argument("--unet-ckpt", type=Path, default=Path("outputs/checkpoints/complex_unet.pt"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/scope_knee_8cand.csv"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modl = UnrolledMoDL(6, 5, 48).to(dev)
    modl.load_state_dict(torch.load(args.modl_ckpt, map_location=dev, weights_only=True)["model"])
    modl.eval()
    unet = ComplexUNet(32).to(dev)
    unet.load_state_dict(torch.load(args.unet_ckpt, map_location=dev, weights_only=True)["model"])
    unet.eval()

    splits = json.load(open(args.splits, "r", encoding="utf-8"))
    df_csv = pd.read_csv(args.knee_csv)
    fcol = "file" if "file" in df_csv.columns else df_csv.columns[0]

    df_val = evaluate_split(splits["probe_val"], splits["id_to_path"], df_csv, fcol, "probe_val", modl, unet, dev, 1000)
    df_test = evaluate_split(splits["test"], splits["id_to_path"], df_csv, fcol, "test", modl, unet, dev, 5000)
    df_all = pd.concat([df_val, df_test], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(args.out_csv, index=False)
    print(f"\n完整 8 选手明细已保存: {args.out_csv}", flush=True)
    print_summary(df_val, df_test)


if __name__ == "__main__":
    main()
