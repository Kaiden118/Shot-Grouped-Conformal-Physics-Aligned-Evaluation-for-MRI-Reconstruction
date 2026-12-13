import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch
from fastmri.models import VarNet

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
from exp_plan_a_full import estimate_shifts_tv_anchored, simulate_scan_etl
from exp_m4raw_cross_domain import CANDIDATES_9, run_cand_9
from exp_scope_final import ALL_REGIMES, midband_snr_weight
from train_unet_mc import ComplexUNet
from train_unrolled_mc import UnrolledMoDL


def evaluate_split(
    vol_ids: List[str], id_to_path: Dict[str, str], df_csv: pd.DataFrame, file_col: str,
    split_name: str, modl, unet, varnet, device: torch.device, seed_base: int,
) -> pd.DataFrame:
    rows, n_shots = [], 4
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
        gt_acs = np.zeros(w, dtype=bool); gt_acs[pad : pad + n_low] = True
        mps_gt = compute_espirit_mps(full_k, gt_acs, device)
        with torch.no_grad():
            gt_sense = center_crop(
                torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(full_k).to(device)), dim=0)).cpu().numpy(), (320, 320)
            ).astype(np.float32)

        for r_idx, cfg in enumerate(ALL_REGIMES):
            sim = simulate_scan_etl(full_k, cfg, n_shots=n_shots, seed=seed_base + v_idx * 100 + r_idx)
            k_meas_np, mask_np, acs_1d, shot_ids = sim["k_meas"], sim["mask_2d"], sim["acs_1d"], sim["shot_ids"]
            mps_t = compute_espirit_mps(k_meas_np, acs_1d, device)
            sigma_c = estimate_mc_noise_sigma(k_meas_np, mask_np)
            k_t, mask_t = torch.from_numpy(k_meas_np).to(device), torch.from_numpy(mask_np).to(device)
            fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)

            cand_imgs, cand_kfull, cand_ssim, cand_psnr, cand_roi_ssim, cand_roi_psnr, full_dc = {}, {}, {}, {}, {}, {}, {}
            norm_k_t = float(torch.sum(torch.abs(k_t) ** 2).item()) + 1e-12
            fc_cache = {}
            for cname in CANDIDATES_9:
                with torch.no_grad():
                    xf, kf = run_cand_9(cname, k_t, mask_t, mps_t, acs_1d, shot_ids, modl, unet, varnet, fc_cache)
                    cand_imgs[cname] = xf
                    cand_kfull[cname] = kf
                    p320 = center_crop(torch.abs(xf).cpu().numpy(), (320, 320)).astype(np.float32)
                    cand_ssim[cname] = compute_ssim(p320, gt_sense)
                    cand_psnr[cname] = compute_psnr(p320, gt_sense)
                    rp, rs = eval_lesion_rois(p320, gt_sense, bboxes)
                    cand_roi_psnr[cname], cand_roi_ssim[cname] = rp, rs
                    full_dc[cname] = float(torch.sum(torch.abs(kf * mask_t.unsqueeze(0) - k_t) ** 2).item() / norm_k_t)

            with torch.no_grad():
                _, shared_shifts = estimate_shifts_tv_anchored(k_t, mask_t, mps_t, acs_1d, shot_ids)
                w_mid = midband_snr_weight(k_t, mask_t, sigma_c)

            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rand_folds = np.array_split(np.random.default_rng(seed_base + v_idx * 100 + r_idx + 777).permutation(non_acs_cols), n_shots)
            shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]

            sc_rand = {c: 0.0 for c in CANDIDATES_9}
            sc_unalign = {c: 0.0 for c in CANDIDATES_9}
            sc_ours = {c: 0.0 for c in CANDIDATES_9}

            tot_r = 1e-12
            for f_cols in rand_folds:
                if len(f_cols) == 0: continue
                ct = torch.as_tensor(f_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone(); m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0); yv = k_t[:, :, ct]
                tot_r += float(torch.sum(torch.abs(yv) ** 2).item())
                cvc = {}
                for c in CANDIDATES_9:
                    with torch.no_grad():
                        kp = run_cand_9(c, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl, unet, varnet, cvc)[1][:, :, ct]
                        sc_rand[c] += float(torch.sum(torch.abs(kp - yv) ** 2).item())

            tot_s_raw, tot_s_mid = 1e-12, 1e-12
            for g, g_cols in enumerate(shot_folds):
                if len(g_cols) == 0: continue
                ct = torch.as_tensor(g_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone(); m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0); yv = k_t[:, :, ct]; wm = w_mid[:, ct]
                rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_coords).to(torch.complex64)[None, :, None]
                tot_s_raw += float(torch.sum(torch.abs(yv) ** 2).item())
                tot_s_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                cvc = {}
                for c in CANDIDATES_9:
                    with torch.no_grad():
                        kp = run_cand_9(c, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl, unet, varnet, cvc)[1][:, :, ct]
                        sc_unalign[c] += float(torch.sum(torch.abs(kp - yv) ** 2).item())
                        sc_ours[c] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp * rg - yv) ** 2)).item())

            for c in CANDIDATES_9:
                sc_rand[c] /= tot_r; sc_unalign[c] /= tot_s_raw; sc_ours[c] /= tot_s_mid

            ob = max(CANDIDATES_9, key=lambda c: cand_ssim[c])
            row = {"split": split_name, "file": fid, "seq": seq_name, "slice": s_idx, "regime": cfg["name"], "oracle_cand": ob, "oracle_ssim": cand_ssim[ob]}
            for c in CANDIDATES_9: row[f"ssim_{c}"] = cand_ssim[c]
            for tag, chosen in [("fixed_varnet", "official_varnet"), ("fixed_moco_varnet", "moco_varnet"), ("fixed_modl", "unrolled_modl"), ("fixed_unet", "complex_unet"), ("fixed_tv", "fista_tv_weak"), ("fixed_moco", "moco_tv_weak"), ("fixed_moco_strong", "moco_tv_strong")]:
                row[f"{tag}_cand"] = chosen; row[f"{tag}_ssim"] = cand_ssim[chosen]; row[f"{tag}_psnr"] = cand_psnr[chosen]
                row[f"{tag}_roi_ssim"] = cand_roi_ssim[chosen]; row[f"{tag}_regret"] = cand_ssim[ob] - cand_ssim[chosen]
            for mtag, sd in [("fulldc", full_dc), ("random_holdout", sc_rand), ("unaligned_shot", sc_unalign), ("ours", sc_ours)]:
                rk = sorted(CANDIDATES_9, key=lambda c: sd[c])
                t1, t2 = rk[0], rk[1]
                row[f"{mtag}_cand"] = t1; row[f"{mtag}_ssim"] = cand_ssim[t1]; row[f"{mtag}_psnr"] = cand_psnr[t1]
                row[f"{mtag}_roi_ssim"] = cand_roi_ssim[t1]; row[f"{mtag}_regret"] = cand_ssim[ob] - cand_ssim[t1]; row[f"{mtag}_s1"] = sd[t1]
                with torch.no_grad():
                    t2_diff = next((c for c in rk[1:] if float(torch.sum(torch.abs(cand_kfull[t1] - cand_kfull[c]) ** 2).item()) > 1e-6), None)
                    if t2_diff is None:
                        row[f"{mtag}_unobs"] = 0.0
                    else:
                        dk = cand_kfull[t1] - cand_kfull[t2_diff]
                        dtot = float(torch.sum(torch.abs(dk) ** 2).item()) + 1e-12
                        dobs = float(torch.sum((mask_t * (w_mid ** 2))[None] * (torch.abs(dk) ** 2)).item())
                        row[f"{mtag}_unobs"] = max(0.0, 1.0 - dobs / dtot)
            rows.append(row)
        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[{split_name}] 已完成 {v_idx + 1}/{len(vol_ids)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modl = UnrolledMoDL(6, 5, 48).to(dev); modl.load_state_dict(torch.load("outputs/checkpoints/unrolled_modl.pt", map_location=dev, weights_only=True)["model"]); modl.eval()
    unet = ComplexUNet(32).to(dev); unet.load_state_dict(torch.load("outputs/checkpoints/complex_unet.pt", map_location=dev, weights_only=True)["model"]); unet.eval()
    varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev); varnet.load_state_dict(torch.load("outputs/checkpoints/official_varnet.pt", map_location=dev, weights_only=True)["model"]); varnet.eval()

    splits = json.load(open("data/splits_mc.json"))
    df_csv = pd.read_csv("external/fastmri-plus/Annotations/knee.csv")
    fcol = "file" if "file" in df_csv.columns else df_csv.columns[0]

    df_val = evaluate_split(splits["probe_val"], splits["id_to_path"], df_csv, fcol, "probe_val", modl, unet, varnet, dev, 1000)
    df_test = evaluate_split(splits["test"], splits["id_to_path"], df_csv, fcol, "test", modl, unet, varnet, dev, 5000)
    df_all = pd.concat([df_val, df_test], ignore_index=True)
    Path("outputs").mkdir(exist_ok=True)
    df_all.to_csv("outputs/scope_knee_10cand.csv", index=False)

    sels = [("Always-UNet", "fixed_unet"), ("Always-MoDL", "fixed_modl"), ("Always-VarNet(Official)", "fixed_varnet"), ("Always-MoCo-VarNet", "fixed_moco_varnet"),
            ("Always-TV-Weak", "fixed_tv"), ("Always-MoCo-Weak", "fixed_moco"), ("Always-MoCo-Strong", "fixed_moco_strong"),
            ("Full-DC", "fulldc"), ("Random-Holdout", "random_holdout"), ("Unaligned-Shot", "unaligned_shot"), ("Ours", "ours")]
    print(f"\n================ [TEST SET] 10选手全局汇总 (含官方 VarNet + MoCo-VarNet, n={len(df_test)}, Oracle={df_test['oracle_ssim'].mean():.4f}) ================")
    for lbl, tag in sels:
        print(f"{lbl:26s} | SSIM={df_test[f'{tag}_ssim'].mean():.4f} | PSNR={df_test[f'{tag}_psnr'].mean():.2f} | "
              f"Regret={df_test[f'{tag}_regret'].mean():.4f} (p95={np.percentile(df_test[f'{tag}_regret'],95):.4f}) | ROI_SSIM={df_test[f'{tag}_roi_ssim'].mean():.4f}")

    for reg in [c["name"] for c in ALL_REGIMES]:
        sub = df_test[df_test["regime"] == reg]
        print(f"\n--- {reg} (Oracle={sub['oracle_ssim'].mean():.4f}, Oracle={sub['oracle_cand'].value_counts().to_dict()}) ---")
        for lbl, tag in sels[2:]:
            top_c = sub[f"{tag}_cand"].value_counts().index[0]
            print(f"  {lbl:26s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | Regret={sub[f'{tag}_regret'].mean():.4f} | 最常选={top_c}")


if __name__ == "__main__":
    main()
