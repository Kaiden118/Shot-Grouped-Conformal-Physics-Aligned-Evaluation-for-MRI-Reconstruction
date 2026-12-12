import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
import torch

from exp_plan_a_core import (
    build_well_conditioned_weight,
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
    CANDIDATES,
    REGIMES,
    estimate_shifts_tv_anchored,
    run_candidate_full,
    simulate_scan_etl,
)
from train_unrolled_mc import UnrolledMoDL


def evaluate_ablation(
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

            cand_imgs_t, cand_ssim, cand_psnr, cand_roi_ssim, full_dc = {}, {}, {}, {}, {}
            norm_k_t = float(torch.sum(torch.abs(k_t) ** 2).item()) + 1e-12
            fc_cache = {}
            for cname in CANDIDATES:
                with torch.no_grad():
                    x_full = run_candidate_full(cname, k_t, mask_t, mps_t, acs_1d, shot_ids, modl_model, fc_cache)
                    cand_imgs_t[cname] = x_full
                    pred_320 = center_crop(torch.abs(x_full).cpu().numpy(), (320, 320)).astype(np.float32)
                    cand_ssim[cname] = compute_ssim(pred_320, gt_sense)
                    cand_psnr[cname] = compute_psnr(pred_320, gt_sense)
                    _, cand_roi_ssim[cname] = eval_lesion_rois(pred_320, gt_sense, bboxes)
                    res_full = fft2c_t(mps_t * x_full.unsqueeze(0)) * mask_t.unsqueeze(0) - k_t
                    full_dc[cname] = float(torch.sum(torch.abs(res_full) ** 2).item() / norm_k_t)

            with torch.no_grad():
                _, shared_shifts = estimate_shifts_tv_anchored(k_t, mask_t, mps_t, acs_1d, shot_ids)
                w_spec = build_well_conditioned_weight(k_t, sigma_c)

            # 对每个非 ACS 采样列准备共享对齐相位 (供 Random + Shared-theta 使用)
            col_ramps = torch.ones((1, h, w), dtype=torch.complex64, device=device)
            for col in np.where((mask_np[0] > 0.5) & (~acs_1d))[0]:
                s_c = shared_shifts.get(int(shot_ids[col]), 0.0)
                if abs(s_c) > 1e-5:
                    col_ramps[0, :, col] = torch.exp(-1j * 2.0 * np.pi * s_c * fe_coords).to(torch.complex64)

            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rng_fold = np.random.default_rng(seed_base + v_idx * 100 + r_idx + 777)
            rand_folds = np.array_split(rng_fold.permutation(non_acs_cols), n_shots)
            shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]

            sc_rand_unalign = {c: 0.0 for c in CANDIDATES}
            sc_rand_aligned_w = {c: 0.0 for c in CANDIDATES}
            sc_shot_unalign = {c: 0.0 for c in CANDIDATES}
            sc_shot_aligned_now = {c: 0.0 for c in CANDIDATES}
            sc_shot_aligned_w = {c: 0.0 for c in CANDIDATES}

            tot_r_raw, tot_r_w = 1e-12, 1e-12
            for f_cols in rand_folds:
                if len(f_cols) == 0:
                    continue
                ct = torch.as_tensor(f_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                y_val = k_t[:, :, ct]
                w_val = w_spec[:, ct]
                r_val = col_ramps[:, :, ct]
                tot_r_raw += float(torch.sum(torch.abs(y_val) ** 2).item())
                tot_r_w += float(torch.sum((w_val[None] ** 2) * (torch.abs(y_val) ** 2)).item())
                cv_cache = {}
                for cname in CANDIDATES:
                    with torch.no_grad():
                        x_cv = run_candidate_full(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, cv_cache)
                        kp = fft2c_t(mps_t * x_cv.unsqueeze(0))[:, :, ct]
                        sc_rand_unalign[cname] += float(torch.sum(torch.abs(kp - y_val) ** 2).item())
                        sc_rand_aligned_w[cname] += float(torch.sum((w_val[None] ** 2) * (torch.abs(kp * r_val - y_val) ** 2)).item())

            tot_s_raw, tot_s_w = 1e-12, 1e-12
            for g, g_cols in enumerate(shot_folds):
                if len(g_cols) == 0:
                    continue
                ct = torch.as_tensor(g_cols, device=device, dtype=torch.long)
                m_tr = mask_t.clone()
                m_tr[:, ct] = 0.0
                k_tr = k_t * m_tr.unsqueeze(0)
                y_val = k_t[:, :, ct]
                w_val = w_spec[:, ct]
                s_g = shared_shifts.get(g, 0.0)
                ramp_g = torch.exp(-1j * 2.0 * np.pi * s_g * fe_coords).to(torch.complex64)[None, :, None]
                tot_s_raw += float(torch.sum(torch.abs(y_val) ** 2).item())
                tot_s_w += float(torch.sum((w_val[None] ** 2) * (torch.abs(y_val) ** 2)).item())
                cv_cache = {}
                for cname in CANDIDATES:
                    with torch.no_grad():
                        x_cv = run_candidate_full(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, modl_model, cv_cache)
                        kp = fft2c_t(mps_t * x_cv.unsqueeze(0))[:, :, ct]
                        sc_shot_unalign[cname] += float(torch.sum(torch.abs(kp - y_val) ** 2).item())
                        kp_a = kp * ramp_g
                        sc_shot_aligned_now[cname] += float(torch.sum(torch.abs(kp_a - y_val) ** 2).item())
                        sc_shot_aligned_w[cname] += float(torch.sum((w_val[None] ** 2) * (torch.abs(kp_a - y_val) ** 2)).item())

            for cname in CANDIDATES:
                sc_rand_unalign[cname] /= tot_r_raw
                sc_rand_aligned_w[cname] /= tot_r_w
                sc_shot_unalign[cname] /= tot_s_raw
                sc_shot_aligned_now[cname] /= tot_s_raw
                sc_shot_aligned_w[cname] /= tot_s_w

            oracle_best = max(CANDIDATES, key=lambda c: cand_ssim[c])
            methods = {
                "fulldc": full_dc,
                "rand_unalign": sc_rand_unalign,
                "rand_align_w": sc_rand_aligned_w,
                "shot_unalign": sc_shot_unalign,
                "shot_align_now": sc_shot_aligned_now,
                "shot_align_w": sc_shot_aligned_w,
            }

            row = {
                "split": split_name,
                "file": fid,
                "seq": seq_name,
                "slice": s_idx,
                "regime": cfg["name"],
                "oracle_cand": oracle_best,
                "oracle_ssim": cand_ssim[oracle_best],
            }
            for c in CANDIDATES:
                row[f"ssim_{c}"] = cand_ssim[c]
            for mtag, sc_dict in methods.items():
                ranked = sorted(CANDIDATES, key=lambda c: sc_dict[c])
                top1, top2 = ranked[0], ranked[1]
                s1, s2 = sc_dict[top1], sc_dict[top2]
                row[f"{mtag}_cand"] = top1
                row[f"{mtag}_cand2"] = top2
                row[f"{mtag}_ssim"] = cand_ssim[top1]
                row[f"{mtag}_psnr"] = cand_psnr[top1]
                row[f"{mtag}_roi_ssim"] = cand_roi_ssim[top1]
                row[f"{mtag}_regret"] = cand_ssim[oracle_best] - cand_ssim[top1]
                row[f"{mtag}_s1"] = s1
                row[f"{mtag}_rel_margin"] = (s2 - s1) / (s1 + 1e-12)
                with torch.no_grad():
                    diff_k = fft2c_t(mps_t * (cand_imgs_t[top1] - cand_imgs_t[top2]).unsqueeze(0))
                    obs_w = (mask_t * (w_spec ** 2))[None, :, :]
                    diff_tot = float(torch.sum(torch.abs(diff_k) ** 2).item()) + 1e-12
                    diff_obs = float(torch.sum(obs_w * (torch.abs(diff_k) ** 2)).item())
                    row[f"{mtag}_unobs"] = max(0.0, 1.0 - diff_obs / diff_tot)
            rows.append(row)

        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[{split_name}] 已完成 {v_idx + 1}/{len(vol_ids)}", flush=True)
    return pd.DataFrame(rows)


def print_ablation_report(df_val: pd.DataFrame, df_test: pd.DataFrame) -> None:
    tags = [
        ("Full-DC", "fulldc"),
        ("Random-Holdout (Unaligned)", "rand_unalign"),
        ("Random-Holdout + Shared-theta + W", "rand_align_w"),
        ("Shot-Holdout (Unaligned)", "shot_unalign"),
        ("Shot-Holdout + Shared-theta (No W)", "shot_align_now"),
        ("Shot-Holdout + Shared-theta + W (Full)", "shot_align_w"),
    ]
    print("\n================ [2x2 因子消融总表 (n=175 测试扫描)] ================")
    for name, t in tags:
        print(
            f"{name:40s} | SSIM={df_test[f'{t}_ssim'].mean():.4f} | PSNR={df_test[f'{t}_psnr'].mean():.2f} | "
            f"Regret={df_test[f'{t}_regret'].mean():.4f} (p95={np.percentile(df_test[f'{t}_regret'],95):.4f}) | "
            f"ROI_SSIM={df_test[f'{t}_roi_ssim'].mean():.4f}"
        )

    print("\n================ 分场景重点对照 (Random+Align vs Shot+Align NoW vs Full) ================")
    for reg in [c["name"] for c in REGIMES]:
        sub = df_test[df_test["regime"] == reg]
        print(f"\n--- {reg} (Oracle={sub['oracle_ssim'].mean():.4f}) ---")
        for name, t in tags[1:]:
            top_c = sub[f"{t}_cand"].value_counts().index[0]
            print(f"  {name:40s} | SSIM={sub[f'{t}_ssim'].mean():.4f} | Regret={sub[f'{t}_regret'].mean():.4f} | 最常选={top_c}")

    # 双门槛 SCRC 比较: 单靠风险 vs 加入选择分歧边际 (margin)
    print("\n================ [SCRC 双门槛对比 (质量风险 vs 选模边际)] ================")
    for gate_name, key_col in [("仅质量风险 (s1+0.15*unobs)", "q"), ("双门控 (+0.08/(margin+0.02))", "dual")]:
        print(f"\n--- 门控方式: {gate_name} ---")
        def score_df(d, tag="shot_align_w"):
            base = d[f"{tag}_s1"] + 0.15 * d[f"{tag}_unobs"]
            if key_col == "q":
                return base
            return base + 0.008 / (d[f"{tag}_rel_margin"] + 0.02)

        v_sc = score_df(df_val)
        t_sc = score_df(df_test)
        for cov in [1.00, 0.85, 0.70, 0.55]:
            tau = float(np.quantile(v_sc, cov)) if cov < 1.0 else float("inf")
            acc = df_test[t_sc <= tau]
            fail = float((acc["shot_align_w_ssim"] < 0.75).mean()) * 100
            sreg = float((acc["shot_align_w_regret"] > 0.03).mean()) * 100
            print(f"  Cov={len(acc)/len(df_test)*100:5.1f}% ({len(acc):3d}/175) | Accepted SSIM={acc['shot_align_w_ssim'].mean():.4f} | Fail(<0.75)={fail:5.1f}% | SevereRegret(>0.03)={sreg:5.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--modl-ckpt", type=Path, default=Path("outputs/checkpoints/unrolled_modl.pt"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/plan_a_ablation_full.csv"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modl = UnrolledMoDL(n_cascades=6, cg_iters=5, ch=48).to(dev)
    modl.load_state_dict(torch.load(args.modl_ckpt, map_location=dev, weights_only=True)["model"])
    modl.eval()

    splits = json.load(open(args.splits, "r", encoding="utf-8"))
    df_csv = pd.read_csv(args.knee_csv)
    fcol = "file" if "file" in df_csv.columns else df_csv.columns[0]

    df_val = evaluate_ablation(splits["probe_val"], splits["id_to_path"], df_csv, fcol, "probe_val", modl, dev, 1000)
    df_test = evaluate_ablation(splits["test"], splits["id_to_path"], df_csv, fcol, "test", modl, dev, 5000)
    df_all = pd.concat([df_val, df_test], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(args.out_csv, index=False)
    print_ablation_report(df_val, df_test)


if __name__ == "__main__":
    main()
