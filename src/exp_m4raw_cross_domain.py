import argparse
from pathlib import Path
from typing import Dict, List, Tuple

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
    fft2c_t,
    ifft2c_t,
)
from exp_plan_a_full import estimate_shifts_tv_anchored, run_candidate_full
from exp_scope_final import midband_snr_weight
from train_unet_mc import ComplexUNet
from train_unrolled_mc import UnrolledMoDL
from train_varnet_mc import varnet_forward_complex


CANDIDATES_10 = [
    "zf_sense",
    "cg_sense_reg",
    "fista_tv_weak",
    "fista_tv_strong",
    "moco_tv_weak",
    "moco_tv_strong",
    "unrolled_modl",
    "complex_unet",
    "official_varnet",
    "moco_varnet",
]
CANDIDATES_9 = CANDIDATES_10


def make_support_mask_and_shots(
    k_ref: np.ndarray, accel: float = 3.0, n_shots: int = 4, etl: int = 1, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build undersampling mask strictly within M4Raw acquired PE support (~195/256 cols)."""
    rng = np.random.default_rng(seed)
    _, h, w = k_ref.shape
    support_1d = np.sum(np.abs(k_ref), axis=(0, 1)) > 1e-12
    sup_idx = np.where(support_1d)[0]
    n_sup = len(sup_idx)
    n_low = max(4, int(round(n_sup * 0.08)))
    mid0 = (n_sup - n_low) // 2
    acs_cols = sup_idx[mid0 : mid0 + n_low]
    acs_1d = np.zeros(w, dtype=bool)
    acs_1d[acs_cols] = True

    m1d = np.zeros(w, dtype=np.float32)
    m1d[acs_1d] = 1.0
    non_acs_sup = np.array([c for c in sup_idx if not acs_1d[c]], dtype=int)
    prob = max(0.0, min(1.0, (n_sup / accel - n_low) / max(1, len(non_acs_sup))))
    keep = non_acs_sup[rng.random(len(non_acs_sup)) < prob]
    m1d[keep] = 1.0

    mask_2d = np.broadcast_to(m1d[None, :], (h, w)).copy()
    shot_ids = np.full(w, -1, dtype=np.int32)
    sampled_non_acs = np.where((m1d > 0.5) & (~acs_1d))[0]
    if etl <= 0:
        for s_idx_b, blk in enumerate(np.array_split(sampled_non_acs, n_shots)):
            shot_ids[blk] = int(s_idx_b)
    else:
        for rank, col in enumerate(sampled_non_acs):
            shot_ids[col] = int((rank // etl) % n_shots)
    return mask_2d, acs_1d, shot_ids, support_1d


def run_cand_9(name, k_in, mask_in, mps, acs_1d, shot_ids, modl, unet, varnet, cache=None):
    if name == "complex_unet":
        xf = unet(k_in.unsqueeze(0), mask_in.unsqueeze(0).unsqueeze(0), mps.unsqueeze(0)).squeeze(0).squeeze(0)
        return xf, fft2c_t(mps * xf.unsqueeze(0))
    if name == "official_varnet":
        w = k_in.shape[-1]
        m1d = (mask_in[0] > 0.5).view(1, 1, 1, w, 1)
        k_pred_cplx, x_comb = varnet_forward_complex(varnet, k_in.unsqueeze(0), m1d)
        return x_comb.squeeze(0), k_pred_cplx.squeeze(0)
    if name == "moco_varnet":
        if cache is not None and "k_corr" in cache:
            k_corr = cache["k_corr"]
        else:
            k_corr, _ = estimate_shifts_tv_anchored(k_in, mask_in, mps, acs_1d, shot_ids)
            if cache is not None:
                cache["k_corr"] = k_corr
        w = k_corr.shape[-1]
        m1d = (mask_in[0] > 0.5).view(1, 1, 1, w, 1)
        k_pred_cplx, x_comb = varnet_forward_complex(varnet, k_corr.unsqueeze(0), m1d)
        return x_comb.squeeze(0), k_pred_cplx.squeeze(0)
    xf = run_candidate_full(name, k_in, mask_in, mps, acs_1d, shot_ids, modl, cache)
    return xf, fft2c_t(mps * xf.unsqueeze(0))


def eval_m4raw_case(
    k_input_full: np.ndarray,
    k_gt_full: np.ndarray,
    accel: float,
    etl: int,
    motion_std: float,
    corrupt_frac: float,
    modl,
    unet,
    varnet,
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

    cand_imgs, cand_kfull, cand_ssim, cand_psnr, full_dc = {}, {}, {}, {}, {}
    norm_k = float(torch.sum(torch.abs(kt) ** 2).item()) + 1e-12
    fc_cache = {}
    for c in CANDIDATES_9:
        with torch.no_grad():
            xf, kf = run_cand_9(c, kt, mt, mps_t, acs_1d, shot_ids, modl, unet, varnet, fc_cache)
            cand_imgs[c] = xf
            cand_kfull[c] = kf
            p = center_crop(torch.abs(xf).cpu().numpy(), crop_sz).astype(np.float32)
            cand_ssim[c] = compute_ssim(p, gt_sense)
            cand_psnr[c] = compute_psnr(p, gt_sense)
            full_dc[c] = float(torch.sum(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2).item() / norm_k)

    with torch.no_grad():
        _, shared_shifts = estimate_shifts_tv_anchored(kt, mt, mps_t, acs_1d, shot_ids)
        w_mid = midband_snr_weight(kt, mt, sigma_c)

    non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
    rng_f = np.random.default_rng(seed + 777)
    rand_folds = np.array_split(rng_f.permutation(non_acs_cols), n_shots)
    shot_folds = [np.where(shot_ids == g)[0] for g in range(n_shots)]

    sc_rand = {c: 0.0 for c in CANDIDATES_9}
    sc_unalign = {c: 0.0 for c in CANDIDATES_9}
    sc_ev_med = {c: [] for c in CANDIDATES_9}
    sc_ours = {c: 0.0 for c in CANDIDATES_9}
    ev_pose_fdc = {}
    acs_ct = torch.as_tensor(np.where(acs_1d)[0], device=device, dtype=torch.long)
    for c in CANDIDATES_9:
        with torch.no_grad():
            kf = cand_kfull[c]
            al_e = float(torch.sum(torch.abs((kf - kt)[:, :, acs_ct]) ** 2).item())
            for g, gc in enumerate(shot_folds):
                if len(gc) == 0: continue
                ct = torch.as_tensor(gc, device=device, dtype=torch.long)
                rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_t).to(torch.complex64)[None, :, None]
                al_e += float(torch.sum(torch.abs(kf[:, :, ct] * rg - kt[:, :, ct]) ** 2).item())
            ev_pose_fdc[c] = min(full_dc[c], al_e / norm_k)

    tot_r = 1e-12
    for fc in rand_folds:
        if len(fc) == 0: continue
        ct = torch.as_tensor(fc, device=device, dtype=torch.long)
        mtr = mt.clone(); mtr[:, ct] = 0.0
        ktr = kt * mtr.unsqueeze(0)
        yv = kt[:, :, ct]
        tot_r += float(torch.sum(torch.abs(yv) ** 2).item())
        cvc = {}
        for c in CANDIDATES_9:
            with torch.no_grad():
                kp = run_cand_9(c, ktr, mtr, mps_t, acs_1d, shot_ids, modl, unet, varnet, cvc)[1][:, :, ct]
                sc_rand[c] += float(torch.sum(torch.abs(kp - yv) ** 2).item())

    tot_s_raw, tot_s_mid = 1e-12, 1e-12
    for g, gc in enumerate(shot_folds):
        if len(gc) == 0: continue
        ct = torch.as_tensor(gc, device=device, dtype=torch.long)
        mtr = mt.clone(); mtr[:, ct] = 0.0
        ktr = kt * mtr.unsqueeze(0)
        yv = kt[:, :, ct]
        wm = w_mid[:, ct]
        rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe_t).to(torch.complex64)[None, :, None]
        tot_s_raw += float(torch.sum(torch.abs(yv) ** 2).item())
        tot_s_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
        cvc = {}
        for c in CANDIDATES_9:
            with torch.no_grad():
                kp = run_cand_9(c, ktr, mtr, mps_t, acs_1d, shot_ids, modl, unet, varnet, cvc)[1][:, :, ct]
                e_raw = float(torch.sum(torch.abs(kp - yv) ** 2).item())
                sc_unalign[c] += e_raw
                sc_ev_med[c].append(e_raw / (float(torch.sum(torch.abs(yv) ** 2).item()) + 1e-12))
                sc_ours[c] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp * rg - yv) ** 2)).item())

    ev_med_shot = {c: float(np.median(sc_ev_med[c])) if sc_ev_med[c] else 1e9 for c in CANDIDATES_9}
    for c in CANDIDATES_9:
        sc_rand[c] /= tot_r
        sc_unalign[c] /= tot_s_raw
        sc_ours[c] /= tot_s_mid

    ob = max(CANDIDATES_9, key=lambda c: cand_ssim[c])
    out = {"oracle_cand": ob, "oracle_ssim": cand_ssim[ob], "max_est_shift": max((abs(v) for v in shared_shifts.values()), default=0.0)}
    for fix_t, fix_c in [("varnet", "official_varnet"), ("moco_varnet", "moco_varnet"), ("modl", "unrolled_modl"), ("unet", "complex_unet"), ("tv_weak", "fista_tv_weak"), ("tv_strong", "fista_tv_strong"), ("moco", "moco_tv_weak"), ("moco_strong", "moco_tv_strong")]:
        out[f"{fix_t}_ssim"] = cand_ssim[fix_c]
        out[f"{fix_t}_regret"] = cand_ssim[ob] - cand_ssim[fix_c]

    for mtag, sd in [("fulldc", full_dc), ("ev_pose_fdc", ev_pose_fdc), ("rand", sc_rand), ("unalign", sc_unalign), ("ev_med", ev_med_shot), ("ours", sc_ours)]:
        rk = sorted(CANDIDATES_9, key=lambda c: sd[c])
        t1 = rk[0]
        out[f"{mtag}_cand"] = t1
        out[f"{mtag}_ssim"] = cand_ssim[t1]
        out[f"{mtag}_psnr"] = cand_psnr[t1]
        out[f"{mtag}_regret"] = cand_ssim[ob] - cand_ssim[t1]
        out[f"{mtag}_s1"] = sd[t1]
        if mtag == "ours":
            with torch.no_grad():
                t2_diff = next((c for c in rk[1:] if float(torch.sum(torch.abs(cand_kfull[t1] - cand_kfull[c]) ** 2).item()) > 1e-6), None)
                if t2_diff is None:
                    out["ours_unobs"] = 0.0
                else:
                    dk = cand_kfull[t1] - cand_kfull[t2_diff]
                    dtot = float(torch.sum(torch.abs(dk) ** 2).item()) + 1e-12
                    dobs = float(torch.sum((mt * (w_mid ** 2))[None] * (torch.abs(dk) ** 2)).item())
                    out["ours_unobs"] = max(0.0, 1.0 - dobs / dtot)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m4raw-dir", type=Path, default=Path("/scratch1/zechuanl/m4raw"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/m4raw_cross_domain.csv"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running M4Raw Zero-Shot Cross-Anatomy & Real Motion Validation on {dev}", flush=True)

    modl = UnrolledMoDL(6, 5, 48).to(dev)
    modl.load_state_dict(torch.load("outputs/checkpoints/unrolled_modl.pt", map_location=dev, weights_only=True)["model"])
    modl.eval()
    unet = ComplexUNet(32).to(dev)
    unet.load_state_dict(torch.load("outputs/checkpoints/complex_unet.pt", map_location=dev, weights_only=True)["model"])
    unet.eval()
    varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    varnet.load_state_dict(torch.load("outputs/checkpoints/official_varnet.pt", map_location=dev, weights_only=True)["model"])
    varnet.eval()

    t1_df = pd.read_csv(args.m4raw_dir / "metadata/T1_manifest.tsv", sep="\t")
    t2_df = pd.read_csv(args.m4raw_dir / "metadata/T2_manifest.tsv", sep="\t")

    rows = []
    # Part A: M4Raw validation (12 subjects x T1, T2)
    val_rows = pd.concat([t1_df[t1_df["participant_split"] == "validation"].head(12), t2_df[t2_df["participant_split"] == "validation"].head(12)])
    for i, (_, r) in enumerate(val_rows.iterrows()):
        p1, p2, p3 = args.m4raw_dir / r["h5_rep01"], args.m4raw_dir / r["h5_rep02"], args.m4raw_dir / r["h5_rep03"]
        if not (p1.exists() and p2.exists() and p3.exists()):
            continue
        with h5py.File(p1, "r") as h1, h5py.File(p2, "r") as h2, h5py.File(p3, "r") as h3:
            s_idx = h1["kspace"].shape[0] // 2
            k1 = h1["kspace"][s_idx].astype(np.complex64)
            k_avg = ((k1 + h2["kspace"][s_idx].astype(np.complex64) + h3["kspace"][s_idx].astype(np.complex64)) / 3.0).astype(np.complex64)
            seq = str(h1.attrs.get("acquisition", ""))

        # 1) 真实 0.3T 单次重复静态脑扫描 (无任何人工噪声)
        res_st = eval_m4raw_case(k1, k_avg, accel=3.0, etl=1, motion_std=0.0, corrupt_frac=0.0, modl=modl, unet=unet, varnet=varnet, device=dev, seed=100 + i)
        res_st.update({"subset": "val_static_real_0.3T", "scan_id": r["scan_id"], "seq": seq})
        rows.append(res_st)

        # 2) 脑部分段运动 (etl=3, 50% shot 动)
        res_mo = eval_m4raw_case(k_avg, k_avg, accel=3.0, etl=3, motion_std=3.5, corrupt_frac=0.50, modl=modl, unet=unet, varnet=varnet, device=dev, seed=200 + i)
        res_mo.update({"subset": "val_brain_seg_motion", "scan_id": r["scan_id"], "seq": seq})
        rows.append(res_mo)

    # Part B: M4Raw real intra_scan motion (17 subjects T1 rep01 vs rep02)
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
        # 仅作零人工合成测试: 测盲物理风险得分与运动检测响应 (用k2作粗糙互参仅作参考观察)
        res_real = eval_m4raw_case(k1, k2, accel=3.0, etl=0, motion_std=0.0, corrupt_frac=0.0, modl=modl, unet=unet, varnet=varnet, device=dev, seed=300 + i)
        res_real.update({"subset": "real_intra_scan_motion", "scan_id": r["scan_id"], "seq": "T1_real_motion", "inter_rep_ssim": inter_rep_ssim})
        rows.append(res_real)

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print("\n================ [GATE 3] M4Raw 零样本跨部位 (Knee -> 0.3T Brain) 汇总 ================")
    for sub_name in ["val_static_real_0.3T", "val_brain_seg_motion"]:
        sub = df[df["subset"] == sub_name]
        print(f"\n--- {sub_name} (n={len(sub)}, Oracle={sub['oracle_ssim'].mean():.4f}, Oracle={sub['oracle_cand'].value_counts().to_dict()}) ---")
        for lbl, col in [("Always-VarNet(Knee)", "varnet"), ("Always-MoCo-VarNet", "moco_varnet"), ("Always-MoDL(Knee)", "modl"), ("Always-UNet(Knee)", "unet"),
                         ("Always-TV-Weak", "tv_weak"), ("Always-TV-Strong", "tv_strong"), ("Always-MoCo-Weak", "moco"), ("Always-MoCo-Strong", "moco_strong"),
                         ("Full-DC", "fulldc"), ("EventMC-PoseFullDC", "ev_pose_fdc"), ("Random-Holdout", "rand"), ("Unaligned-Shot", "unalign"), ("EventMC-MedianShot", "ev_med"), ("Ours", "ours")]:
            extra = f" | 最常选={sub[f'{col}_cand'].value_counts().index[0]}" if f"{col}_cand" in sub else ""
            print(f"  {lbl:22s} | SSIM={sub[f'{col}_ssim'].mean():.4f} | Regret={sub[f'{col}_regret'].mean():.4f}{extra}")

    print("\n================ [GATE 3B] 真实活体运动检测响应 (无运动 validation vs 真实 intra_scan) ================")
    st_r = df[df["subset"] == "val_static_real_0.3T"]
    mo_r = df[df["subset"] == "real_intra_scan_motion"]
    print(f"Static val  (n={len(st_r)}): ours_risk={st_r['ours_s1'].mean():.4f}, unobs={st_r['ours_unobs'].mean():.4f}, est_shift_max={st_r['max_est_shift'].mean():.2f}px")
    print(f"Intra-scan  (n={len(mo_r)}): ours_risk={mo_r['ours_s1'].mean():.4f}, unobs={mo_r['ours_unobs'].mean():.4f}, est_shift_max={mo_r['max_est_shift'].mean():.2f}px | 最常选={mo_r['ours_cand'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
