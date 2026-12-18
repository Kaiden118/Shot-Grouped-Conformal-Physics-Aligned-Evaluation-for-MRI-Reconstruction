#!/usr/bin/env python3
"""
Controlled Single-Factor Mechanism Sweeps for MICCAI (addresses W3 & P1):

Holds identical MRI slices (`blind_confirm`, n=50 vols), identical random undersampling mask
(accel=4.0), zero additive noise (noise_rel=0.0), identical corrupted shot fraction (50%),
and identical per-shot readout translations (std=4.5 px) constant while varying ONE physical
factor at a time:
  - Sweep A (2D Rotation Mismatch):   rot_deg in {0.0, 1.5, 3.0, 5.0} deg (etl=3, acs=0)
  - Sweep B (ACS Anchor Corruption):  acs_px  in {0.0, 1.0, 2.0, 3.5} px  (etl=3, rot=0)
  - Sweep C (Shot Coherence / ETL):   etl     in {1, 2, 3, 6}             (rot=0, acs=0)

Evaluates frozen `GD = 0.5*(z_grad + z_fdc)`, `Dual = 0.5*(z_shot + z_grad)`,
`Tri = (z_shot + z_grad + z_fdc)/3`, and `TriRand = (z_rand + z_grad + z_fdc)/3`
(with z-normalization frozen on `15` `calib_only` volumes from `r1_knee_clean_99.csv`)
across `motion_varnet`, `moco_varnet`, and optional pretrained external NYU `VarNet`
(`--nyu-ckpt`).
"""

import argparse
import json
import random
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
    compute_espirit_mps,
    compute_ssim,
    estimate_mc_noise_sigma,
    fft2c_t,
    ifft2c_t,
    make_mask_and_interleaved_shots,
    pick_lesion_slice_and_boxes,
)
from exp_plan_a_full import estimate_shifts_tv_anchored
from exp_r1_failure_ranking import _clustered_aurc_ci, _rc_metrics, _spearman_fail, compute_image_nr_metrics, run_solver_r1
from exp_scope_final import midband_snr_weight
from train_varnet_mc import varnet_forward_complex


CONTROLLED_CONDITIONS = [
    {"name": "base_etl3", "etl": 3, "rot_deg": 0.0, "acs_px": 0.0, "sweep": "shared_base"},
    {"name": "rot_1.5", "etl": 3, "rot_deg": 1.5, "acs_px": 0.0, "sweep": "rotation"},
    {"name": "rot_3.0", "etl": 3, "rot_deg": 3.0, "acs_px": 0.0, "sweep": "rotation"},
    {"name": "rot_5.0", "etl": 3, "rot_deg": 5.0, "acs_px": 0.0, "sweep": "rotation"},
    {"name": "acs_1.0", "etl": 3, "rot_deg": 0.0, "acs_px": 1.0, "sweep": "acs_motion"},
    {"name": "acs_2.0", "etl": 3, "rot_deg": 0.0, "acs_px": 2.0, "sweep": "acs_motion"},
    {"name": "acs_3.5", "etl": 3, "rot_deg": 0.0, "acs_px": 3.5, "sweep": "acs_motion"},
    {"name": "etl_1", "etl": 1, "rot_deg": 0.0, "acs_px": 0.0, "sweep": "etl"},
    {"name": "etl_2", "etl": 2, "rot_deg": 0.0, "acs_px": 0.0, "sweep": "etl"},
    {"name": "etl_6", "etl": 6, "rot_deg": 0.0, "acs_px": 0.0, "sweep": "etl"},
]


def load_nyu_varnet(ckpt_path: Path, dev: torch.device) -> VarNet:
    """Load an external pretrained fastMRI VarNet checkpoint, auto-detecting num_cascades."""
    raw = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = raw.get("state_dict", raw.get("model", raw))
    cleaned = {}
    for k, v in sd.items():
        nk = k
        for pfx in ("varnet.", "model."):
            if nk.startswith(pfx):
                nk = nk[len(pfx) :]
        cleaned[nk] = v
    c_ids = [int(k.split(".")[1]) for k in cleaned if k.startswith("cascades.") and k.split(".")[1].isdigit()]
    n_casc = (max(c_ids) + 1) if c_ids else 12
    model = VarNet(num_cascades=n_casc, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    print(f"Loaded external pretrained VarNet ({n_casc} cascades) from {ckpt_path}", flush=True)
    return model


def simulate_controlled_scan(
    full_k_mc: np.ndarray,
    etl: int,
    rot_deg: float,
    acs_px: float,
    base_seed: int,
    device: torch.device,
    n_shots: int = 4,
    accel: float = 4.0,
    std_x: float = 4.5,
) -> Dict:
    """Single-factor simulator: identical mask_2d and identical per-shot x-translations across sweeps."""
    _, h, w = full_k_mc.shape
    base = make_mask_and_interleaved_shots((h, w), accel=accel, mode="random", n_shots=n_shots, seed=base_seed)
    mask_2d, acs_1d, _ = base

    shot_ids = np.full(w, -1, dtype=np.int32)
    non_acs = np.where((mask_2d[0] > 0.5) & (~acs_1d))[0]
    for rank, col in enumerate(non_acs):
        shot_ids[col] = int((rank // max(1, etl)) % n_shots)

    rng = np.random.default_rng(base_seed + 13)
    sids = [int(s) for s in range(n_shots) if np.any(shot_ids == s)]
    cor_s = set(rng.choice(sids, size=min(max(1, int(round(len(sids) * 0.5))), len(sids)), replace=False).tolist())
    shot_x = {s: float(rng.normal(0.0, std_x)) for s in sids}
    shot_sign = {s: float(rng.choice([-1.0, 1.0])) for s in sids}
    acs_sign = float(rng.choice([-1.0, 1.0]))

    fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    km = full_k_mc.copy()

    if abs(rot_deg) > 1e-6:
        with torch.no_grad():
            x_mc = ifft2c_t(torch.from_numpy(full_k_mc).to(device))
            x_ri = torch.cat([x_mc.real, x_mc.imag], dim=0).unsqueeze(0)
            c = full_k_mc.shape[0]
            for s in cor_s:
                rad = np.deg2rad(shot_sign[s] * float(rot_deg))
                ca, sa = float(np.cos(rad)), float(np.sin(rad))
                theta = torch.tensor([[[ca, -sa * (h / w), 0.0], [sa * (w / h), ca, 0.0]]], dtype=torch.float32, device=device)
                grid = F.affine_grid(theta, x_ri.size(), align_corners=False)
                rot_ri = F.grid_sample(x_ri, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                k_rot = fft2c_t(torch.complex(rot_ri[:c], rot_ri[c:])).cpu().numpy()
                cols = np.where(shot_ids == s)[0]
                km[:, :, cols] = k_rot[:, :, cols] * np.exp(-1j * 2.0 * np.pi * shot_x[s] * fe)[None, :, None].astype(np.complex64)
    else:
        for s in cor_s:
            cols = np.where(shot_ids == s)[0]
            km[:, :, cols] *= np.exp(-1j * 2.0 * np.pi * shot_x[s] * fe)[None, :, None].astype(np.complex64)

    if abs(acs_px) > 1e-6:
        acs_cols = np.where(acs_1d)[0]
        if len(acs_cols) >= 4:
            moved_acs = acs_cols[len(acs_cols) // 2 :]
            km[:, :, moved_acs] *= np.exp(-1j * 2.0 * np.pi * (acs_sign * float(acs_px)) * fe)[None, :, None].astype(np.complex64)

    return {
        "k_meas": (km * mask_2d[None]).astype(np.complex64),
        "mask_2d": mask_2d,
        "acs_1d": acs_1d,
        "shot_ids": shot_ids,
    }


def _run_model(mname: str, k_in: torch.Tensor, mask_in: torch.Tensor, mps: torch.Tensor, acs_1d: np.ndarray, shot_ids: np.ndarray, varnet: VarNet, motion_varnet: VarNet, nyu_varnet: Optional[VarNet], cache: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    if mname == "nyu_varnet":
        assert nyu_varnet is not None
        m1d = (mask_in[0] > 0.5).view(1, 1, 1, k_in.shape[-1], 1)
        kp, xc = varnet_forward_complex(nyu_varnet, k_in.unsqueeze(0), m1d)
        return xc.squeeze(0), kp.squeeze(0)
    return run_solver_r1(mname, k_in, mask_in, mps, acs_1d, shot_ids, varnet, motion_varnet, None, cache)


def analyze_controlled_csv(df: pd.DataFrame, models: List[str], calib_csv: Optional[Path]) -> None:
    df_cal_norm = None
    if calib_csv is not None and calib_csv.exists():
        d_full = pd.read_csv(calib_csv)
        cal_all = d_full[d_full["split"] == "calib_only"]
        cal_vols = sorted(cal_all["file"].astype(str).unique())
        rng = random.Random(42)
        rng.shuffle(cal_vols)
        df_cal_norm = cal_all[cal_all["file"].astype(str).isin(set(cal_vols[:15]))]

    print("\n================ [CONTROLLED MECHANISM DOSE-RESPONSE SUMMARY] ================")
    for m in models:
        if f"{m}_ssim" not in df.columns:
            continue
        ref_df = df_cal_norm if (df_cal_norm is not None and f"{m}_ours" in df_cal_norm.columns) else df[df["condition"] == "base_etl3"]
        mu_o, sd_o = float(ref_df[f"{m}_ours"].mean()), max(float(ref_df[f"{m}_ours"].std(ddof=0)), 1e-12)
        mu_ra, sd_ra = float(ref_df[f"{m}_random_aligned_mid"].mean()), max(float(ref_df[f"{m}_random_aligned_mid"].std(ddof=0)), 1e-12)
        mu_g, sd_g = float(ref_df[f"{m}_img_grad_entropy"].mean()), max(float(ref_df[f"{m}_img_grad_entropy"].std(ddof=0)), 1e-12)
        mu_f, sd_f = float(ref_df[f"{m}_fulldc"].mean()), max(float(ref_df[f"{m}_fulldc"].std(ddof=0)), 1e-12)

        print(f"\n--- Model: {m} (z-norm source: {'15 calib_only vols' if df_cal_norm is not None and f'{m}_ours' in df_cal_norm.columns else 'base_etl3'}) ---")
        print(f"  {'Condition':12s} | {'Sweep':11s} | {'SSIM':6s} | {'Fail%':5s} | {'Grad':6s} | {'FullDC':6s} | {'Shot':6s} | {'GD':6s} | {'Dual':6s} | {'Tri':6s} | {'TriRand':7s} | {'Tri - GD (95% CI)':24s}")
        for cond in CONTROLLED_CONDITIONS:
            sub = df[df["condition"] == cond["name"]].copy().reset_index(drop=True)
            if sub.empty:
                continue
            tgt = sub[f"{m}_ssim"].to_numpy()
            zo = (sub[f"{m}_ours"].to_numpy() - mu_o) / sd_o
            zra = (sub[f"{m}_random_aligned_mid"].to_numpy() - mu_ra) / sd_ra
            zg = (sub[f"{m}_img_grad_entropy"].to_numpy() - mu_g) / sd_g
            zf = (sub[f"{m}_fulldc"].to_numpy() - mu_f) / sd_f
            gd = 0.5 * zg + 0.5 * zf
            dual = 0.5 * zo + 0.5 * zg
            tri = (zo + zg + zf) / 3.0
            trir = (zra + zg + zf) / 3.0
            pt, lo, hi = _clustered_aurc_ci(sub, tri, gd, tgt, n_boot=2000, seed=42)
            print(
                f"  {cond['name']:12s} | {cond['sweep']:11s} | {tgt.mean():.4f} | {(tgt < 0.75).mean()*100:4.1f}% | "
                f"{_rc_metrics(sub[f'{m}_img_grad_entropy'].to_numpy(), tgt)['aurc']:.4f} | "
                f"{_rc_metrics(sub[f'{m}_fulldc'].to_numpy(), tgt)['aurc']:.4f} | "
                f"{_rc_metrics(sub[f'{m}_ours'].to_numpy(), tgt)['aurc']:.4f} | "
                f"{_rc_metrics(gd, tgt)['aurc']:.4f} | {_rc_metrics(dual, tgt)['aurc']:.4f} | "
                f"{_rc_metrics(tri, tgt)['aurc']:.4f} | {_rc_metrics(trir, tgt)['aurc']:.4f}  | "
                f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Single-Factor Mechanism Sweeps.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits_p2_blind.json"))
    parser.add_argument("--eval-split", type=str, default="blind_confirm")
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--varnet-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    parser.add_argument("--motion-varnet-ckpt", type=Path, default=Path("outputs/checkpoints/motion_varnet.pt"))
    parser.add_argument("--nyu-ckpt", type=Path, default=None, help="Optional pretrained external NYU fastMRI VarNet checkpoint.")
    parser.add_argument("--calib-csv", type=Path, default=Path("outputs/r1_knee_clean_99.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/controlled_mechanism_blind50.csv"))
    parser.add_argument("--analyze-only", type=Path, default=None)
    args = parser.parse_args()

    models = ["motion_varnet", "moco_varnet"]
    if args.nyu_ckpt is not None and args.nyu_ckpt.exists():
        models.append("nyu_varnet")

    if args.analyze_only is not None:
        df = pd.read_csv(args.analyze_only)
        av_models = [m for m in ("motion_varnet", "moco_varnet", "nyu_varnet") if f"{m}_ssim" in df.columns]
        analyze_controlled_csv(df, av_models, args.calib_csv)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    varnet.load_state_dict(torch.load(args.varnet_ckpt, map_location=dev, weights_only=True)["model"])
    varnet.eval()

    motion_varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    motion_varnet.load_state_dict(torch.load(args.motion_varnet_ckpt, map_location=dev, weights_only=True)["model"])
    motion_varnet.eval()

    nyu_varnet = load_nyu_varnet(args.nyu_ckpt, dev) if (args.nyu_ckpt and args.nyu_ckpt.exists()) else None

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    vol_ids = splits[args.eval_split]
    id_to_path = splits["id_to_path"]
    df_csv = pd.read_csv(args.knee_csv)
    fcol = "file" if "file" in df_csv.columns else df_csv.columns[0]

    rows = []
    n_shots = 4
    seed_base = 30000

    for v_idx, fid in enumerate(vol_ids):
        df_f = df_csv[df_csv[fcol].astype(str) == fid]
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
            seq = str(hf.attrs.get("acquisition", "unknown"))
            s_idx, _ = pick_lesion_slice_and_boxes(df_f, k_vol.shape[0])
            gt_rss = center_crop(hf["reconstruction_rss"][s_idx].astype(np.float32), (320, 320)) if "reconstruction_rss" in hf else None
        full_k = k_vol[s_idx].astype(np.complex64)
        _, h, w = full_k.shape
        n_low = max(4, int(round(w * 0.08)))
        pad = (w - n_low + 1) // 2
        gt_acs = np.zeros(w, dtype=bool)
        gt_acs[pad : pad + n_low] = True
        mps_gt = compute_espirit_mps(full_k, gt_acs, dev)
        with torch.no_grad():
            gt_sense = center_crop(torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(full_k).to(dev)), dim=0)).cpu().numpy(), (320, 320)).astype(np.float32)

        for cond in CONTROLLED_CONDITIONS:
            sim = simulate_controlled_scan(
                full_k, etl=cond["etl"], rot_deg=cond["rot_deg"], acs_px=cond["acs_px"],
                base_seed=seed_base + v_idx * 100, device=dev, n_shots=n_shots,
            )
            k_meas_np, mask_np, acs_1d, shot_ids = sim["k_meas"], sim["mask_2d"], sim["acs_1d"], sim["shot_ids"]
            mps_t = compute_espirit_mps(k_meas_np, acs_1d, dev)
            sigma_c = estimate_mc_noise_sigma(k_meas_np, mask_np)
            kt = torch.from_numpy(k_meas_np).to(dev)
            mt = torch.from_numpy(mask_np).to(dev)
            fe = torch.linspace(-0.5, 0.5, h, device=dev, dtype=torch.float32)
            norm_k = float(torch.sum(torch.abs(kt) ** 2).item()) + 1e-12

            with torch.no_grad():
                _, shared_shifts = estimate_shifts_tv_anchored(kt, mt, mps_t, acs_1d, shot_ids)
                w_mid = midband_snr_weight(kt, mt, sigma_c)

            row: Dict = {
                "file": fid, "seq": seq, "slice": s_idx,
                "condition": cond["name"], "sweep": cond["sweep"],
                "etl": cond["etl"], "rot_deg": cond["rot_deg"], "acs_px": cond["acs_px"],
                "max_est_shift": max((abs(float(v)) for v in shared_shifts.values()), default=0.0),
            }

            fc_cache = {}
            for mname in models:
                with torch.no_grad():
                    xf, kf = _run_model(mname, kt, mt, mps_t, acs_1d, shot_ids, varnet, motion_varnet, nyu_varnet, fc_cache)
                    p320 = center_crop(torch.abs(xf).cpu().numpy(), (320, 320)).astype(np.float32)
                    row[f"{mname}_ssim"] = compute_ssim(p320, gt_sense)
                    row[f"{mname}_ssim_rss"] = compute_ssim(p320, gt_rss) if gt_rss is not None else float("nan")
                    row[f"{mname}_img_grad_entropy"] = compute_image_nr_metrics(p320)[0]
                    row[f"{mname}_fulldc"] = float(torch.sum(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2).item() / norm_k)

            # Random-aligned holdout folds (for Tri vs TriRand check per condition)
            non_acs_cols = np.where((mask_np[0] > 0.5) & (~acs_1d))[0]
            rand_folds = np.array_split(np.random.default_rng(seed_base + v_idx * 100 + 777).permutation(non_acs_cols), n_shots)
            sc_rand = {m: 0.0 for m in models}
            tot_r = 1e-12
            for fc in rand_folds:
                if len(fc) == 0:
                    continue
                ct = torch.as_tensor(fc, device=dev, dtype=torch.long)
                mtr = mt.clone()
                mtr[:, ct] = 0.0
                ktr = kt * mtr.unsqueeze(0)
                yv = kt[:, :, ct]
                wm = w_mid[:, ct]
                f_sh = torch.as_tensor([shared_shifts.get(int(shot_ids[int(c)]), 0.0) for c in fc], device=dev, dtype=torch.float32)
                rg_r = torch.exp(-1j * 2.0 * np.pi * fe[:, None] * f_sh[None, :]).to(torch.complex64).unsqueeze(0)
                tot_r += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                cvc = {}
                for mname in models:
                    with torch.no_grad():
                        kp = _run_model(mname, ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, nyu_varnet, cvc)[1][:, :, ct]
                        sc_rand[mname] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp * rg_r - yv) ** 2)).item())

            # Shot-grouped holdout folds
            sc_ours = {m: 0.0 for m in models}
            tot_s = 1e-12
            for g in range(n_shots):
                gc = np.where(shot_ids == g)[0]
                if len(gc) == 0:
                    continue
                ct = torch.as_tensor(gc, device=dev, dtype=torch.long)
                mtr = mt.clone()
                mtr[:, ct] = 0.0
                ktr = kt * mtr.unsqueeze(0)
                yv = kt[:, :, ct]
                wm = w_mid[:, ct]
                rg = torch.exp(-1j * 2.0 * np.pi * shared_shifts.get(g, 0.0) * fe).to(torch.complex64)[None, :, None]
                tot_s += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                cvc = {}
                for mname in models:
                    with torch.no_grad():
                        kp = _run_model(mname, ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, nyu_varnet, cvc)[1][:, :, ct]
                        sc_ours[mname] += float(torch.sum((wm[None] ** 2) * (torch.abs(kp * rg - yv) ** 2)).item())

            for mname in models:
                row[f"{mname}_ours"] = sc_ours[mname] / tot_s
                row[f"{mname}_random_aligned_mid"] = sc_rand[mname] / tot_r
            rows.append(row)

        if (v_idx + 1) % 5 == 0 or (v_idx + 1) == len(vol_ids):
            print(f"[Controlled] {v_idx + 1}/{len(vol_ids)}", flush=True)

    df_out = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)
    print(f"Saved controlled sweeps -> {args.out_csv}", flush=True)
    analyze_controlled_csv(df_out, models, args.calib_csv)


if __name__ == "__main__":
    main()
