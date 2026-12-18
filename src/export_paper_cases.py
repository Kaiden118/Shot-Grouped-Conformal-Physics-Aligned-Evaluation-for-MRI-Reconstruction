#!/usr/bin/env python3
"""
Export exact reproducible visual panels & raw arrays for the 5 key MICCAI case studies:
  - Type A (ORIG-6 failure, Shot/Tri catches while GD misses):
      file1000153 (CORPD_FBK, s=17, severe_compound)
      file1001959 (CORPDFS_FBK, s=9, severe_compound)
  - Type B (MISMATCH-2 failure, GD catches while 1D Shot misses):
      file1001191 (CORPDFS_FBK, s=16, mismatch_acs_motion)
  - Type C (MISMATCH-2 high-SSIM success, 1D Shot false-alarms):
      file1002546 (CORPD_FBK, s=8, mismatch_acs_motion)
      file1000108 (CORPD_FBK, s=18, mismatch_2d_rot)
  - Type D (M4Raw 0.3T real intra-scan motion, Shot catches while GD fails):
      scan_id=2022090903 (real_intra_scan_motion, T1_real_motion)

Reuses exact dataset indices and seeds from `exp_r1_failure_ranking.py` and
`exp_r1_m4raw.py` to guarantee bit-exact SSIM and score reproduction.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from fastmri.models import VarNet

from exp_m4raw_cross_domain import make_support_mask_and_shots
from exp_plan_a_core import center_crop, compute_espirit_mps, compute_ssim, estimate_mc_noise_sigma, ifft2c_t
from exp_plan_a_full import estimate_shifts_tv_anchored
from exp_r1_failure_ranking import MISMATCH_REGIMES, compute_image_nr_metrics, run_solver_r1, simulate_scan_r1
from exp_scope_final import ALL_REGIMES, midband_snr_weight


KNEE_CASES = [
    ("A1_orig_tri_catches", "file1000153", 17, "severe_compound"),
    ("A2_orig_corpdfs_tri_catches", "file1001959", 9, "severe_compound"),
    ("B_mismatch_gd_catches", "file1001191", 16, "mismatch_acs_motion"),
    ("C1_mismatch_shot_false_alarm_acs", "file1002546", 8, "mismatch_acs_motion"),
    ("C2_mismatch_shot_false_alarm_2drot", "file1000108", 18, "mismatch_2d_rot"),
]


def _grad_mag(img: np.ndarray) -> np.ndarray:
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    return np.sqrt(gx ** 2 + gy ** 2).astype(np.float32)


def _save_panel(out_png: Path, title: str, gt: np.ndarray, zf: np.ndarray, recon: np.ndarray, grad: np.ndarray, k_fdc: np.ndarray, k_shot: np.ndarray) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warn] matplotlib unavailable ({exc}); raw .npz still saved.")
        return

    err = np.abs(recon - gt)
    vmax_img = float(np.percentile(gt, 99.5)) + 1e-8
    vmax_err = max(float(np.percentile(err, 99.5)), 0.15 * vmax_img)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=200)
    k_fdc_log = np.log1p(k_fdc / (np.median(k_fdc[k_fdc > 0]) + 1e-12)) if np.any(k_fdc > 0) else k_fdc
    k_shot_log = np.log1p(k_shot / (np.median(k_shot[k_shot > 0]) + 1e-12)) if np.any(k_shot > 0) else k_shot
    panels = [
        (axes[0, 0], np.flipud(gt), "Clean Reference (SENSE)", "gray", 0, vmax_img),
        (axes[0, 1], np.flipud(zf), "Corrupted Zero-Filled", "gray", 0, vmax_img),
        (axes[0, 2], np.flipud(recon), "Motion-VarNet Recon", "gray", 0, vmax_img),
        (axes[0, 3], np.flipud(err), "|Recon - GT| Error", "inferno", 0, vmax_err),
        (axes[1, 0], np.flipud(grad), "Image Gradient |∇x|", "magma", 0, float(np.percentile(grad, 99.5)) + 1e-8),
        (axes[1, 1], k_fdc_log, "Full-DC k-Residual (log)", "viridis", None, None),
        (axes[1, 2], k_shot_log, "Shot-Holdout k-Residual (log)", "viridis", None, None),
    ]
    for ax, arr, subtitle, cmap, vmin, vmax in panels:
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto" if "Residual" in subtitle else "equal")
        ax.set_title(subtitle, fontsize=10)
        ax.axis("off")
        if cmap in ("inferno", "magma", "viridis"):
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[1, 3].axis("off")
    axes[1, 3].text(0.05, 0.5, title.replace(" | ", "\n"), fontsize=9.5, va="center", ha="left", family="monospace")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def export_knee_cases(splits_path: Path, varnet: VarNet, motion_varnet: VarNet, dev: torch.device, out_dir: Path) -> None:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    te_vols: List[str] = splits["test_unseen"]
    id_to_path: Dict[str, str] = splits["id_to_path"]
    all_regimes = ALL_REGIMES + MISMATCH_REGIMES
    reg_names = [c["name"] for c in all_regimes]
    n_shots = 4

    for tag, fid, expected_slice, reg_name in KNEE_CASES:
        if fid not in te_vols:
            print(f"[Skip] {fid} not in test_unseen")
            continue
        v_idx = te_vols.index(fid)
        r_idx = reg_names.index(reg_name)
        cfg = all_regimes[r_idx]
        seed = 13000 + v_idx * 100 + r_idx

        with h5py.File(id_to_path[fid], "r") as hf:
            full_k = hf["kspace"][expected_slice].astype(np.complex64)
            seq = str(hf.attrs.get("acquisition", "unknown"))

        _, h, w = full_k.shape
        n_low = max(4, int(round(w * 0.08)))
        pad = (w - n_low + 1) // 2
        gt_acs = np.zeros(w, dtype=bool)
        gt_acs[pad : pad + n_low] = True
        mps_gt = compute_espirit_mps(full_k, gt_acs, dev)
        with torch.no_grad():
            gt_sense = center_crop(
                torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(full_k).to(dev)), dim=0)).cpu().numpy(),
                (320, 320),
            ).astype(np.float32)

        sim = simulate_scan_r1(full_k, cfg, n_shots=n_shots, seed=seed, device=dev)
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
            zf_img = center_crop(torch.abs(torch.sum(torch.conj(mps_t) * ifft2c_t(kt), dim=0)).cpu().numpy(), (320, 320)).astype(np.float32)
            xf, kf = run_solver_r1("motion_varnet", kt, mt, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None)
            recon = center_crop(torch.abs(xf).cpu().numpy(), (320, 320)).astype(np.float32)
            ssim_val = compute_ssim(recon, gt_sense)
            ge, _ = compute_image_nr_metrics(recon)
            k_fdc_map = torch.sqrt(torch.mean(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2, dim=0)).cpu().numpy().astype(np.float32)
            fdc_val = float(torch.sum(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2).item() / norm_k)

            k_shot_map = np.zeros((h, w), dtype=np.float32)
            sc_ours, tot_mid = 0.0, 1e-12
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
                _, kf_cv = run_solver_r1("motion_varnet", ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None)
                diff_al = torch.abs(kf_cv[:, :, ct] * rg - yv) ** 2
                tot_mid += float(torch.sum((wm[None] ** 2) * (torch.abs(yv) ** 2)).item())
                sc_ours += float(torch.sum((wm[None] ** 2) * diff_al).item())
                k_shot_map[:, gc] = torch.sqrt(torch.mean((wm[None] ** 2) * diff_al, dim=0)).cpu().numpy().astype(np.float32)

        ours_val = sc_ours / tot_mid
        grad_map = _grad_mag(recon)
        title = f"{tag} | {fid} ({seq}, s={expected_slice}, {reg_name})\nMotion-VarNet SSIM={ssim_val:.4f} | GradEnt={ge:.4f} | FullDC={fdc_val:.4f} | ShotOurs={ours_val:.4f}"
        print(f"[Knee] {title.replace(chr(10), ' | ')}")

        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / f"{tag}_{fid}.npz",
            gt=gt_sense, zf=zf_img, recon=recon, grad=grad_map, k_fdc=k_fdc_map, k_shot=k_shot_map,
            ssim=ssim_val, grad_entropy=ge, fulldc=fdc_val, ours=ours_val,
        )
        _save_panel(out_dir / f"{tag}_{fid}.png", title, gt_sense, zf_img, recon, grad_map, k_fdc_map, k_shot_map)


def export_m4raw_case(m4raw_dir: Path, varnet: VarNet, motion_varnet: VarNet, dev: torch.device, out_dir: Path, target_scan: str = "2022090903") -> None:
    t1_df = pd.read_csv(m4raw_dir / "metadata/T1_manifest.tsv", sep="\t")
    mo_df = t1_df[t1_df["participant_split"] == "motion_intra_scan"]
    n_shots = 4
    for i, (_, r) in enumerate(mo_df.iterrows()):
        if str(r["scan_id"]) != target_scan:
            continue
        p1, p2 = m4raw_dir / r["h5_rep01"], m4raw_dir / r["h5_rep02"]
        with h5py.File(p1, "r") as h1, h5py.File(p2, "r") as h2:
            s_idx = h1["kspace"].shape[0] // 2
            k1 = h1["kspace"][s_idx].astype(np.complex64)
            k2 = h2["kspace"][s_idx].astype(np.complex64)
            rss1, rss2 = h1["reconstruction_rss"][s_idx].astype(np.float32), h2["reconstruction_rss"][s_idx].astype(np.float32)

        inter_rep_ssim = compute_ssim(rss1, rss2)
        _, h, w = k1.shape
        mask_np, acs_1d, shot_ids, _ = make_support_mask_and_shots(k1, accel=3.0, n_shots=n_shots, etl=0, seed=300 + i)
        k_meas = (k1 * mask_np[None]).astype(np.complex64)
        mps_t = compute_espirit_mps(k_meas, acs_1d, dev)
        mps_2 = compute_espirit_mps(k2, acs_1d, dev)
        crop_sz = (min(320, h), min(320, w))

        kt = torch.from_numpy(k_meas).to(dev)
        mt = torch.from_numpy(mask_np).to(dev)
        norm_k = float(torch.sum(torch.abs(kt) ** 2).item()) + 1e-12
        with torch.no_grad():
            rep2_img = center_crop(torch.abs(torch.sum(torch.conj(mps_2) * ifft2c_t(torch.from_numpy(k2).to(dev)), dim=0)).cpu().numpy(), crop_sz).astype(np.float32)
            zf_img = center_crop(torch.abs(torch.sum(torch.conj(mps_t) * ifft2c_t(kt), dim=0)).cpu().numpy(), crop_sz).astype(np.float32)
            xf, kf = run_solver_r1("motion_varnet", kt, mt, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None)
            recon = center_crop(torch.abs(xf).cpu().numpy(), crop_sz).astype(np.float32)
            ge, _ = compute_image_nr_metrics(recon)
            k_fdc_map = torch.sqrt(torch.mean(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2, dim=0)).cpu().numpy().astype(np.float32)
            fdc_val = float(torch.sum(torch.abs(kf * mt.unsqueeze(0) - kt) ** 2).item() / norm_k)

            k_shot_map = np.zeros((h, w), dtype=np.float32)
            sc_now, tot_raw = 0.0, 1e-12
            for g in range(n_shots):
                gc = np.where(shot_ids == g)[0]
                if len(gc) == 0:
                    continue
                ct = torch.as_tensor(gc, device=dev, dtype=torch.long)
                mtr = mt.clone()
                mtr[:, ct] = 0.0
                ktr = kt * mtr.unsqueeze(0)
                yv = kt[:, :, ct]
                _, kf_cv = run_solver_r1("motion_varnet", ktr, mtr, mps_t, acs_1d, shot_ids, varnet, motion_varnet, None)
                diff = torch.abs(kf_cv[:, :, ct] - yv) ** 2
                tot_raw += float(torch.sum(torch.abs(yv) ** 2).item())
                sc_now += float(torch.sum(diff).item())
                k_shot_map[:, gc] = torch.sqrt(torch.mean(diff, dim=0)).cpu().numpy().astype(np.float32)

        shot_val = sc_now / tot_raw
        grad_map = _grad_mag(recon)
        title = f"D_m4raw_real_motion | scan={target_scan} (T1_real_motion, mid={s_idx})\ninter_rep_ssim={inter_rep_ssim:.4f} | GradEnt={ge:.4f} | FullDC={fdc_val:.4f} | ShotNoW={shot_val:.4f}"
        print(f"[M4Raw] {title.replace(chr(10), ' | ')}")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / f"D_m4raw_{target_scan}.npz",
            gt=rep2_img, zf=zf_img, recon=recon, grad=grad_map, k_fdc=k_fdc_map, k_shot=k_shot_map,
            inter_rep_ssim=inter_rep_ssim, grad_entropy=ge, fulldc=fdc_val, shot_now=shot_val,
        )
        _save_panel(out_dir / f"D_m4raw_{target_scan}.png", title, rep2_img, zf_img, recon, grad_map, k_fdc_map, k_shot_map)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_r1_clean.json"))
    parser.add_argument("--m4raw-dir", type=Path, default=Path("/scratch1/zechuanl/m4raw"))
    parser.add_argument("--varnet-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    parser.add_argument("--motion-varnet-ckpt", type=Path, default=Path("outputs/checkpoints/motion_varnet.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/paper_cases"))
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    varnet.load_state_dict(torch.load(args.varnet_ckpt, map_location=dev, weights_only=True)["model"])
    varnet.eval()

    motion_varnet = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(dev)
    motion_varnet.load_state_dict(torch.load(args.motion_varnet_ckpt, map_location=dev, weights_only=True)["model"])
    motion_varnet.eval()

    export_knee_cases(args.splits, varnet, motion_varnet, dev, args.out_dir)
    if args.m4raw_dir.exists():
        export_m4raw_case(args.m4raw_dir, varnet, motion_varnet, dev, args.out_dir)
    print(f"\nDone! Visual panels & raw .npz saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
