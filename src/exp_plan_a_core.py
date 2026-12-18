import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity as ssim


CANDIDATES = [
    "zf_sense",
    "cg_sense_reg",
    "fista_tv_weak",
    "fista_tv_strong",
    "moco_tv_weak",
    "moco_tv_strong",
]

REGIMES = [
    {"name": "static_clean", "accel": 4.0, "mode": "random", "motion_std": 0.0, "corrupt_frac": 0.0, "noise_rel": 0.0},
    {"name": "sparse_motion", "accel": 4.0, "mode": "equispaced", "motion_std": 4.0, "corrupt_frac": 0.50, "noise_rel": 0.0},
    {"name": "jitter_motion", "accel": 4.0, "mode": "random", "motion_std": 4.5, "corrupt_frac": 1.00, "noise_rel": 0.0},
    {"name": "severe_compound", "accel": 6.0, "mode": "random", "motion_std": 8.0, "corrupt_frac": 0.75, "noise_rel": 0.08},
]


def fft2c_t(img: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(img, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )


def ifft2c_t(kspace: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )


def center_crop(arr: np.ndarray, shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    h, w = arr.shape[-2], arr.shape[-1]
    th, tw = shape
    h0 = max(0, (h - th) // 2)
    w0 = max(0, (w - tw) // 2)
    return arr[..., h0 : h0 + th, w0 : w0 + tw]


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    dr = float(gt.max() - gt.min()) + 1e-8
    return float(ssim(gt, pred, data_range=dr))


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    dr = float(gt.max() - gt.min()) + 1e-8
    mse = float(np.mean((pred - gt) ** 2))
    return float(20.0 * np.log10(dr / (np.sqrt(mse) + 1e-12)))


def make_mask_and_interleaved_shots(
    shape: Tuple[int, int], accel: float, mode: str, n_shots: int = 4, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = shape
    n_low = max(4, int(round(w * 0.08)))
    pad = (w - n_low + 1) // 2
    acs_1d = np.zeros(w, dtype=bool)
    acs_1d[pad : pad + n_low] = True

    m1d = np.zeros(w, dtype=np.float32)
    m1d[acs_1d] = 1.0
    if mode == "equispaced":
        step = max(1, int(round(accel)))
        m1d[int(rng.integers(0, step)) :: step] = 1.0
    else:
        prob = max(0.0, min(1.0, (w / accel - n_low) / max(1, w - n_low)))
        m1d[rng.random(w) < prob] = 1.0

    mask_2d = np.broadcast_to(m1d[None, :], (h, w)).copy()
    shot_ids = np.full(w, -1, dtype=np.int32)
    non_acs_cols = np.where((m1d > 0.5) & (~acs_1d))[0]
    for rank, col in enumerate(non_acs_cols):
        shot_ids[col] = int(rank % n_shots)
    return mask_2d, acs_1d, shot_ids


def compute_espirit_mps(k_meas: np.ndarray, acs_1d: np.ndarray, device: torch.device) -> torch.Tensor:
    c, h, w = k_meas.shape
    calib_w = max(8, int(np.sum(acs_1d)))
    ch, cw = min(24, calib_w), min(24, calib_w)
    h0, w0 = h // 2 - ch // 2, w // 2 - cw // 2
    with torch.no_grad():
        k_acs = np.zeros_like(k_meas)
        k_acs[:, :, acs_1d] = k_meas[:, :, acs_1d]
        cal = torch.from_numpy(k_acs[:, h0 : h0 + ch, w0 : w0 + cw]).to(device)
        mat = cal.unfold(1, 6, 1).unfold(2, 6, 1).permute(1, 2, 0, 3, 4).reshape(-1, c * 36)
        _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
        v_sig = vh[s_vals > 0.02 * s_vals[0]].reshape(-1, c, 6, 6)
        ker = torch.conj(torch.flip(v_sig, dims=(-2, -1)))
        pad_k = torch.zeros((ker.shape[0], c, h, w), dtype=torch.complex64, device=device)
        kh0, kw0 = h // 2 - 3, w // 2 - 3
        pad_k[:, :, kh0 : kh0 + 6, kw0 : kw0 + 6] = ker
        img_ker = (ifft2c_t(pad_k) * float(np.sqrt(h * w) / 6.0)).permute(2, 3, 0, 1)
        g_mat = torch.einsum("hwmc,hwmd->hwcd", img_ker.conj(), img_ker)
        v = torch.ones((h, w, c, 1), dtype=torch.complex64, device=device) / float(np.sqrt(c))
        for _ in range(30):
            v = g_mat @ v
            lam = torch.linalg.norm(v, dim=2, keepdim=True)
            v = v / torch.clamp(lam, min=1e-12)
        mps = v.squeeze(-1).permute(2, 0, 1)
        mps = mps * torch.exp(-1j * torch.angle(mps[0:1]))
        rss = torch.sqrt(torch.sum(torch.abs(mps) ** 2, dim=0, keepdim=True))
        return torch.where(rss > 1e-8, mps / torch.clamp(rss, min=1e-8), torch.zeros_like(mps))


def simulate_scan(full_k_mc: np.ndarray, cfg: Dict, n_shots: int = 4, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    _, h, w = full_k_mc.shape
    mask_2d, acs_1d, shot_ids = make_mask_and_interleaved_shots(
        (h, w), accel=cfg["accel"], mode=cfg["mode"], n_shots=n_shots, seed=seed
    )
    fe_coords = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    unique_shots = [int(s) for s in range(n_shots) if np.any(shot_ids == s)]
    n_corrupt = int(round(len(unique_shots) * cfg["corrupt_frac"])) if cfg["motion_std"] > 0 else 0
    corrupt_shots = (
        set(rng.choice(unique_shots, size=min(n_corrupt, len(unique_shots)), replace=False).tolist())
        if n_corrupt > 0
        else set()
    )

    k_motion = full_k_mc.copy()
    true_shifts = {sid: 0.0 for sid in unique_shots}
    for sid in unique_shots:
        if sid in corrupt_shots:
            s_px = float(rng.normal(0.0, cfg["motion_std"]))
            true_shifts[sid] = s_px
            ramp = np.exp(-1j * 2.0 * np.pi * s_px * fe_coords).astype(np.complex64)
            cols = np.where(shot_ids == sid)[0]
            k_motion[:, :, cols] *= ramp[None, :, None]

    if cfg["noise_rel"] > 0:
        rms = float(np.sqrt(np.mean(np.abs(k_motion) ** 2))) + 1e-12
        sigma_ri = (cfg["noise_rel"] * rms) / np.sqrt(2.0)
        noise = (rng.normal(0.0, sigma_ri, k_motion.shape) + 1j * rng.normal(0.0, sigma_ri, k_motion.shape)).astype(np.complex64)
        k_motion = k_motion + noise

    k_meas = (k_motion * mask_2d[None, :, :]).astype(np.complex64)
    return {
        "k_meas": k_meas,
        "mask_2d": mask_2d,
        "acs_1d": acs_1d,
        "shot_ids": shot_ids,
        "true_shifts": true_shifts,
    }


def estimate_mc_noise_sigma(k_meas: np.ndarray, mask_2d: np.ndarray) -> float:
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


def cg_sense_gpu(k_in: torch.Tensor, mask: torch.Tensor, mps: torch.Tensor, lamda: float = 0.05, max_iter: int = 15) -> torch.Tensor:
    scale = torch.max(torch.abs(torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=0))) + 1e-12
    k_n = k_in / scale

    def fwd(x: torch.Tensor) -> torch.Tensor:
        return fft2c_t(mps * x.unsqueeze(0)) * mask.unsqueeze(0)

    def adj(y: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.conj(mps) * ifft2c_t(y * mask.unsqueeze(0)), dim=0)

    b = adj(k_n)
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
    return x * scale


def fista_tv_mc_gpu(k_in: torch.Tensor, mask: torch.Tensor, mps: torch.Tensor, lamda: float = 2e-3, max_iter: int = 25) -> torch.Tensor:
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
        px, py = dx / denom, dy / denom
        div_x = torch.zeros_like(x)
        div_y = torch.zeros_like(x)
        div_x[:, :-1] -= px[:, :-1]
        div_x[:, 1:] += px[:, :-1]
        div_y[:-1, :] -= py[:-1, :]
        div_y[1:, :] += py[:-1, :]
        return div_x + div_y

    x = cg_sense_gpu(k_n, mask, mps, lamda=0.05, max_iter=8)
    z = x.clone()
    t = 1.0
    for _ in range(max_iter):
        grad = adj(fwd(z) - k_n) + lamda * tv_grad(z)
        x_next = z - 0.8 * grad
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next
    return x * scale


def estimate_shared_shot_shifts(
    k_t: torch.Tensor,
    mask_t: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    search_range_px: float = 12.0,
    n_passes: int = 2,
) -> Tuple[torch.Tensor, Dict[int, float]]:
    _, h, _ = k_t.shape
    device = k_t.device
    fe_coords = torch.linspace(-0.5, 0.5, h, device=device, dtype=torch.float32)
    grid_shifts = torch.linspace(-search_range_px, search_range_px, 129, device=device, dtype=torch.float32)
    ramps_corr = torch.exp(+1j * 2.0 * np.pi * grid_shifts[:, None] * fe_coords[None, :]).to(torch.complex64)
    zero_idx = int(torch.argmin(torch.abs(grid_shifts)).item())

    k_corr = k_t.clone()
    t_1d_np = (mask_t[0] > 0.5).cpu().numpy()
    unique_shots = sorted([int(s) for s in np.unique(shot_ids) if s >= 0])
    total_shifts = {sid: 0.0 for sid in unique_shots}

    for _ in range(n_passes):
        for sid in unique_shots:
            cols = np.where((shot_ids == sid) & t_1d_np & (~acs_1d))[0]
            if len(cols) == 0:
                continue
            cols_t = torch.as_tensor(cols, device=device, dtype=torch.long)
            m_minus_g = mask_t.clone()
            m_minus_g[:, cols_t] = 0.0
            k_minus_g = k_corr * m_minus_g.unsqueeze(0)

            x_ref = cg_sense_gpu(k_minus_g, m_minus_g, mps, lamda=0.08, max_iter=12)
            k_pred_g = fft2c_t(mps * x_ref.unsqueeze(0))[:, :, cols_t]
            y_obs_g = k_corr[:, :, cols_t]
            y_shifted = y_obs_g.unsqueeze(0) * ramps_corr[:, None, :, None]
            errs = torch.sum(torch.abs(y_shifted - k_pred_g.unsqueeze(0)) ** 2, dim=(1, 2, 3))
            best_idx = int(torch.argmin(errs).item())
            if errs[best_idx] < errs[zero_idx] * 0.985:
                best_s = float(grid_shifts[best_idx].item())
                k_corr[:, :, cols_t] *= ramps_corr[best_idx][None, :, None]
                total_shifts[sid] += best_s
    return k_corr, total_shifts


def run_candidate(
    name: str,
    k_in: torch.Tensor,
    mask_in: torch.Tensor,
    mps: torch.Tensor,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    k_corr_cache: Dict[str, torch.Tensor] = None,
) -> torch.Tensor:
    if name == "zf_sense":
        return torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=0)
    if name == "cg_sense_reg":
        return cg_sense_gpu(k_in, mask_in, mps, lamda=0.05, max_iter=15)
    if name == "fista_tv_weak":
        return fista_tv_mc_gpu(k_in, mask_in, mps, lamda=2e-3, max_iter=25)
    if name == "fista_tv_strong":
        return fista_tv_mc_gpu(k_in, mask_in, mps, lamda=1.2e-2, max_iter=25)
    if name in ("moco_tv_weak", "moco_tv_strong"):
        if k_corr_cache is not None and "k_corr" in k_corr_cache:
            k_corr = k_corr_cache["k_corr"]
        else:
            k_corr, _ = estimate_shared_shot_shifts(k_in, mask_in, mps, acs_1d, shot_ids, search_range_px=12.0, n_passes=2)
            if k_corr_cache is not None:
                k_corr_cache["k_corr"] = k_corr
        lam = 2e-3 if name == "moco_tv_weak" else 1.2e-2
        return fista_tv_mc_gpu(k_corr, mask_in, mps, lamda=lam, max_iter=25)
    raise ValueError(f"Unknown candidate: {name}")


def build_well_conditioned_weight(k_meas_t: torch.Tensor, sigma_c: float) -> torch.Tensor:
    _, h, w = k_meas_t.shape
    pow_2d = torch.mean(torch.abs(k_meas_t) ** 2, dim=0)
    noise_pow = max(1e-16, sigma_c ** 2)
    snr_est = torch.clamp((pow_2d - noise_pow) / noise_pow, min=0.0)
    yy = torch.linspace(-1.0, 1.0, h, device=k_meas_t.device)[:, None]
    xx = torch.linspace(-1.0, 1.0, w, device=k_meas_t.device)[None, :]
    r = torch.sqrt(yy ** 2 + xx ** 2)
    wiener = snr_est / (snr_est + 1.0)
    w_map = torch.clamp(0.5 * wiener + 0.5 * torch.exp(-0.8 * (r ** 2)), min=0.25, max=1.0)
    return torch.sqrt(w_map).to(torch.float32)


def eval_lesion_rois(pred_320: np.ndarray, gt_320: np.ndarray, bboxes: List[Tuple[int, int, int, int]]) -> Tuple[float, float]:
    if not bboxes:
        return float("nan"), float("nan")
    pred_f, gt_f = pred_320[::-1, :], gt_320[::-1, :]
    dr = float(gt_f.max() - gt_f.min()) + 1e-8
    psnrs, ssims = [], []
    for x, y, w, h in bboxes:
        x0, y0 = max(0, min(319, x)), max(0, min(319, y))
        x1, y1 = max(x0 + 1, min(320, x + max(1, w))), max(y0 + 1, min(320, y + max(1, h)))
        mse = float(np.mean((pred_f[y0:y1, x0:x1] - gt_f[y0:y1, x0:x1]) ** 2))
        psnrs.append(float(20.0 * np.log10(dr / (np.sqrt(mse) + 1e-12))))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pw, ph = max(32, x1 - x0), max(32, y1 - y0)
        sx0 = max(0, min(320 - pw, int(round(cx - pw / 2))))
        sy0 = max(0, min(320 - ph, int(round(cy - ph / 2))))
        ssims.append(float(ssim(gt_f[sy0 : sy0 + ph, sx0 : sx0 + pw], pred_f[sy0 : sy0 + ph, sx0 : sx0 + pw], data_range=dr)))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def pick_lesion_slice_and_boxes(df_f: pd.DataFrame, n_s: int) -> Tuple[int, List[Tuple[int, int, int, int]]]:
    if df_f.empty:
        return n_s // 2, []
    w_col = "width" if "width" in df_f.columns else "w"
    h_col = "height" if "height" in df_f.columns else "h"
    df_valid = df_f.dropna(subset=["slice"])
    if df_valid.empty:
        return n_s // 2, []
    df_boxed = df_valid.dropna(subset=["x", "y", w_col, h_col])
    cand_df = df_boxed if not df_boxed.empty else df_valid
    mid_lo, mid_hi = n_s // 5, 4 * n_s // 5
    df_mid = cand_df[(cand_df["slice"] >= mid_lo) & (cand_df["slice"] <= mid_hi)]
    use_df = df_mid if not df_mid.empty else cand_df
    s_idx = max(0, min(n_s - 1, int(round(float(use_df.iloc[0]["slice"])))))
    rows = df_boxed[df_boxed["slice"] == s_idx]
    boxes = [(int(round(r["x"])), int(round(r["y"])), int(round(r[w_col])), int(round(r[h_col]))) for _, r in rows.iterrows()]
    return s_idx, boxes


def evaluate_split(
    vol_ids: List[str],
    id_to_path: Dict[str, str],
    df_csv: pd.DataFrame,
    file_col: str,
    split_name: str,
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
            sim = simulate_scan(full_k, cfg, n_shots=n_shots, seed=seed_base + v_idx * 100 + r_idx)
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
                    x_full = run_candidate(cname, k_t, mask_t, mps_t, acs_1d, shot_ids, fc_cache)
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
                _, shared_shifts = estimate_shared_shot_shifts(k_t, mask_t, mps_t, acs_1d, shot_ids, search_range_px=12.0, n_passes=2)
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
                        x_cv = run_candidate(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, cv_cache)
                        k_pred_val = fft2c_t(mps_t * x_cv.unsqueeze(0))[:, :, cols_t]
                        rand_scores[cname] += float(torch.sum(torch.abs(k_pred_val - y_val) ** 2).item())

            tot_shot_raw = 1e-12
            tot_shot_w = 1e-12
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
                        x_cv = run_candidate(cname, k_tr, m_tr, mps_t, acs_1d, shot_ids, cv_cache)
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
                ("fixed_tv_weak", "fista_tv_weak"),
                ("fixed_tv_strong", "fista_tv_strong"),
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
        ("Always-TV-Weak", "fixed_tv_weak"),
        ("Always-TV-Strong", "fixed_tv_strong"),
        ("Always-MoCo-Weak", "fixed_moco_weak"),
        ("Full-DC", "fulldc"),
        ("Random-Holdout (Osei/Yu-style)", "random_holdout"),
        ("Unaligned-Shot-Holdout", "unaligned_shot"),
        ("Ours (Shared-theta + WellCond Shot)", "ours"),
    ]
    print("\n================ [TEST SET] 全局汇总对比 (C2: 全数据输出评测) ================")
    for label, tag in selectors:
        print(
            f"{label:36s} | SSIM={df_test[f'{tag}_ssim'].mean():.4f} | "
            f"PSNR={df_test[f'{tag}_psnr'].mean():.2f} | "
            f"Regret(SSIM)={df_test[f'{tag}_regret_ssim'].mean():.4f} (p95={np.percentile(df_test[f'{tag}_regret_ssim'], 95):.4f}) | "
            f"ROI_SSIM={df_test[f'{tag}_roi_ssim'].mean():.4f} | ROI_PSNR={df_test[f'{tag}_roi_psnr'].mean():.2f}"
        )

    print("\n================ [TEST SET] 分序列 (CORPD vs CORPDFS) SSIM 对比 ================")
    for seq_n, sub in df_test.groupby("seq"):
        print(f"--- Seq: {seq_n} (n={len(sub)}, Oracle={sub['oracle_ssim'].mean():.4f}) ---")
        for label, tag in selectors:
            print(f"  {label:36s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | PSNR={sub[f'{tag}_psnr'].mean():.2f} | Regret={sub[f'{tag}_regret_ssim'].mean():.4f}")

    print("\n================ [TEST SET] 分退化场景 SSIM / Selection Regret ================")
    for reg in [c["name"] for c in REGIMES]:
        sub = df_test[df_test["regime"] == reg]
        print(f"\n--- Regime: {reg} (n={len(sub)}, Oracle SSIM={sub['oracle_ssim'].mean():.4f}, Oracle分布={sub['oracle_cand'].value_counts().to_dict()}) ---")
        for label, tag in selectors:
            top_pick = sub[f"{tag}_cand"].value_counts().index[0]
            print(
                f"  {label:36s} | SSIM={sub[f'{tag}_ssim'].mean():.4f} | "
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
    parser.add_argument("--val-vols", type=int, default=15)
    parser.add_argument("--test-vols", type=int, default=35)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/plan_a_core_results.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Plan A Core Validation (v2 Roemer/crop=0.0) on device: {device}", flush=True)

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)
    df_csv = pd.read_csv(args.knee_csv)
    file_col = "file" if "file" in df_csv.columns else df_csv.columns[0]

    val_vols = splits["probe_val"][: args.val_vols]
    test_vols = splits["test"][: args.test_vols]

    df_val = evaluate_split(val_vols, splits["id_to_path"], df_csv, file_col, "probe_val", device, seed_base=1000)
    df_test = evaluate_split(test_vols, splits["id_to_path"], df_csv, file_col, "test", device, seed_base=5000)

    df_all = pd.concat([df_val, df_test], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(args.out_csv, index=False)
    print(f"\n完整明细已保存: {args.out_csv}", flush=True)

    print_summary(df_val, df_test)


if __name__ == "__main__":
    main()
