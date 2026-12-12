import json, h5py, numpy as np, torch
from exp_plan_a_core import (
    compute_espirit_mps, ifft2c_t, fft2c_t, cg_sense_gpu, fista_tv_mc_gpu,
    center_crop, compute_ssim, compute_psnr
)

def make_block_shot_mask(h, w, accel=4.0, mode="random", n_shots=6, seed=0):
    rng = np.random.default_rng(seed)
    n_low = max(4, int(round(w * 0.08))); pad = (w - n_low + 1) // 2
    acs_1d = np.zeros(w, dtype=bool); acs_1d[pad:pad+n_low] = True
    m1d = np.zeros(w, dtype=np.float32); m1d[acs_1d] = 1.0
    if mode == "equispaced":
        step = max(1, int(round(accel))); m1d[int(rng.integers(0, step))::step] = 1.0
    else:
        prob = max(0.0, min(1.0, (w / accel - n_low) / max(1, w - n_low)))
        m1d[rng.random(w) < prob] = 1.0
    mask_2d = np.broadcast_to(m1d[None, :], (h, w)).copy()
    shot_ids = np.full(w, -1, dtype=np.int32)
    non_acs = np.where((m1d > 0.5) & (~acs_1d))[0]
    for sid, chunk in enumerate(np.array_split(non_acs, n_shots)):
        shot_ids[chunk] = sid
    return mask_2d, acs_1d, shot_ids

def estimate_shifts_inner_band(k_t, mask_t, mps, acs_1d, shot_ids, search_range=12.0, n_passes=2):
    _, h, _ = k_t.shape
    dev = k_t.device
    fe = torch.linspace(-0.5, 0.5, h, device=dev)
    shifts = torch.linspace(-search_range, search_range, 129, device=dev)
    ramps = torch.exp(+1j * 2.0 * np.pi * shifts[:, None] * fe[None, :]).to(torch.complex64)
    zidx = int(torch.argmin(torch.abs(shifts)).item())
    # 只用中心高信噪比 50% FE 频段对齐，避免边缘纯噪声带偏
    b0, b1 = h // 4, 3 * h // 4
    k_corr = k_t.clone()
    t1d = (mask_t[0] > 0.5).cpu().numpy()
    sids = sorted([int(s) for s in np.unique(shot_ids) if s >= 0])
    est = {s: 0.0 for s in sids}
    for p_idx in range(n_passes):
        thr = 0.94 if p_idx == 0 else 0.98
        for sid in sids:
            cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
            if len(cols) == 0: continue
            ct = torch.as_tensor(cols, device=dev, dtype=torch.long)
            m_mg = mask_t.clone(); m_mg[:, ct] = 0.0
            xref = cg_sense_gpu(k_corr * m_mg.unsqueeze(0), m_mg, mps, lamda=0.08, max_iter=12)
            kpred = fft2c_t(mps * xref.unsqueeze(0))[:, b0:b1, ct]
            yobs = k_corr[:, b0:b1, ct]
            errs = torch.sum(torch.abs(yobs.unsqueeze(0) * ramps[:, None, b0:b1, None] - kpred.unsqueeze(0))**2, dim=(1,2,3))
            bi = int(torch.argmin(errs).item())
            if errs[bi] < errs[zidx] * thr:
                est[sid] += float(shifts[bi].item())
                k_corr[:, :, ct] *= ramps[bi][None, :, None]
    return k_corr, est

splits = json.load(open("data/splits_mc.json"))
maes, tv_ssims, moco_ssims = [], [], []
for idx, fid in enumerate(splits["test"][:10]):
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        fk = hf["kspace"][hf["kspace"].shape[0] // 2].astype(np.complex64)
    _, h, w = fk.shape
    mask, acs_1d, sids = make_block_shot_mask(h, w, 4.0, "random", n_shots=6, seed=idx)
    rng = np.random.default_rng(100 + idx)
    fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    k_m = fk.copy()
    true_s = {s: 0.0 for s in range(6)}
    for s in rng.choice(6, size=3, replace=False):
        sp_px = float(rng.choice([-1, 1]) * rng.uniform(2.5, 6.0))
        true_s[int(s)] = sp_px
        k_m[:, :, sids == s] *= np.exp(-1j * 2.0 * np.pi * sp_px * fe)[None, :, None].astype(np.complex64)
    k_in = (k_m * mask[None]).astype(np.complex64)
    mps = compute_espirit_mps(k_in, acs_1d, torch.device("cuda"))
    gt_acs = acs_1d
    mps_gt = compute_espirit_mps(fk, gt_acs, torch.device("cuda"))
    gt = center_crop(torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(fk).cuda()), dim=0)).cpu().numpy())

    kt, mt = torch.from_numpy(k_in).cuda(), torch.from_numpy(mask).cuda()
    k_corr, est = estimate_shifts_inner_band(kt, mt, mps, acs_1d, sids)
    maes.extend([abs(est[s] - true_s[s]) for s in range(6)])
    xtv = center_crop(torch.abs(fista_tv_mc_gpu(kt, mt, mps, 5e-3, 25)).cpu().numpy())
    xmoco = center_crop(torch.abs(fista_tv_mc_gpu(k_corr, mt, mps, 5e-3, 25)).cpu().numpy())
    tv_ssims.append(compute_ssim(xtv, gt))
    moco_ssims.append(compute_ssim(xmoco, gt))

print(f"10例块状Shot运动结果: 位移估计MAE={np.mean(maes):.3f} px | 无MoCo FISTA-TV SSIM={np.mean(tv_ssims):.4f} | 内带MoCo FISTA-TV SSIM={np.mean(moco_ssims):.4f}")
