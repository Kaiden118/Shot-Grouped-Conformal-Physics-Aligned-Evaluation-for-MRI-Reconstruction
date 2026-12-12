import json, h5py, numpy as np, torch
from exp_plan_a_core import (
    compute_espirit_mps, ifft2c_t, fft2c_t, cg_sense_gpu, fista_tv_mc_gpu,
    center_crop, compute_ssim, make_mask_and_interleaved_shots
)
from train_unrolled_mc import UnrolledMoDL

def estimate_shifts_acs_anchored(k_t, mask_t, mps, acs_1d, shot_ids, search_range=12.0, n_passes=2):
    _, h, w = k_t.shape
    dev = k_t.device
    fe = torch.linspace(-0.5, 0.5, h, device=dev)
    shifts = torch.linspace(-search_range, search_range, 161, device=dev)
    ramps = torch.exp(+1j * 2.0 * np.pi * shifts[:, None] * fe[None, :]).to(torch.complex64)
    zidx = int(torch.argmin(torch.abs(shifts)).item())
    b0, b1 = h // 4, 3 * h // 4

    k_corr = k_t.clone()
    t1d = (mask_t[0] > 0.5).cpu().numpy()
    sids = sorted([int(s) for s in np.unique(shot_ids) if s >= 0])
    est = {s: 0.0 for s in sids}

    # 1. 各 shot 间在 T 内互相迭代对齐 (降采样时暂用中心高信噪比带)
    for _ in range(n_passes):
        for sid in sids:
            cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
            if len(cols) == 0: continue
            ct = torch.as_tensor(cols, device=dev, dtype=torch.long)
            m_mg = mask_t.clone(); m_mg[:, ct] = 0.0
            xref = cg_sense_gpu(k_corr * m_mg.unsqueeze(0), m_mg, mps, lamda=0.05, max_iter=12)
            kpred = fft2c_t(mps * xref.unsqueeze(0))[:, b0:b1, ct]
            yobs = k_corr[:, b0:b1, ct]
            # 直接最小化相对预测误差，只拒绝微弱 (<0.5%) 噪声波动
            errs = torch.sum(torch.abs(yobs.unsqueeze(0) * ramps[:, None, b0:b1, None] - kpred.unsqueeze(0))**2, dim=(1,2,3))
            bi = int(torch.argmin(errs).item())
            if errs[bi] < errs[zidx] * 0.995:
                est[sid] += float(shifts[bi].item())
                k_corr[:, :, ct] *= ramps[bi][None, :, None]

    # 2. 用只含静止 ACS 的低频参考图 x_acs 作为 0 位锚点，消除集体姿态漂移 Delta
    acs_t = torch.from_numpy(acs_1d).to(dev)
    m_acs = mask_t.clone(); m_acs[:, ~acs_t] = 0.0
    m_non = mask_t.clone(); m_non[:, acs_t] = 0.0
    x_acs = cg_sense_gpu(k_t * m_acs.unsqueeze(0), m_acs, mps, lamda=0.1, max_iter=8)
    x_body = cg_sense_gpu(k_corr * m_non.unsqueeze(0), m_non, mps, lamda=0.05, max_iter=12)

    # 在中心 ROI 图像幅度上搜全局刚体偏移 Delta 使得 <|x_acs|, shift(|x_body|, Delta)> 最大
    # 用 k-space ramp 等效平移 x_body 再比复内积或幅度相关
    k_body = fft2c_t(x_body.unsqueeze(0)).squeeze(0)  # (H, W)
    x_acs_mag = torch.abs(x_acs)
    # 只测候选集合: 0 和各 -est[s] 附近，或者全网格快速相关
    x_body_shifted = torch.abs(ifft2c_t(k_body.unsqueeze(0) * ramps[:, :, None]))  # (S, H, W)
    # 在中心 (320, 320) 区域计算归一化幅度相关
    h0, w0 = max(0, (h - 320)//2), max(0, (w - 320)//2)
    a_roi = x_acs_mag[h0:h0+320, w0:w0+320]
    b_roi = x_body_shifted[:, h0:h0+320, w0:w0+320]
    scores = torch.sum(b_roi * a_roi.unsqueeze(0), dim=(1, 2)) / (torch.linalg.norm(b_roi, dim=(1, 2)) + 1e-12)
    best_g = int(torch.argmax(scores).item())
    delta = float(shifts[best_g].item())

    if abs(delta) > 0.25:
        ramp_d = torch.exp(+1j * 2.0 * np.pi * delta * fe)[None, :, None].to(torch.complex64)
        non_cols = np.where(t1d & (~acs_1d))[0]
        ct_all = torch.as_tensor(non_cols, device=dev, dtype=torch.long)
        k_corr[:, :, ct_all] *= ramp_d
        for sid in sids:
            est[sid] += delta

    return k_corr, est

dev = torch.device("cuda")
modl = UnrolledMoDL(n_cascades=6, cg_iters=5, ch=48).to(dev)
modl.load_state_dict(torch.load("outputs/checkpoints/unrolled_modl.pt", map_location=dev, weights_only=True)["model"])
modl.eval()

splits = json.load(open("data/splits_mc.json"))
maes, mo_tv, mo_dl, mo_moco = [], [], [], []
with torch.no_grad():
    for idx, fid in enumerate(splits["test"][:10]):
        with h5py.File(splits["id_to_path"][fid], "r") as hf:
            fk = hf["kspace"][hf["kspace"].shape[0] // 2].astype(np.complex64)
        _, h, w = fk.shape
        mask, acs_1d, sids = make_mask_and_interleaved_shots((h, w), 4.0, "random", n_shots=4, seed=idx)
        mps_gt = compute_espirit_mps(fk, acs_1d, dev)
        gt = center_crop(torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(fk).to(dev)), dim=0)).cpu().numpy())

        rng = np.random.default_rng(200 + idx)
        fe = np.linspace(-0.5, 0.5, h, dtype=np.float32)
        km = fk.copy()
        true_s = {s: 0.0 for s in range(4)}
        for s in rng.choice(4, size=2, replace=False):
            sp_px = float(rng.choice([-1, 1]) * rng.uniform(3.0, 6.0))
            true_s[int(s)] = sp_px
            km[:, :, sids == s] *= np.exp(-1j * 2.0 * np.pi * sp_px * fe)[None, :, None].astype(np.complex64)
        k_mo = (km * mask[None]).astype(np.complex64)
        mps_mo = compute_espirit_mps(k_mo, acs_1d, dev)
        ktm, mt = torch.from_numpy(k_mo).to(dev), torch.from_numpy(mask).to(dev)
        k_corr, est = estimate_shifts_acs_anchored(ktm, mt, mps_mo, acs_1d, sids, n_passes=2)
        maes.extend([abs(est[s] - true_s[s]) for s in range(4)])
        mo_tv.append(compute_ssim(center_crop(torch.abs(fista_tv_mc_gpu(ktm, mt, mps_mo, 4e-3, 25)).cpu().numpy()), gt))
        mo_dl.append(compute_ssim(center_crop(torch.abs(modl(ktm.unsqueeze(0), mt.unsqueeze(0).unsqueeze(0), mps_mo.unsqueeze(0)).squeeze()).cpu().numpy()), gt))
        mo_moco.append(compute_ssim(center_crop(torch.abs(fista_tv_mc_gpu(k_corr, mt, mps_mo, 4e-3, 25)).cpu().numpy()), gt))

print(f"ACS锚定版 运动10例: 位移MAE={np.mean(maes):.3f}px | FISTA-TV={np.mean(mo_tv):.4f} | MoDL={np.mean(mo_dl):.4f} | ACS锚定MoCo-TV={np.mean(mo_moco):.4f}")
