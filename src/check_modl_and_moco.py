import json, h5py, numpy as np, torch
from exp_plan_a_core import (
    compute_espirit_mps, ifft2c_t, fft2c_t, cg_sense_gpu, fista_tv_mc_gpu,
    center_crop, compute_ssim, make_mask_and_interleaved_shots
)
from train_unrolled_mc import UnrolledMoDL

def estimate_shifts_fast(k_t, mask_t, mps, acs_1d, shot_ids, search_range=12.0, n_passes=3, thr=0.985):
    _, h, _ = k_t.shape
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
    for _ in range(n_passes):
        for sid in sids:
            cols = np.where((shot_ids == sid) & t1d & (~acs_1d))[0]
            if len(cols) == 0: continue
            ct = torch.as_tensor(cols, device=dev, dtype=torch.long)
            m_mg = mask_t.clone(); m_mg[:, ct] = 0.0
            xref = cg_sense_gpu(k_corr * m_mg.unsqueeze(0), m_mg, mps, lamda=0.05, max_iter=12)
            kpred = fft2c_t(mps * xref.unsqueeze(0))[:, b0:b1, ct]
            yobs = k_corr[:, b0:b1, ct]
            errs = torch.sum(torch.abs(yobs.unsqueeze(0) * ramps[:, None, b0:b1, None] - kpred.unsqueeze(0))**2, dim=(1,2,3))
            bi = int(torch.argmin(errs).item())
            if errs[bi] < errs[zidx] * thr:
                est[sid] += float(shifts[bi].item())
                k_corr[:, :, ct] *= ramps[bi][None, :, None]
    return k_corr, est

dev = torch.device("cuda")
modl = UnrolledMoDL(n_cascades=6, cg_iters=5, ch=48).to(dev)
modl.load_state_dict(torch.load("outputs/checkpoints/unrolled_modl.pt", map_location=dev, weights_only=True)["model"])
modl.eval()

splits = json.load(open("data/splits_mc.json"))
res = {k: [] for k in ["st_zf", "st_tv", "st_modl", "mo_tv", "mo_modl", "mo_moco", "mae_inter"]}

with torch.no_grad():
    for idx, fid in enumerate(splits["test"][:10]):
        with h5py.File(splits["id_to_path"][fid], "r") as hf:
            fk = hf["kspace"][hf["kspace"].shape[0] // 2].astype(np.complex64)
        _, h, w = fk.shape
        mask, acs_1d, sids = make_mask_and_interleaved_shots((h, w), 4.0, "random", n_shots=4, seed=idx)
        mps_gt = compute_espirit_mps(fk, acs_1d, dev)
        gt = center_crop(torch.abs(torch.sum(torch.conj(mps_gt) * ifft2c_t(torch.from_numpy(fk).to(dev)), dim=0)).cpu().numpy())

        # 1) 静态测试
        k_st = (fk * mask[None]).astype(np.complex64)
        mps_s = compute_espirit_mps(k_st, acs_1d, dev)
        kt, mt = torch.from_numpy(k_st).to(dev), torch.from_numpy(mask).to(dev)
        res["st_zf"].append(compute_ssim(center_crop(torch.abs(torch.sum(torch.conj(mps_s)*ifft2c_t(kt), dim=0)).cpu().numpy()), gt))
        res["st_tv"].append(compute_ssim(center_crop(torch.abs(fista_tv_mc_gpu(kt, mt, mps_s, 4e-3, 25)).cpu().numpy()), gt))
        out_m = modl(kt.unsqueeze(0), mt.unsqueeze(0).unsqueeze(0), mps_s.unsqueeze(0)).squeeze()
        res["st_modl"].append(compute_ssim(center_crop(torch.abs(out_m).cpu().numpy()), gt))

        # 2) Interleaved Shot 运动测试 (4个shot里2个动 3~6px)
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
        ktm = torch.from_numpy(k_mo).to(dev)
        k_corr, est = estimate_shifts_fast(ktm, mt, mps_mo, acs_1d, sids, n_passes=3, thr=0.985)
        res["mae_inter"].extend([abs(est[s] - true_s[s]) for s in range(4)])
        res["mo_tv"].append(compute_ssim(center_crop(torch.abs(fista_tv_mc_gpu(ktm, mt, mps_mo, 4e-3, 25)).cpu().numpy()), gt))
        out_mo_dl = modl(ktm.unsqueeze(0), mt.unsqueeze(0).unsqueeze(0), mps_mo.unsqueeze(0)).squeeze()
        res["mo_modl"].append(compute_ssim(center_crop(torch.abs(out_mo_dl).cpu().numpy()), gt))
        res["mo_moco"].append(compute_ssim(center_crop(torch.abs(fista_tv_mc_gpu(k_corr, mt, mps_mo, 4e-3, 25)).cpu().numpy()), gt))

print(f"静态10例: ZF={np.mean(res['st_zf']):.4f} | FISTA-TV={np.mean(res['st_tv']):.4f} | MoDL(DL)={np.mean(res['st_modl']):.4f}")
print(f"运动10例: 位移MAE={np.mean(res['mae_inter']):.3f}px | FISTA-TV={np.mean(res['mo_tv']):.4f} | MoDL(DL)={np.mean(res['mo_modl']):.4f} | MoCo-TV={np.mean(res['mo_moco']):.4f}")
