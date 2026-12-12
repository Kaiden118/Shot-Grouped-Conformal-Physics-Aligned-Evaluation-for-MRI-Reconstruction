import json, h5py, numpy as np, torch
from exp_plan_a_core import ifft2c_t, cg_sense_gpu, fista_tv_mc_gpu, center_crop, compute_ssim, compute_psnr, make_mask_and_interleaved_shots

def espirit_torch(k_meas, acs_1d, crop_thr=0.0):
    dev = torch.device("cuda")
    c, h, w = k_meas.shape
    calib_w = max(8, int(np.sum(acs_1d)))
    ch, cw = min(24, calib_w), min(24, calib_w)
    h0, w0 = h // 2 - ch // 2, w // 2 - cw // 2
    with torch.no_grad():
        k_acs = np.zeros_like(k_meas); k_acs[:, :, acs_1d] = k_meas[:, :, acs_1d]
        cal = torch.from_numpy(k_acs[:, h0:h0+ch, w0:w0+cw]).to(dev)
        mat = cal.unfold(1, 6, 1).unfold(2, 6, 1).permute(1, 2, 0, 3, 4).reshape(-1, c * 36)
        _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
        v_sig = vh[s_vals > 0.02 * s_vals[0]].reshape(-1, c, 6, 6)
        ker = torch.conj(torch.flip(v_sig, dims=(-2, -1)))
        pad_k = torch.zeros((ker.shape[0], c, h, w), dtype=torch.complex64, device=dev)
        pad_k[:, :, h//2-3:h//2+3, w//2-3:w//2+3] = ker
        img_ker = (ifft2c_t(pad_k) * float(np.sqrt(h * w) / 6.0)).permute(2, 3, 0, 1)
        g_mat = torch.einsum("hwmc,hwmd->hwcd", img_ker.conj(), img_ker)
        v = torch.ones((h, w, c, 1), dtype=torch.complex64, device=dev) / float(np.sqrt(c))
        for _ in range(30):
            v = g_mat @ v
            lam = torch.linalg.norm(v, dim=2, keepdim=True)
            v = v / torch.clamp(lam, min=1e-12)
        lam = lam.squeeze(-1).squeeze(-1)
        mps = v.squeeze(-1).permute(2, 0, 1)
        mps = mps * torch.exp(-1j * torch.angle(mps[0:1]))
        if crop_thr > 0:
            mps = torch.where(lam.unsqueeze(0) > crop_thr, mps, torch.zeros_like(mps))
        rss = torch.sqrt(torch.sum(torch.abs(mps) ** 2, dim=0, keepdim=True))
        return torch.where(rss > 1e-8, mps / torch.clamp(rss, min=1e-8), torch.zeros_like(mps)), float((lam > 0.85).float().mean())

splits = json.load(open("data/splits_mc.json"))
for fid in ["file1000052", "file1000201"]:
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        full_k = hf["kspace"][hf["kspace"].shape[0] // 2].astype(np.complex64)
        seq = str(hf.attrs.get("acquisition", ""))
    _, h, w = full_k.shape
    mask, acs_1d, _ = make_mask_and_interleaved_shots((h, w), 4.0, "random", 4, seed=42)
    mps_0, frac85 = espirit_torch(full_k, acs_1d, crop_thr=0.0)
    gt_sense = center_crop(torch.abs(torch.sum(torch.conj(mps_0) * ifft2c_t(torch.from_numpy(full_k).cuda()), dim=0)).cpu().numpy(), (320, 320))
    k_in = torch.from_numpy(full_k * mask[None]).cuda()
    m_t = torch.from_numpy(mask).cuda()
    zf_sense = center_crop(torch.abs(torch.sum(torch.conj(mps_0) * ifft2c_t(k_in), dim=0)).cpu().numpy(), (320, 320))
    print(f"\n=== {fid} ({seq}) | lam>0.85 存活像素占比={frac85:.3f} | ZF-SENSE SSIM={compute_ssim(zf_sense, gt_sense):.4f} PSNR={compute_psnr(zf_sense, gt_sense):.2f} ===")
    for lam_cg in [0.01, 0.05, 0.2, 0.5]:
        x = center_crop(torch.abs(cg_sense_gpu(k_in, m_t, mps_0, lam_cg, 15)).cpu().numpy(), (320, 320))
        print(f"  CG-SENSE(crop=0, lam={lam_cg:.2f}): SSIM={compute_ssim(x, gt_sense):.4f} PSNR={compute_psnr(x, gt_sense):.2f}")
    for lam_tv in [5e-4, 3e-3, 1e-2, 3e-2]:
        x = center_crop(torch.abs(fista_tv_mc_gpu(k_in, m_t, mps_0, lam_tv, 25)).cpu().numpy(), (320, 320))
        print(f"  FISTA-TV(crop=0, lam={lam_tv:.0e}): SSIM={compute_ssim(x, gt_sense):.4f} PSNR={compute_psnr(x, gt_sense):.2f}")
