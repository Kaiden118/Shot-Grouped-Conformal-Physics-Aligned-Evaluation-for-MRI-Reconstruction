import json, h5py, numpy as np, sigpy as sp, sigpy.mri as mr, torch
from exp_plan_a_core import fft2c_t, ifft2c_t, cg_sense_gpu, fista_tv_mc_gpu, center_crop, compute_ssim, compute_psnr, make_mask_and_interleaved_shots
from run_mc_baseline import rss_from_kspace_np

splits = json.load(open("data/splits_mc.json"))
fid = "file1000201"
with h5py.File(splits["id_to_path"][fid], "r") as hf:
    k_vol = hf["kspace"][:]
    rec_rss = hf["reconstruction_rss"][k_vol.shape[0] // 2].astype(np.float32)

full_k = k_vol[k_vol.shape[0] // 2].astype(np.complex64)
c, h, w = full_k.shape
mask, acs_1d, _ = make_mask_and_interleaved_shots((h, w), 4.0, "random", 4, seed=42)
gt = rss_from_kspace_np(full_k)
k_in = full_k * mask[None]
zf = rss_from_kspace_np(k_in)

print(f"GT range: [{gt.min():.2e}, {gt.max():.2e}], mean={gt.mean():.2e} | hf['reconstruction_rss'] diff={np.mean(np.abs(gt-rec_rss)):.2e}")
print(f"ZF_RSS  | SSIM={compute_ssim(zf, gt):.4f} | PSNR={compute_psnr(zf, gt):.2f} | mean={zf.mean():.2e}")

k_acs = np.zeros_like(k_in); k_acs[:, :, acs_1d] = k_in[:, :, acs_1d]
mps_sigpy = mr.app.EspiritCalib(k_acs, calib_width=int(np.sum(acs_1d)), thresh=0.02, kernel_width=6, crop=0.0, max_iter=30, device=sp.Device(-1), show_pbar=False).run()

# Smooth ACS (用中心能量最大通道或直接不做 mps[0] 相位强行归零)
k_t = torch.from_numpy(k_in).cuda()
m_t = torch.from_numpy(mask).cuda()
win_h = torch.zeros(h, device="cuda"); kh = min(h, 64); h0 = (h - kh) // 2; win_h[h0:h0+kh] = torch.hann_window(kh, device="cuda")
win_w = torch.zeros(w, device="cuda"); kw = int(np.sum(acs_1d)); w0 = (w - kw) // 2; win_w[w0:w0+kw] = torch.hann_window(kw, device="cuda")
img_low = ifft2c_t(torch.from_numpy(k_acs).cuda() * (win_h[:, None] * win_w[None, :]).unsqueeze(0))
rss_l = torch.sqrt(torch.sum(torch.abs(img_low) ** 2, dim=0, keepdim=True)) + 1e-12
mps_smooth = img_low / rss_l

# 对比单通道幅度、和多线圈反投 RSS+DC
for name, mp in [("CPU-sigpy(crop=0)", torch.from_numpy(mps_sigpy).cuda()), ("Smooth-ACS", mps_smooth)]:
    rss_m = torch.sqrt(torch.sum(torch.abs(mp)**2, dim=0, keepdim=True)) + 1e-12
    mp = mp / rss_m
    for s_name, x in [("CG(1e-2)", cg_sense_gpu(k_t, m_t, mp, 1e-2, 15)), ("FISTA-TV", fista_tv_mc_gpu(k_t, m_t, mp, 5e-4, 25))]:
        p_1ch = center_crop(torch.abs(x).cpu().numpy(), (320, 320))
        k_dc = m_t.unsqueeze(0) * k_t + (1.0 - m_t.unsqueeze(0)) * fft2c_t(mp * x.unsqueeze(0))
        p_dc = center_crop(torch.sqrt(torch.sum(torch.abs(ifft2c_t(k_dc))**2, dim=0)).cpu().numpy(), (320, 320))
        print(f"{name:18s} | {s_name:8s} | 1ch SSIM={compute_ssim(p_1ch, gt):.4f} PSNR={compute_psnr(p_1ch, gt):.2f} | "
              f"RSS+DC SSIM={compute_ssim(p_dc, gt):.4f} PSNR={compute_psnr(p_dc, gt):.2f} | 中心ROI(120:200) PSNR={compute_psnr(p_1ch[120:200,120:200], gt[120:200,120:200]):.2f}")
