import json, h5py, numpy as np, torch
from exp_plan_a_core import fft2c_t, ifft2c_t, cg_sense_gpu, fista_tv_mc_gpu, center_crop, compute_ssim, make_mask_and_interleaved_shots
from run_mc_baseline import rss_from_kspace_np

def espirit_crop(k_meas, acs_1d, crop_thr):
    dev = torch.device("cuda")
    c, h, w = k_meas.shape
    calib_w = max(8, int(np.sum(acs_1d)))
    ch, cw = min(24, calib_w), min(24, calib_w)
    h0, w0 = h // 2 - ch // 2, w // 2 - cw // 2
    with torch.no_grad():
        k_acs = np.zeros_like(k_meas)
        k_acs[:, :, acs_1d] = k_meas[:, :, acs_1d]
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
        return torch.where(rss > 1e-8, mps / torch.clamp(rss, min=1e-8), torch.zeros_like(mps))

splits = json.load(open("data/splits_mc.json"))
for fid in ["file1000052", "file1000201"]:
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        k_vol = hf["kspace"][:]
        seq = str(hf.attrs.get("acquisition", ""))
    full_k = k_vol[k_vol.shape[0] // 2].astype(np.complex64)
    _, h, w = full_k.shape
    mask, acs_1d, _ = make_mask_and_interleaved_shots((h, w), 4.0, "random", 4, seed=42)
    gt = rss_from_kspace_np(full_k)
    k_in = full_k * mask[None]
    zf = rss_from_kspace_np(k_in)
    k_t = torch.from_numpy(k_in).cuda()
    m_t = torch.from_numpy(mask).cuda()
    print(f"\n=== {fid} ({seq}) | ZF_RSS SSIM = {compute_ssim(zf, gt):.4f} ===")
    for thr in [0.85, 0.50, 0.0]:
        mps = espirit_crop(k_in, acs_1d, thr)
        x_tv = fista_tv_mc_gpu(k_t, m_t, mps, lamda=5e-4, max_iter=25)
        pred_1ch = center_crop(torch.abs(x_tv).cpu().numpy(), (320, 320))
        # 口径2: 反投影回多线圈并替换已采线 -> RSS
        k_mc_rec = fft2c_t(mps * x_tv.unsqueeze(0))
        k_dc = m_t.unsqueeze(0) * k_t + (1.0 - m_t.unsqueeze(0)) * k_mc_rec
        pred_rss_dc = center_crop(torch.sqrt(torch.sum(torch.abs(ifft2c_t(k_dc))**2, dim=0)).cpu().numpy(), (320, 320))
        pred_rss_nodc = center_crop(torch.sqrt(torch.sum(torch.abs(mps * x_tv.unsqueeze(0))**2, dim=0)).cpu().numpy(), (320, 320))
        print(f"  crop={thr:.2f} | 单通道|x|={compute_ssim(pred_1ch, gt):.4f} | 多线圈RSS(直接)={compute_ssim(pred_rss_nodc, gt):.4f} | 多线圈RSS+DC={compute_ssim(pred_rss_dc, gt):.4f}")
