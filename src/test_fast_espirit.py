import json, time
import h5py, numpy as np, sigpy as sp, sigpy.mri as mr, torch
from exp_plan_a_core import make_mask_and_interleaved_shots, cg_sense_gpu, fista_tv_mc_gpu, center_crop, compute_ssim
from run_mc_baseline import rss_from_kspace_np

splits = json.load(open("data/splits_mc.json"))
fid = splits["test"][0]
with h5py.File(splits["id_to_path"][fid], "r") as hf:
    k_vol = hf["kspace"][:]
full_k = k_vol[k_vol.shape[0] // 2].astype(np.complex64)
c, h, w = full_k.shape
n_low = max(4, int(round(w * 0.08)))
pad = (w - n_low + 1) // 2
acs_1d = np.zeros(w, dtype=bool); acs_1d[pad:pad+n_low] = True
k_acs = np.zeros_like(full_k); k_acs[:, :, acs_1d] = full_k[:, :, acs_1d]

def ifft2c_t(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), dim=(-2, -1), norm="ortho"), dim=(-2, -1))

# 1. CPU sigpy 基准
t0 = time.time()
mps_cpu = mr.app.EspiritCalib(k_acs, calib_width=n_low, thresh=0.02, kernel_width=6, crop=0.85, max_iter=30, device=sp.Device(-1), show_pbar=False).run()
print(f"[1] sigpy CPU ESPIRiT 耗时: {time.time()-t0:.2f}s")

# 2. 修正中心化 ifft2c_t 的 PyTorch GPU ESPIRiT (24x24 ACS)
def espirit_gpu_fixed(k_acs_np, calib_w, thresh=0.02, kw=6, crop=0.85, n_iter=30):
    dev = torch.device("cuda")
    C, H, W = k_acs_np.shape
    ch, cw = min(24, calib_w), min(24, calib_w)
    h0, w0 = H // 2 - ch // 2, W // 2 - cw // 2
    cal = torch.from_numpy(k_acs_np[:, h0:h0+ch, w0:w0+cw]).to(dev)
    patches = cal.unfold(1, kw, 1).unfold(2, kw, 1)
    mat = patches.permute(1, 2, 0, 3, 4).reshape(-1, C * kw * kw)
    _, S, Vh = torch.linalg.svd(mat, full_matrices=False)
    V_sig = Vh[S > thresh * S[0]].reshape(-1, C, kw, kw)
    ker = torch.conj(torch.flip(V_sig, dims=(-2, -1)))
    pad_k = torch.zeros((ker.shape[0], C, H, W), dtype=torch.complex64, device=dev)
    kh0, kw0 = H // 2 - kw // 2, W // 2 - kw // 2
    pad_k[:, :, kh0:kh0+kw, kw0:kw0+kw] = ker
    img_ker = ifft2c_t(pad_k) * float(np.sqrt(H * W) / kw)
    img_ker = img_ker.permute(2, 3, 0, 1)
    G = torch.einsum("hwmc,hwmd->hwcd", img_ker.conj(), img_ker)
    v = torch.ones((H, W, C, 1), dtype=torch.complex64, device=dev) / float(np.sqrt(C))
    for _ in range(n_iter):
        v = G @ v
        lam = torch.linalg.norm(v, dim=2, keepdim=True)
        v = v / torch.clamp(lam, min=1e-12)
    lam = lam.squeeze(-1).squeeze(-1)
    mps = v.squeeze(-1).permute(2, 0, 1)
    mps = mps * torch.exp(-1j * torch.angle(mps[0:1]))
    mps = torch.where(lam.unsqueeze(0) > crop, mps, torch.zeros_like(mps))
    return mps.cpu().numpy()

# 预热一次 CUDA 后计时
_ = espirit_gpu_fixed(k_acs, n_low)
torch.cuda.synchronize(); t0 = time.time()
mps_pt = espirit_gpu_fixed(k_acs, n_low)
torch.cuda.synchronize()
print(f"[2] PyTorch GPU ESPIRiT (已修中心移位) 耗时: {time.time()-t0:.4f}s")

# 3. 2ms 超快 Hanning 平滑 ACS 灵敏度图
def smooth_acs_mps_gpu(k_acs_np, calib_w):
    dev = torch.device("cuda")
    C, H, W = k_acs_np.shape
    k_t = torch.from_numpy(k_acs_np).to(dev)
    win_h = torch.zeros(H, device=dev)
    kh = min(H, max(32, calib_w * 2))
    h0 = (H - kh) // 2
    win_h[h0:h0+kh] = torch.hann_window(kh, device=dev)
    win_w = torch.zeros(W, device=dev)
    w0 = (W - calib_w) // 2
    win_w[w0:w0+calib_w] = torch.hann_window(calib_w, device=dev)
    img_low = ifft2c_t(k_t * (win_h[:, None] * win_w[None, :]).unsqueeze(0))
    rss = torch.sqrt(torch.sum(torch.abs(img_low) ** 2, dim=0, keepdim=True))
    thr = 0.06 * torch.max(rss)
    mps = torch.where(rss > thr, img_low / torch.clamp(rss, min=1e-12), torch.zeros_like(img_low))
    return mps.cpu().numpy()

torch.cuda.synchronize(); t0 = time.time()
mps_acs = smooth_acs_mps_gpu(k_acs, n_low)
torch.cuda.synchronize()
print(f"[3] Smooth-ACS GPU 耗时: {time.time()-t0:.4f}s")

mask, _, _ = make_mask_and_interleaved_shots((h, w), 4.0, "random", 4, seed=42)
gt = rss_from_kspace_np(full_k)
k_t = torch.from_numpy(full_k * mask[None]).cuda()
m_t = torch.from_numpy(mask).cuda()
for name, mp in [("CPU-sigpy", mps_cpu), ("PyTorch-GPU-ESPIRiT", mps_pt), ("Smooth-ACS-GPU", mps_acs)]:
    rss_m = np.sqrt(np.sum(np.abs(mp)**2, axis=0, keepdims=True))
    mp_n = torch.from_numpy(np.where(rss_m > 1e-8, mp / np.maximum(rss_m, 1e-8), 0.0).astype(np.complex64)).cuda()
    x_cg = cg_sense_gpu(k_t, m_t, mp_n, lamda=1e-2, max_iter=15)
    x_tv = fista_tv_mc_gpu(k_t, m_t, mp_n, lamda=5e-4, max_iter=25)
    print(f"    -> [{name:20s}] CG-SENSE SSIM={compute_ssim(center_crop(torch.abs(x_cg).cpu().numpy()), gt):.4f} | "
          f"FISTA-TV SSIM={compute_ssim(center_crop(torch.abs(x_tv).cpu().numpy()), gt):.4f}")
