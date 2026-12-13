import json, h5py, numpy as np, pandas as pd, torch
from exp_plan_a_core import (
    compute_espirit_mps, ifft2c_t, cg_sense_gpu, fista_tv_mc_gpu,
    center_crop, compute_ssim, compute_psnr, make_mask_and_interleaved_shots
)

# 1. 按序列拆分看之前的 CSV
df = pd.read_csv("outputs/plan_a_core_results.csv")
te = df[df["split"] == "test"].copy()
splits = json.load(open("data/splits_mc.json"))
seq_map = {}
for fid in splits["test"]:
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        seq_map[fid] = str(hf.attrs.get("acquisition", ""))
te["seq"] = te["file"].map(seq_map)

print("=== 现成实验按序列拆分的 Static_Clean 结果 ===")
st = te[te["regime"] == "static_clean"]
for seq_name, sub in st.groupby("seq"):
    print(f"[{seq_name}] n={len(sub)} | Oracle分布={sub['oracle_cand'].value_counts().to_dict()}")
    print(f"    Oracle={sub['oracle_ssim'].mean():.4f} | Ours={sub['ours_ssim'].mean():.4f} | FISTA_Mild={sub['fixed_fista_mild_ssim'].mean():.4f}")

# 2. 在 CORPDFS file1000201 上测 Roemer 线圈合并参考 vs RSS
for fid in ["file1000052", "file1000201"]:
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        full_k = hf["kspace"][hf["kspace"].shape[0] // 2].astype(np.complex64)
        seq = str(hf.attrs.get("acquisition", ""))
    _, h, w = full_k.shape
    mask, acs_1d, _ = make_mask_and_interleaved_shots((h, w), 4.0, "random", 4, seed=42)
    mps_t = compute_espirit_mps(full_k, acs_1d, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    gt_sense = center_crop(torch.abs(torch.sum(torch.conj(mps_t) * ifft2c_t(torch.from_numpy(full_k).cuda()), dim=0)).cpu().numpy(), (320, 320))

    k_in = torch.from_numpy(full_k * mask[None]).cuda()
    m_t = torch.from_numpy(mask).cuda()
    zf_sense = center_crop(torch.abs(torch.sum(torch.conj(mps_t) * ifft2c_t(k_in), dim=0)).cpu().numpy(), (320, 320))
    cg_x = center_crop(torch.abs(cg_sense_gpu(k_in, m_t, mps_t, 1e-2, 15)).cpu().numpy(), (320, 320))
    tv_x = center_crop(torch.abs(fista_tv_mc_gpu(k_in, m_t, mps_t, 5e-4, 25)).cpu().numpy(), (320, 320))
    print(f"\n=== {fid} ({seq}) 对标 Roemer 线圈合并真值 ===")
    print(f"  ZF-SENSE : SSIM={compute_ssim(zf_sense, gt_sense):.4f} | PSNR={compute_psnr(zf_sense, gt_sense):.2f}")
    print(f"  CG-SENSE : SSIM={compute_ssim(cg_x, gt_sense):.4f} | PSNR={compute_psnr(cg_x, gt_sense):.2f}")
    print(f"  FISTA-TV : SSIM={compute_ssim(tv_x, gt_sense):.4f} | PSNR={compute_psnr(tv_x, gt_sense):.2f}")
