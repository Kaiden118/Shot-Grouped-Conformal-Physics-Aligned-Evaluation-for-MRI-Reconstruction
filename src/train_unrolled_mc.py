import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import sigpy as sp
import sigpy.mri as mr
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim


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


def center_crop_t(arr: torch.Tensor, shape: Tuple[int, int] = (320, 320)) -> torch.Tensor:
    h, w = arr.shape[-2], arr.shape[-1]
    th, tw = shape
    h0 = max(0, (h - th) // 2)
    w0 = max(0, (w - tw) // 2)
    return arr[..., h0 : h0 + th, w0 : w0 + tw]


def center_crop_np(arr: np.ndarray, shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    h, w = arr.shape[-2], arr.shape[-1]
    th, tw = shape
    h0 = max(0, (h - th) // 2)
    w0 = max(0, (w - tw) // 2)
    return arr[..., h0 : h0 + th, w0 : w0 + tw]


def rss_from_kspace_np(k_mc: np.ndarray) -> np.ndarray:
    img_c = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k_mc, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )
    rss = np.sqrt(np.sum(np.abs(img_c) ** 2, axis=0))
    return center_crop_np(rss, (320, 320)).astype(np.float32)


def make_mask_1d(h: int, w: int, accel: float, mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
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
    return np.broadcast_to(m1d[None, :], (h, w)).copy()


def compute_espirit_mps(full_k: np.ndarray) -> np.ndarray:
    _, _, w = full_k.shape
    n_low = max(4, int(round(w * 0.08)))
    pad = (w - n_low + 1) // 2
    acs_1d = np.zeros(w, dtype=bool)
    acs_1d[pad : pad + n_low] = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c, h, w = full_k.shape
    ch, cw = min(24, n_low), min(24, n_low)
    h0, w0 = h // 2 - ch // 2, w // 2 - cw // 2
    with torch.no_grad():
        k_acs = np.zeros_like(full_k)
        k_acs[:, :, acs_1d] = full_k[:, :, acs_1d]
        cal = torch.from_numpy(k_acs[:, h0:h0+ch, w0:w0+cw]).to(dev)
        patches = cal.unfold(1, 6, 1).unfold(2, 6, 1)
        mat = patches.permute(1, 2, 0, 3, 4).reshape(-1, c * 36)
        _, s_vals, vh = torch.linalg.svd(mat, full_matrices=False)
        v_sig = vh[s_vals > 0.02 * s_vals[0]].reshape(-1, c, 6, 6)
        ker = torch.conj(torch.flip(v_sig, dims=(-2, -1)))
        pad_k = torch.zeros((ker.shape[0], c, h, w), dtype=torch.complex64, device=dev)
        kh0, kw0 = h // 2 - 3, w // 2 - 3
        pad_k[:, :, kh0:kh0+6, kw0:kw0+6] = ker
        img_ker = ifft2c_t(pad_k) * float(np.sqrt(h * w) / 6.0)
        img_ker = img_ker.permute(2, 3, 0, 1)
        g_mat = torch.einsum("hwmc,hwmd->hwcd", img_ker.conj(), img_ker)
        v = torch.ones((h, w, c, 1), dtype=torch.complex64, device=dev) / float(np.sqrt(c))
        for _ in range(30):
            v = g_mat @ v
            lam = torch.linalg.norm(v, dim=2, keepdim=True)
            v = v / torch.clamp(lam, min=1e-12)
        lam = lam.squeeze(-1).squeeze(-1)
        mps = v.squeeze(-1).permute(2, 0, 1)
        mps = mps * torch.exp(-1j * torch.angle(mps[0:1]))
        rss = torch.sqrt(torch.sum(torch.abs(mps) ** 2, dim=0, keepdim=True))
        mps = torch.where(rss > 1e-8, mps / torch.clamp(rss, min=1e-8), torch.zeros_like(mps))
        return mps.cpu().numpy().astype(np.complex64)


class ResDenoiser(nn.Module):
    def __init__(self, ch: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, 2, 3, padding=1),
        )

    def forward(self, x_cplx: torch.Tensor) -> torch.Tensor:
        # x_cplx: (B, 1, H, W) complex64
        x_2ch = torch.cat([x_cplx.real, x_cplx.imag], dim=1)
        out_2ch = x_2ch + self.net(x_2ch)
        return torch.complex(out_2ch[:, 0:1], out_2ch[:, 1:2])


class UnrolledMoDL(nn.Module):
    def __init__(self, n_cascades: int = 6, cg_iters: int = 5, ch: int = 48):
        super().__init__()
        self.n_cascades = n_cascades
        self.cg_iters = cg_iters
        self.denoiser = ResDenoiser(ch=ch)
        self.raw_lam = nn.Parameter(torch.tensor(-1.5))  # softplus(-1.5)+0.05 ~= 0.25

    def dc_cg(self, z: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, mps: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        # Solve (A^H A + lam * I) x = b + lam * z
        def ata(u: torch.Tensor) -> torch.Tensor:
            ku = fft2c_t(mps * u) * mask
            return torch.sum(torch.conj(mps) * ifft2c_t(ku), dim=1, keepdim=True) + lam * u

        rhs = b + lam * z
        x = z.clone()
        r = rhs - ata(x)
        p = r.clone()
        rsold = torch.real(torch.sum(torch.conj(r) * r, dim=(-3, -2, -1), keepdim=True))
        for _ in range(self.cg_iters):
            Ap = ata(p)
            alpha = rsold / (torch.real(torch.sum(torch.conj(p) * Ap, dim=(-3, -2, -1), keepdim=True)) + 1e-8)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.real(torch.sum(torch.conj(r) * r, dim=(-3, -2, -1), keepdim=True))
            p = r + (rsnew / (rsold + 1e-8)) * p
            rsold = rsnew
        return x

    def forward(self, k_in: torch.Tensor, mask: torch.Tensor, mps: torch.Tensor) -> torch.Tensor:
        # k_in: (B, C, H, W) complex, mask: (B, 1, H, W) float, mps: (B, C, H, W) complex
        b0 = torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=1, keepdim=True)
        scale = torch.amax(torch.abs(b0), dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        b_n = b0 / scale
        x = b_n
        lam = F.softplus(self.raw_lam) + 0.05
        for _ in range(self.n_cascades):
            z = self.denoiser(x)
            x = self.dc_cg(z, b_n, mask, mps, lam)
        return x * scale


def load_slice_pool(vol_ids: List[str], id_to_path: Dict[str, str], slices_per_vol: int, tag: str) -> List[Dict]:
    items = []
    for idx, fid in enumerate(vol_ids):
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
        n_s = k_vol.shape[0]
        s_indices = np.linspace(n_s // 5, 4 * n_s // 5, slices_per_vol, dtype=int)
        for s_idx in s_indices:
            full_k = k_vol[int(s_idx)].astype(np.complex64)
            mps = compute_espirit_mps(full_k)
            img_c = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(full_k, axes=(-2, -1)), axes=(-2, -1), norm="ortho"), axes=(-2, -1))
            gt_full = np.abs(np.sum(np.conj(mps) * img_c, axis=0))
            gt_320 = center_crop_np(gt_full, (320, 320)).astype(np.float32)
            items.append(
                {
                    "k_full": full_k,
                    "mps_r": mps.real.astype(np.float16),
                    "mps_i": mps.imag.astype(np.float16),
                    "gt_320": gt_320,
                }
            )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(vol_ids):
            print(f"[{tag}] 已预计算灵敏度图 {idx + 1}/{len(vol_ids)} | 切片总数={len(items)}", flush=True)
    return items


def loss_fn(pred_320: torch.Tensor, gt_320: torch.Tensor) -> torch.Tensor:
    scale = gt_320.mean().clamp(min=1e-8)
    l1 = F.l1_loss(pred_320 / scale, gt_320 / scale)
    gx_p = pred_320[..., :, 1:] - pred_320[..., :, :-1]
    gx_g = gt_320[..., :, 1:] - gt_320[..., :, :-1]
    gy_p = pred_320[..., 1:, :] - pred_320[..., :-1, :]
    gy_g = gt_320[..., 1:, :] - gt_320[..., :-1, :]
    grad_l1 = (F.l1_loss(gx_p / scale, gx_g / scale) + F.l1_loss(gy_p / scale, gy_g / scale)) * 0.5
    return l1 + 0.3 * grad_l1


def eval_val(model: nn.Module, val_items: List[Dict], device: torch.device) -> float:
    model.eval()
    ssims = []
    with torch.no_grad():
        for i, it in enumerate(val_items):
            full_k = it["k_full"]
            _, h, w = full_k.shape
            mask_np = make_mask_1d(h, w, accel=4.0, mode="random" if i % 2 == 0 else "equispaced", seed=2000 + i)
            k_in = torch.from_numpy(full_k * mask_np[None, :, :]).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device)
            mps_t = torch.complex(
                torch.from_numpy(it["mps_r"]).float().to(device),
                torch.from_numpy(it["mps_i"]).float().to(device),
            ).unsqueeze(0)
            out = model(k_in, mask_t, mps_t)
            pred_320 = center_crop_t(torch.abs(out), (320, 320)).squeeze().cpu().numpy()
            gt_320 = it["gt_320"]
            dr = float(gt_320.max() - gt_320.min()) + 1e-8
            ssims.append(float(ssim(gt_320, pred_320, data_range=dr)))
    return float(np.mean(ssims))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--train-vols", type=int, default=50)
    parser.add_argument("--val-vols", type=int, default=15)
    parser.add_argument("--train-slices", type=int, default=5)
    parser.add_argument("--val-slices", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/checkpoints/unrolled_modl.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training UnrolledMoDL on device: {device}", flush=True)

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_items = load_slice_pool(splits["probe_train"][: args.train_vols], splits["id_to_path"], args.train_slices, "probe_train")
    val_items = load_slice_pool(splits["probe_val"][: args.val_vols], splits["id_to_path"], args.val_slices, "probe_val")

    model = UnrolledMoDL(n_cascades=6, cg_iters=5, ch=48).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(42)

    best_ssim = -1.0
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        optimizer.zero_grad(set_to_none=True)
        tot_loss = 0.0

        for step, idx in enumerate(order, start=1):
            it = train_items[int(idx)]
            full_k = it["k_full"]
            _, h, w = full_k.shape
            accel = float(rng.choice([4.0, 4.0, 6.0]))
            mode = "random" if rng.random() < 0.6 else "equispaced"
            mask_np = make_mask_1d(h, w, accel=accel, mode=mode, seed=ep * 10000 + step)

            # 注入轻度热噪声提升泛化性
            rms = float(np.sqrt(np.mean(np.abs(full_k) ** 2))) + 1e-12
            sig = float(rng.uniform(0.005, 0.02)) * rms / np.sqrt(2.0)
            noise = (rng.normal(0.0, sig, full_k.shape) + 1j * rng.normal(0.0, sig, full_k.shape)).astype(np.complex64)
            k_in_np = ((full_k + noise) * mask_np[None, :, :]).astype(np.complex64)

            k_in = torch.from_numpy(k_in_np).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device)
            mps_t = torch.complex(
                torch.from_numpy(it["mps_r"]).float().to(device),
                torch.from_numpy(it["mps_i"]).float().to(device),
            ).unsqueeze(0)
            gt_t = torch.from_numpy(it["gt_320"]).unsqueeze(0).to(device)

            out = model(k_in, mask_t, mps_t)
            pred_320 = center_crop_t(torch.abs(out), (320, 320)).squeeze(1)
            loss = loss_fn(pred_320, gt_t) / 4.0
            loss.backward()
            tot_loss += float(loss.item() * 4.0)

            if step % 4 == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_ssim = eval_val(model, val_items, device)
        print(f"[Epoch {ep:02d}/{args.epochs}] train_loss={tot_loss/len(order):.4f} | val_static_SSIM={val_ssim:.4f}", flush=True)
        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save({"model": model.state_dict(), "best_val_ssim": best_ssim}, args.out_ckpt)

    print(f"训练完成! 最佳静态验证 SSIM={best_ssim:.4f} | 权重已保存: {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
