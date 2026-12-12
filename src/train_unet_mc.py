import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim

from exp_plan_a_core import ifft2c_t
from train_unrolled_mc import center_crop_t, load_slice_pool, loss_fn, make_mask_1d


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ComplexUNet(nn.Module):
    """Image-domain residual complex U-Net without unrolled data-consistency cascades."""
    def __init__(self, ch: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(2, ch)
        self.enc2 = ConvBlock(ch, ch * 2)
        self.enc3 = ConvBlock(ch * 2, ch * 4)
        self.bot = ConvBlock(ch * 4, ch * 8)
        self.up3 = nn.ConvTranspose2d(ch * 8, ch * 4, 2, stride=2)
        self.dec3 = ConvBlock(ch * 8, ch * 4)
        self.up2 = nn.ConvTranspose2d(ch * 4, ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(ch * 4, ch * 2)
        self.up1 = nn.ConvTranspose2d(ch * 2, ch, 2, stride=2)
        self.dec1 = ConvBlock(ch * 2, ch)
        self.out_conv = nn.Conv2d(ch, 2, 1)

    def forward(self, k_in: torch.Tensor, mask: torch.Tensor, mps: torch.Tensor) -> torch.Tensor:
        b0 = torch.sum(torch.conj(mps) * ifft2c_t(k_in), dim=1, keepdim=True)
        scale = torch.amax(torch.abs(b0), dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        x_n = b0 / scale
        _, _, h, w = x_n.shape
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        x_2ch = torch.cat([x_n.real, x_n.imag], dim=1)
        if ph > 0 or pw > 0:
            x_2ch = F.pad(x_2ch, (0, pw, 0, ph))

        e1 = self.enc1(x_2ch)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(F.avg_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out_2ch = x_2ch + self.out_conv(d1)
        if ph > 0 or pw > 0:
            out_2ch = out_2ch[..., :h, :w]
        out_c = torch.complex(out_2ch[:, 0:1], out_2ch[:, 1:2])
        return out_c * scale


def eval_val(model: nn.Module, val_items, device: torch.device) -> float:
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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/checkpoints/complex_unet.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.load(open(args.splits, "r", encoding="utf-8"))
    train_items = load_slice_pool(splits["probe_train"], splits["id_to_path"], 5, "probe_train")
    val_items = load_slice_pool(splits["probe_val"], splits["id_to_path"], 2, "probe_val")

    model = ComplexUNet(ch=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(123)
    best_ssim = -1.0
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, idx in enumerate(order, start=1):
            it = train_items[int(idx)]
            full_k = it["k_full"]
            _, h, w = full_k.shape
            accel = float(rng.choice([4.0, 4.0, 6.0]))
            mode = "random" if rng.random() < 0.6 else "equispaced"
            mask_np = make_mask_1d(h, w, accel=accel, mode=mode, seed=ep * 10000 + step)
            rms = float(np.sqrt(np.mean(np.abs(full_k) ** 2))) + 1e-12
            sig = float(rng.uniform(0.005, 0.02)) * rms / np.sqrt(2.0)
            noise = (rng.normal(0.0, sig, full_k.shape) + 1j * rng.normal(0.0, sig, full_k.shape)).astype(np.complex64)
            k_in = torch.from_numpy(((full_k + noise) * mask_np[None]).astype(np.complex64)).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device)
            mps_t = torch.complex(
                torch.from_numpy(it["mps_r"]).float().to(device),
                torch.from_numpy(it["mps_i"]).float().to(device),
            ).unsqueeze(0)
            gt_t = torch.from_numpy(it["gt_320"]).unsqueeze(0).to(device)

            pred_320 = center_crop_t(torch.abs(model(k_in, mask_t, mps_t)), (320, 320)).squeeze(1)
            loss = loss_fn(pred_320, gt_t) / 4.0
            loss.backward()
            tot_loss += float(loss.item() * 4.0)
            if step % 4 == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sch.step()
        v_ssim = eval_val(model, val_items, device)
        print(f"[UNet Ep {ep:02d}/{args.epochs}] loss={tot_loss/len(order):.4f} | val_static_SSIM={v_ssim:.4f}", flush=True)
        if v_ssim > best_ssim:
            best_ssim = v_ssim
            torch.save({"model": model.state_dict(), "best_val_ssim": best_ssim}, args.out_ckpt)
    print(f"ComplexUNet 训练完成! 最佳静态 SSIM={best_ssim:.4f} -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
