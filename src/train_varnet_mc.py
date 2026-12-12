import argparse
import json
from pathlib import Path
from typing import Dict, List

import fastmri
from fastmri.models import VarNet
import h5py
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from exp_plan_a_core import center_crop, compute_espirit_mps
from train_unrolled_mc import center_crop_t, loss_fn, make_mask_1d


def load_varnet_pool(vol_ids: List[str], id_to_path: Dict[str, str], slices_per_vol: int, tag: str, device: torch.device):
    items = []
    for idx, fid in enumerate(vol_ids):
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
        n_s = k_vol.shape[0]
        s_indices = np.linspace(n_s // 5, 4 * n_s // 5, slices_per_vol, dtype=int)
        for s_idx in s_indices:
            fk = k_vol[int(s_idx)].astype(np.complex64)
            _, _, w = fk.shape
            n_low = max(4, int(round(w * 0.08)))
            pad = (w - n_low + 1) // 2
            acs_1d = np.zeros(w, dtype=bool)
            acs_1d[pad : pad + n_low] = True
            mps = compute_espirit_mps(fk, acs_1d, device)
            img_c = torch.fft.fftshift(
                torch.fft.ifft2(torch.fft.ifftshift(torch.from_numpy(fk).to(device), dim=(-2, -1)), dim=(-2, -1), norm="ortho"),
                dim=(-2, -1),
            )
            gt_320 = center_crop_t(torch.abs(torch.sum(torch.conj(mps) * img_c, dim=0)), (320, 320)).cpu().numpy().astype(np.float32)
            items.append({"k_full": fk, "gt_320": gt_320})
        if (idx + 1) % 10 == 0 or (idx + 1) == len(vol_ids):
            print(f"[{tag}] 已准备 {idx + 1}/{len(vol_ids)} | 切片={len(items)}", flush=True)
    return items


def varnet_forward_complex(model: VarNet, k_in: torch.Tensor, mask_1d: torch.Tensor):
    """Run official VarNet cascades and return (kspace_pred_cplx, x_coil_combined_cplx)."""
    # k_in: (B, C, H, W) complex64; mask_1d: (B, 1, 1, W, 1) bool
    masked_k = torch.view_as_real(k_in.contiguous())
    sens_maps = model.sens_net(masked_k, mask_1d)
    k_pred = masked_k.clone()
    for cascade in model.cascades:
        k_pred = cascade(k_pred, masked_k, mask_1d, sens_maps)
    img_coils = torch.view_as_complex(fastmri.ifft2c(k_pred).contiguous())
    s_cplx = torch.view_as_complex(sens_maps.contiguous())
    x_comb = torch.sum(torch.conj(s_cplx) * img_coils, dim=1)
    k_pred_cplx = torch.view_as_complex(k_pred.contiguous())
    return k_pred_cplx, x_comb


def eval_val(model: VarNet, val_items, device: torch.device) -> float:
    model.eval()
    ssims = []
    with torch.no_grad():
        for i, it in enumerate(val_items):
            fk = it["k_full"]
            _, h, w = fk.shape
            m2d = make_mask_1d(h, w, accel=4.0, mode="random" if i % 2 == 0 else "equispaced", seed=2000 + i)
            k_in = torch.from_numpy(fk * m2d[None]).unsqueeze(0).to(device)
            m1d = torch.from_numpy(m2d[0] > 0.5).view(1, 1, 1, w, 1).to(device)
            _, x_comb = varnet_forward_complex(model, k_in, m1d)
            p320 = center_crop(torch.abs(x_comb).squeeze(0).cpu().numpy(), (320, 320))
            gt = it["gt_320"]
            ssims.append(float(ssim(gt, p320, data_range=float(gt.max() - gt.min()) + 1e-8)))
    return float(np.mean(ssims))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--train-slices", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.load(open(args.splits, "r", encoding="utf-8"))

    train_items = load_varnet_pool(splits["probe_train"], splits["id_to_path"], args.train_slices, "probe_train", device)
    val_items = load_varnet_pool(splits["probe_val"], splits["id_to_path"], 2, "probe_val", device)

    model = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(77)

    best_ssim = -1.0
    if args.resume and args.out_ckpt.exists():
        ck = torch.load(args.out_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        best_ssim = float(ck.get("best_val_ssim", -1.0))
        print(f"Resumed from {args.out_ckpt}, prev_best_ssim={best_ssim:.4f}", flush=True)
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training Official fastMRI VarNet (cascades=8, train_slices={len(train_items)})", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, idx in enumerate(order, start=1):
            it = train_items[int(idx)]
            fk = it["k_full"]
            _, h, w = fk.shape
            accel = float(rng.choice([4.0, 4.0, 6.0]))
            mode = "random" if rng.random() < 0.6 else "equispaced"
            m2d = make_mask_1d(h, w, accel=accel, mode=mode, seed=ep * 10000 + step)
            rms = float(np.sqrt(np.mean(np.abs(fk) ** 2))) + 1e-12
            sig = float(rng.uniform(0.005, 0.02)) * rms / np.sqrt(2.0)
            noise = (rng.normal(0.0, sig, fk.shape) + 1j * rng.normal(0.0, sig, fk.shape)).astype(np.complex64)
            k_in = torch.from_numpy(((fk + noise) * m2d[None]).astype(np.complex64)).unsqueeze(0).to(device)
            m1d = torch.from_numpy(m2d[0] > 0.5).view(1, 1, 1, w, 1).to(device)
            gt_t = torch.from_numpy(it["gt_320"]).unsqueeze(0).to(device)

            _, x_comb = varnet_forward_complex(model, k_in, m1d)
            p320 = center_crop_t(torch.abs(x_comb), (320, 320))
            loss = loss_fn(p320, gt_t) / 4.0
            loss.backward()
            tot_loss += float(loss.item() * 4.0)
            if step % 4 == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sch.step()
        v_ssim = eval_val(model, val_items, device)
        print(f"[VarNet Ep {ep:02d}/{args.epochs}] loss={tot_loss/len(order):.4f} | val_static_SSIM={v_ssim:.4f}", flush=True)
        if v_ssim > best_ssim:
            best_ssim = v_ssim
            torch.save({"model": model.state_dict(), "best_val_ssim": best_ssim}, args.out_ckpt)
    print(f"官方 VarNet 训练完成! 最佳静态 SSIM={best_ssim:.4f} -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
