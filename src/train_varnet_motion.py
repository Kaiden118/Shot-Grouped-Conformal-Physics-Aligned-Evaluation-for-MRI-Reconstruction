#!/usr/bin/env python3
"""
Train an independent end-to-end Motion-Augmented fastMRI VarNet (`motion_varnet`)
on `probe_train` with simulated shot-grouped motion corruption (and no explicit
pose estimator at inference), selecting the checkpoint on `probe_val`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fastmri.models import VarNet
from skimage.metrics import structural_similarity as ssim

from exp_plan_a_core import center_crop
from exp_plan_a_full import simulate_scan_etl
from train_unrolled_mc import center_crop_t, loss_fn
from train_varnet_mc import load_varnet_pool, varnet_forward_complex


def eval_val_mixed(model: VarNet, val_items, device: torch.device) -> float:
    model.eval()
    ssims = []
    with torch.no_grad():
        for i, it in enumerate(val_items):
            fk = it["k_full"]
            _, _, w = fk.shape
            is_motion = (i % 2 == 1)
            cfg = {
                "accel": 4.0,
                "mode": "random" if i % 3 != 0 else "equispaced",
                "motion_std": 4.5 if is_motion else 0.0,
                "corrupt_frac": 0.50 if is_motion else 0.0,
                "noise_rel": 0.01,
                "etl": 3 if is_motion else 1,
            }
            sim = simulate_scan_etl(fk, cfg, n_shots=4, seed=2000 + i)
            k_in = torch.from_numpy(sim["k_meas"]).unsqueeze(0).to(device)
            m1d = torch.from_numpy(sim["mask_2d"][0] > 0.5).view(1, 1, 1, w, 1).to(device)
            _, x_comb = varnet_forward_complex(model, k_in, m1d)
            p320 = center_crop(torch.abs(x_comb).squeeze(0).cpu().numpy(), (320, 320))
            gt = it["gt_320"]
            ssims.append(float(ssim(gt, p320, data_range=float(gt.max() - gt.min()) + 1e-8)))
    return float(np.mean(ssims))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--train-slices", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--init-ckpt", type=Path, default=Path("outputs/checkpoints/official_varnet.pt"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/checkpoints/motion_varnet.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.load(open(args.splits, "r", encoding="utf-8"))

    train_items = load_varnet_pool(splits["probe_train"], splits["id_to_path"], args.train_slices, "probe_train", device)
    val_items = load_varnet_pool(splits["probe_val"], splits["id_to_path"], 2, "probe_val", device)

    model = VarNet(num_cascades=8, chans=18, pools=4, sens_chans=8, sens_pools=4).to(device)
    if args.init_ckpt and args.init_ckpt.exists():
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=True)["model"])
        print(f"Initialized from {args.init_ckpt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(1077)

    best_ssim = -1.0
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training Motion-Augmented VarNet (epochs={args.epochs}, train_slices={len(train_items)})", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_items))
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, idx in enumerate(order, start=1):
            it = train_items[int(idx)]
            fk = it["k_full"]
            _, _, w = fk.shape
            use_motion = rng.random() < 0.75
            cfg = {
                "accel": float(rng.choice([4.0, 4.0, 6.0])),
                "mode": "random" if rng.random() < 0.65 else "equispaced",
                "motion_std": float(rng.uniform(2.0, 6.5)) if use_motion else 0.0,
                "corrupt_frac": float(rng.choice([0.25, 0.50, 0.75, 1.0])) if use_motion else 0.0,
                "noise_rel": float(rng.uniform(0.005, 0.03)),
                "etl": int(rng.choice([1, 3, 6])) if use_motion else 1,
            }
            sim = simulate_scan_etl(fk, cfg, n_shots=4, seed=ep * 10000 + step)
            k_in = torch.from_numpy(sim["k_meas"]).unsqueeze(0).to(device)
            m1d = torch.from_numpy(sim["mask_2d"][0] > 0.5).view(1, 1, 1, w, 1).to(device)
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
        v_ssim = eval_val_mixed(model, val_items, device)
        print(f"[Motion-VarNet Ep {ep:02d}/{args.epochs}] loss={tot_loss/len(order):.4f} | val_mixed_SSIM={v_ssim:.4f}", flush=True)
        if v_ssim > best_ssim:
            best_ssim = v_ssim
            torch.save({"model": model.state_dict(), "best_val_mixed_ssim": best_ssim}, args.out_ckpt)
    print(f"Motion-Augmented VarNet 训练完成! 最佳混合 SSIM={best_ssim:.4f} -> {args.out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
