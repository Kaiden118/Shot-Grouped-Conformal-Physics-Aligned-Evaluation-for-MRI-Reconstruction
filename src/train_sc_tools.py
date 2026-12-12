import argparse
import json
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from fastmri.models import Unet

from degradation_sim import (
    center_crop,
    ifft2c,
    simulate_compound_scan,
)


def complex_to_chans(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([x.real, x.imag], axis=0).astype(np.float32))


def pad_to_16(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    _, _, h, w = x.shape
    ph = (16 - h % 16) % 16
    pw = (16 - w % 16) % 16
    if ph > 0 or pw > 0:
        x = F.pad(x, (0, pw, 0, ph))
    return x, (h, w)


class FastMRICompoundDataset(Dataset):
    def __init__(self, splits_path: Path, split_name: str, mode: str, slices_per_vol: int = 16, seed: int = 42):
        with open(splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        self.mode = mode  # "clean" or "motion"
        self.samples = []
        self.seed = seed

        for fid in splits[split_name]:
            p = Path(splits["id_to_path"][fid])
            with h5py.File(p, "r") as hf:
                n_s = hf["kspace"].shape[0]
            indices = np.linspace(n_s // 5, 4 * n_s // 5, min(slices_per_vol, n_s), dtype=int)
            for s in indices:
                self.samples.append((str(p), int(s)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, s_idx = self.samples[idx]
        with h5py.File(path, "r") as hf:
            full_k = hf["kspace"][s_idx].astype(np.complex64)

        rng = np.random.default_rng(self.seed + idx)
        accel = float(rng.choice([4.0, 6.0, 8.0]))
        shot_size = int(rng.choice([48, 64, 80]))

        if self.mode == "clean":
            m_std, c_frac, n_rel = 0.0, 0.0, 0.01
        else:
            m_std = float(rng.choice([0.0, 2.0, 4.0, 6.0]))
            c_frac = float(rng.uniform(0.3, 0.7))
            n_rel = float(rng.uniform(0.01, 0.03))

        sim = simulate_compound_scan(
            full_k,
            accel=accel,
            mask_mode="random",
            shot_size=shot_size,
            motion_std_px=m_std,
            corrupt_shot_frac=c_frac,
            noise_rel_std=n_rel,
            seed=int(rng.integers(0, 10**7)),
        )
        img_zf = ifft2c(sim.kspace_measured)
        img_gt_complex = ifft2c(full_k)
        scale = float(np.max(np.abs(img_zf))) + 1e-12

        x_in = complex_to_chans(img_zf / scale)
        x_gt = complex_to_chans(img_gt_complex / scale)
        return x_in, x_gt


def train_one_model(mode: str, splits_path: Path, out_ckpt: Path, epochs: int, lr: float, accum_steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_tr = FastMRICompoundDataset(splits_path, "probe_train", mode=mode, slices_per_vol=16, seed=42)
    ds_va = FastMRICompoundDataset(splits_path, "probe_val", mode=mode, slices_per_vol=8, seed=999)

    dl_tr = DataLoader(ds_tr, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = Unet(in_chans=2, out_chans=2, chans=32, num_pool_layers=4, drop_prob=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = 1e9
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== 开始训练 [{mode}] 工具 | train_slices={len(ds_tr)} | val_slices={len(ds_va)} ===")

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss = 0.0
        for step, (x_in, x_gt) in enumerate(dl_tr, start=1):
            x_in, x_gt = x_in.to(device), x_gt.to(device)
            x_pad, (h, w) = pad_to_16(x_in)
            pred = x_in + model(x_pad)[:, :, :h, :w]

            mag_pred = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-12)
            mag_gt = torch.sqrt(x_gt[:, 0] ** 2 + x_gt[:, 1] ** 2 + 1e-12)
            h0, w0 = max(0, (h - 320) // 2), max(0, (w - 320) // 2)
            loss_complex = F.l1_loss(pred, x_gt)
            loss_mag = F.l1_loss(mag_pred[:, h0 : h0 + 320, w0 : w0 + 320], mag_gt[:, h0 : h0 + 320, w0 : w0 + 320])
            loss = (loss_complex + 0.5 * loss_mag) / accum_steps
            loss.backward()
            tr_loss += float(loss.item()) * accum_steps

            if step % accum_steps == 0 or step == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x_in, x_gt in dl_va:
                x_in, x_gt = x_in.to(device), x_gt.to(device)
                x_pad, (h, w) = pad_to_16(x_in)
                pred = x_in + model(x_pad)[:, :, :h, :w]
                mag_pred = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-12)
                mag_gt = torch.sqrt(x_gt[:, 0] ** 2 + x_gt[:, 1] ** 2 + 1e-12)
                h0, w0 = max(0, (h - 320) // 2), max(0, (w - 320) // 2)
                va_loss += float(
                    F.l1_loss(pred, x_gt)
                    + 0.5 * F.l1_loss(mag_pred[:, h0 : h0 + 320, w0 : w0 + 320], mag_gt[:, h0 : h0 + 320, w0 : w0 + 320])
                )
        va_loss /= max(1, len(dl_va))
        print(f"[{mode}] Epoch {ep:02d}/{epochs} | train_loss={tr_loss/len(dl_tr):.4f} | val_loss={va_loss:.4f}")
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model": model.state_dict(), "mode": mode, "chans": 32}, out_ckpt)
            print(f"  -> 保存最佳权重: {out_ckpt}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--accum-steps", type=int, default=8)
    args = parser.parse_args()

    train_one_model("clean", args.splits, Path("checkpoints/sc_clean_unet.pt"), args.epochs, args.lr, args.accum_steps)
    train_one_model("motion", args.splits, Path("checkpoints/sc_motion_unet.pt"), args.epochs, args.lr, args.accum_steps)


if __name__ == "__main__":
    main()