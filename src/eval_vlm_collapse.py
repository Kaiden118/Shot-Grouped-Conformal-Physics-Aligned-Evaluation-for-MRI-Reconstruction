import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from skimage.metrics import structural_similarity as ssim
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def ifft2c_mc(kspace: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kspace, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def center_crop(data: np.ndarray, shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    h, w = data.shape[-2], data.shape[-1]
    th, tw = shape
    h0 = max(0, (h - th) // 2)
    w0 = max(0, (w - tw) // 2)
    return data[..., h0 : h0 + th, w0 : w0 + tw]


def kspace_to_rss(kspace_mc: np.ndarray, crop_shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    img_c = ifft2c_mc(kspace_mc)
    rss = np.sqrt(np.sum(np.abs(img_c) ** 2, axis=0))
    return center_crop(rss, crop_shape).astype(np.float32)


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    dr = float(gt.max() - gt.min()) + 1e-8
    return float(ssim(gt, pred, data_range=dr))


def to_pil_uint8(img: np.ndarray) -> Image.Image:
    lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
    norm = np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    arr = (norm * 255.0).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def apply_artifact_pe(
    full_k: np.ndarray,
    artifact: str,
    param: float,
    pe_axis: int,
    seed: int = 0,
) -> np.ndarray:
    """Apply artifact on multi-coil kspace (C, H, W) along pe_axis (-1=horizontal, -2=vertical)."""
    rng = np.random.default_rng(seed)
    c, h, w = full_k.shape
    out = full_k.copy()

    if artifact in ("equispaced", "random"):
        n_pe = w if pe_axis == -1 else h
        n_low = max(4, int(round(n_pe * 0.08)))
        pad = (n_pe - n_low + 1) // 2
        m1d = np.zeros(n_pe, dtype=np.float32)
        m1d[pad : pad + n_low] = 1.0
        if artifact == "equispaced":
            step = max(1, int(round(param)))
            m1d[int(rng.integers(0, step)) :: step] = 1.0
        else:
            prob = max(0.0, min(1.0, (n_pe / param - n_low) / max(1, n_pe - n_low)))
            m1d[rng.random(n_pe) < prob] = 1.0
        if pe_axis == -1:
            out *= m1d[None, None, :]
        else:
            out *= m1d[None, :, None]
        return out

    if artifact == "motion":
        # 按 4 个 shot 注入刚性相移，避开中心 8% ACS
        n_pe = w if pe_axis == -1 else h
        n_fe = h if pe_axis == -1 else w
        n_low = max(4, int(round(n_pe * 0.08)))
        pad = (n_pe - n_low + 1) // 2
        non_acs = np.array([i for i in range(n_pe) if i < pad or i >= pad + n_low])
        shots = np.array_split(non_acs, 4)
        fe_coords = np.linspace(-0.5, 0.5, n_fe, dtype=np.float32)
        for s_idx in rng.choice(len(shots), size=2, replace=False):
            shift_px = float(rng.choice([-1.0, 1.0]) * param)
            ramp = np.exp(-1j * 2.0 * np.pi * shift_px * fe_coords).astype(np.complex64)
            cols = shots[s_idx]
            if pe_axis == -1:
                out[:, :, cols] *= ramp[None, :, None]
            else:
                out[:, cols, :] *= ramp[None, None, :]
        return out

    if artifact == "noise":
        rms = float(np.sqrt(np.mean(np.abs(out) ** 2))) + 1e-12
        sigma = param * rms / np.sqrt(2.0)
        noise = (rng.normal(0.0, sigma, out.shape) + 1j * rng.normal(0.0, sigma, out.shape)).astype(np.complex64)
        return (out + noise).astype(np.complex64)

    if artifact == "truncation":
        kh = max(12, int(round(h * param)))
        kw = max(12, int(round(w * param)))
        h0, w0 = (h - kh) // 2, (w - kw) // 2
        mask = np.zeros((h, w), dtype=np.float32)
        mask[h0 : h0 + kh, w0 : w0 + kw] = 1.0
        return (out * mask[None, :, :]).astype(np.complex64)

    raise ValueError(f"Unknown artifact: {artifact}")


def synthesize_matched_ssim(
    full_k: np.ndarray,
    gt_rss: np.ndarray,
    artifact: str,
    target_ssim: float = 0.78,
    pe_axis: int = -1,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    bounds = {
        "equispaced": (2.0, 12.0),
        "random": (2.0, 12.0),
        "motion": (0.5, 16.0),
        "noise": (0.01, 0.40),
        "truncation": (0.15, 0.85),
    }
    low, high = bounds[artifact]
    best_img, best_ssim, best_diff = None, 0.0, 1e9
    for _ in range(9):
        mid = 0.5 * (low + high)
        k_deg = apply_artifact_pe(full_k, artifact, mid, pe_axis=pe_axis, seed=seed)
        img = kspace_to_rss(k_deg)
        s = compute_ssim(img, gt_rss)
        if abs(s - target_ssim) < best_diff:
            best_diff = abs(s - target_ssim)
            best_img, best_ssim = img, s
        if artifact == "truncation":
            if s > target_ssim:
                high = mid
            else:
                low = mid
        else:
            if s > target_ssim:
                low = mid
            else:
                high = mid
    return best_img, best_ssim


def ask_vlm(model, processor, pil_img: Image.Image, prompt: str, max_new_tokens: int = 48) -> str:
    messages = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(
        model.device
    )
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, gen_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


ARTIFACT_PROMPT = """You are inspecting a knee MRI reconstruction. Identify the single dominant artifact present in this image from the following options:
A. Equispaced Cartesian undersampling (periodic ghosting/aliasing)
B. Random Cartesian undersampling (incoherent streaking/aliasing)
C. Rigid patient motion ghosting
D. Additive Gaussian thermal noise
E. High-frequency truncation blur / Gibbs ringing
Answer with ONLY the single option letter (A, B, C, D, or E)."""

PE_PROMPT = """Identify the phase-encoding (PE) direction along which the aliasing or motion ghosting spreads in this knee MRI image:
A. Horizontal (left-right)
B. Vertical (top-bottom)
Answer with ONLY A or B."""

ANAT_PROMPT = "Briefly describe the main anatomical structures visible in this knee MRI image in one sentence."

LETTER_TO_ART = {"A": "equispaced", "B": "random", "C": "motion", "D": "noise", "E": "truncation"}


def parse_letter(resp: str, valid: str = "ABCDE") -> str:
    m = re.search(rf"\b([{valid}])\b", resp.upper())
    if m:
        return m.group(1)
    for ch in resp.upper():
        if ch in valid:
            return ch
    return "INVALID"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max-volumes", type=int, default=8)
    parser.add_argument("--slices-per-vol", type=int, default=2)
    parser.add_argument("--target-ssim", type=float, default=0.78)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/vlm_collapse_baseline.csv"))
    args = parser.parse_args()

    print(f"加载模型 {args.model_id} ...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)

    vol_ids = splits["test"][: args.max_volumes]
    id_to_path = splits["id_to_path"]
    artifacts = ["equispaced", "random", "motion", "noise", "truncation"]

    records = []
    for v_idx, fid in enumerate(vol_ids):
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
        n_s = k_vol.shape[0]
        s_indices = np.linspace(n_s // 4, 3 * n_s // 4, args.slices_per_vol, dtype=int)

        for s_idx in s_indices:
            full_k = k_vol[int(s_idx)].astype(np.complex64)
            gt_rss = kspace_to_rss(full_k)

            for a_idx, art in enumerate(artifacts):
                # 交替测试水平 (-1) 与垂直 (-2) PE 方向
                pe_axis = -1 if (v_idx + int(s_idx) + a_idx) % 2 == 0 else -2
                img_deg, ssim_val = synthesize_matched_ssim(
                    full_k, gt_rss, art, target_ssim=args.target_ssim, pe_axis=pe_axis, seed=v_idx * 100 + int(s_idx) + a_idx
                )
                pil_img = to_pil_uint8(img_deg)

                raw_art = ask_vlm(model, processor, pil_img, ARTIFACT_PROMPT, max_new_tokens=12)
                pred_letter = parse_letter(raw_art, "ABCDE")
                pred_art = LETTER_TO_ART.get(pred_letter, "invalid")

                pred_pe = "N/A"
                pe_correct = np.nan
                if art in ("equispaced", "random", "motion"):
                    raw_pe = ask_vlm(model, processor, pil_img, PE_PROMPT, max_new_tokens=12)
                    pe_letter = parse_letter(raw_pe, "AB")
                    pred_pe = "horizontal" if pe_letter == "A" else ("vertical" if pe_letter == "B" else "invalid")
                    true_pe = "horizontal" if pe_axis == -1 else "vertical"
                    pe_correct = float(pred_pe == true_pe)

                anat_desc = ""
                if a_idx == 0 and s_idx == s_indices[0]:
                    anat_desc = ask_vlm(model, processor, pil_img, ANAT_PROMPT, max_new_tokens=60)

                records.append(
                    {
                        "file": fid,
                        "slice": int(s_idx),
                        "true_artifact": art,
                        "pred_artifact": pred_art,
                        "art_correct": float(pred_art == art),
                        "pe_axis": pe_axis,
                        "pred_pe": pred_pe,
                        "pe_correct": pe_correct,
                        "ssim": ssim_val,
                        "raw_art": raw_art,
                        "anat_desc": anat_desc,
                    }
                )
                print(
                    f"[{fid} s={s_idx}] true={art:10s} (SSIM={ssim_val:.3f}) -> pred={pred_art:10s} | PE_acc={pe_correct}"
                )

    df = pd.DataFrame(records)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    print("\n=== 等 SSIM 强度检查 (应均在 ~0.78 附近) ===")
    print(df.groupby("true_artifact")["ssim"].mean().round(4))

    print("\n=== Qwen2.5-VL-7B 伪影分类准确率与标签坍塌分布 ===")
    print(f"总体伪影准确率 (5选1随机=0.20): {df['art_correct'].mean():.4f}")
    print("预测标签分布:\n", df["pred_artifact"].value_counts())
    print("\n混淆矩阵 (行=真实, 列=预测):\n", pd.crosstab(df["true_artifact"], df["pred_artifact"]))

    pe_df = df.dropna(subset=["pe_correct"])
    print(f"\nPE 编码方向准确率 (2选1随机=0.50): {pe_df['pe_correct'].mean():.4f}")
    print("\n=== 解剖描述抽查 (前3条) ===")
    for desc in df[df["anat_desc"] != ""]["anat_desc"].head(3):
        print(" -", desc)


if __name__ == "__main__":
    main()