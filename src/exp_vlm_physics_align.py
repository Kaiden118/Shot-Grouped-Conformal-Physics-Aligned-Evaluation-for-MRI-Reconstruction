import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from PIL import Image
from qwen_vl_utils import process_vision_info
from skimage.metrics import structural_similarity as ssim
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


ARTIFACTS = ["equispaced", "random", "motion", "noise", "truncation"]
LETTER_TO_ART = {"A": "equispaced", "B": "random", "C": "motion", "D": "noise", "E": "truncation"}
ART_TO_LETTER = {v: k for k, v in LETTER_TO_ART.items()}
PHYS_TOKEN = "<|phys|>"
NUM_PHYS_TOKENS = 4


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
    return Image.fromarray((norm * 255.0).astype(np.uint8)).convert("RGB")


def apply_artifact_pe(
    full_k: np.ndarray,
    artifact: str,
    param: float,
    pe_axis: int,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return degraded multi-coil kspace (C,H,W), 2D mask (H,W), and boolean ACS 1D mask along PE."""
    rng = np.random.default_rng(seed)
    _, h, w = full_k.shape
    out = full_k.copy()
    n_pe = w if pe_axis == -1 else h
    n_fe = h if pe_axis == -1 else w
    n_low = max(4, int(round(n_pe * 0.08)))
    pad = (n_pe - n_low + 1) // 2
    acs_1d = np.zeros(n_pe, dtype=bool)
    acs_1d[pad : pad + n_low] = True
    mask_2d = np.ones((h, w), dtype=np.float32)

    if artifact in ("equispaced", "random"):
        m1d = np.zeros(n_pe, dtype=np.float32)
        m1d[acs_1d] = 1.0
        if artifact == "equispaced":
            step = max(1, int(round(param)))
            m1d[int(rng.integers(0, step)) :: step] = 1.0
        else:
            prob = max(0.0, min(1.0, (n_pe / param - n_low) / max(1, n_pe - n_low)))
            m1d[rng.random(n_pe) < prob] = 1.0
        if pe_axis == -1:
            mask_2d = np.broadcast_to(m1d[None, :], (h, w)).copy()
        else:
            mask_2d = np.broadcast_to(m1d[:, None], (h, w)).copy()
        out *= mask_2d[None, :, :]
        return out, mask_2d, acs_1d

    if artifact == "motion":
        non_acs = np.where(~acs_1d)[0]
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
        return out, mask_2d, acs_1d

    if artifact == "noise":
        rms = float(np.sqrt(np.mean(np.abs(out) ** 2))) + 1e-12
        sigma = param * rms / np.sqrt(2.0)
        noise = (rng.normal(0.0, sigma, out.shape) + 1j * rng.normal(0.0, sigma, out.shape)).astype(np.complex64)
        return (out + noise).astype(np.complex64), mask_2d, acs_1d

    if artifact == "truncation":
        kh = max(12, int(round(h * param)))
        kw = max(12, int(round(w * param)))
        h0, w0 = (h - kh) // 2, (w - kw) // 2
        mask_2d = np.zeros((h, w), dtype=np.float32)
        mask_2d[h0 : h0 + kh, w0 : w0 + kw] = 1.0
        return (out * mask_2d[None, :, :]).astype(np.complex64), mask_2d, acs_1d

    raise ValueError(f"Unknown artifact: {artifact}")


def synthesize_matched_ssim(
    full_k: np.ndarray,
    gt_rss: np.ndarray,
    artifact: str,
    target_ssim: float = 0.78,
    pe_axis: int = -1,
    seed: int = 0,
):
    bounds = {
        "equispaced": (2.0, 14.0),
        "random": (2.0, 14.0),
        "motion": (0.5, 28.0),
        "noise": (0.02, 1.50),
        "truncation": (0.12, 0.85),
    }
    low, high = bounds[artifact]
    best = None
    best_diff = 1e9
    for _ in range(10):
        mid = 0.5 * (low + high)
        k_deg, mask_2d, acs_1d = apply_artifact_pe(full_k, artifact, mid, pe_axis=pe_axis, seed=seed)
        img = kspace_to_rss(k_deg)
        s = compute_ssim(img, gt_rss)
        if abs(s - target_ssim) < best_diff:
            best_diff = abs(s - target_ssim)
            best = (k_deg, mask_2d, acs_1d, img, s)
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
    return best


def extract_16d_kspace_physics(k_meas: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    """
    Extract 16-D scale-invariant complex k-space physics vector covering:
    mask anisotropy/periodicity, PE/FE pure-phase jumps, conjugate symmetry, corner noise floor, and radial energy.
    """
    _, h, w = k_meas.shape
    power_sum = np.sum(np.abs(k_meas) ** 2, axis=0)
    total_power = float(np.sum(power_sum)) + 1e-12

    col_cov = np.mean(mask_2d, axis=0)
    row_cov = np.mean(mask_2d, axis=1)
    sample_ratio = float(np.mean(mask_2d))
    pe_mask_aniso = float(np.log((np.var(col_cov) + 1e-7) / (np.var(row_cov) + 1e-7)))

    def periodic_peak(vec: np.ndarray) -> float:
        v = vec - np.mean(vec)
        if np.sum(v ** 2) < 1e-10:
            return 0.0
        ac = np.correlate(v, v, mode="full")[len(v) - 1 :]
        ac = ac / (ac[0] + 1e-12)
        return float(np.max(np.abs(ac[2 : min(24, len(ac))]))) if len(ac) > 3 else 0.0

    per_x = periodic_peak(col_cov)
    per_y = periodic_peak(row_cov)

    # 相邻采样线复内积相位跳变（剔除最中心 8% 低频以聚焦运动与编码变化）
    def axis_phase_jumps(cov_1d: np.ndarray, axis: int) -> Tuple[float, float]:
        n = len(cov_1d)
        n_low = max(4, int(round(n * 0.08)))
        pad = (n - n_low + 1) // 2
        acs = np.zeros(n, dtype=bool)
        acs[pad : pad + n_low] = True
        adj = (cov_1d[:-1] > 0.5) & (cov_1d[1:] > 0.5) & (~acs[:-1]) & (~acs[1:])
        if not np.any(adj):
            adj = (cov_1d[:-1] > 0.5) & (cov_1d[1:] > 0.5)
        if not np.any(adj):
            return 0.0, 0.0
        if axis == -1:
            inner = np.sum(k_meas[:, :, 1:][:, :, adj] * np.conj(k_meas[:, :, :-1][:, :, adj]), axis=(0, 1))
        else:
            inner = np.sum(k_meas[:, 1:, :][:, adj, :] * np.conj(k_meas[:, :-1, :][:, adj, :]), axis=(0, 2))
        dphi = np.abs(np.angle(inner))
        return float(np.mean(dphi)), float(np.std(dphi))

    pj_x_mean, pj_x_std = axis_phase_jumps(col_cov, axis=-1)
    pj_y_mean, pj_y_std = axis_phase_jumps(row_cov, axis=-2)
    pj_aniso = float(np.log((pj_x_mean + 1e-4) / (pj_y_mean + 1e-4)))

    # 多线圈共轭对称相关性
    m_sym = (mask_2d > 0.5) & (mask_2d[::-1, ::-1] > 0.5)
    if np.sum(m_sym) > 32:
        a = k_meas[:, m_sym]
        b = np.conj(k_meas[:, ::-1, ::-1][:, m_sym])
        conj_corr = float(np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    else:
        conj_corr = 1.0

    # 角落底噪估计与径向能量分布
    ch, cw = max(8, h // 8), max(8, w // 8)
    cmask = np.zeros_like(mask_2d, dtype=bool)
    cmask[:ch, :cw] = True
    cmask[:ch, -cw:] = True
    cmask[-ch:, :cw] = True
    cmask[-ch:, -cw:] = True
    pts = k_meas[:, cmask & (mask_2d > 0.5)]
    if pts.size >= 32:
        vals = np.concatenate([pts.real.ravel(), pts.imag.ravel()])
        mad = float(np.median(np.abs(vals - np.median(vals))))
        sigma_c = max(1e-8, (mad / 0.67448975) * np.sqrt(2.0))
        corner_pow = float(np.median(np.abs(pts) ** 2))
    else:
        sigma_c, corner_pow = 0.0, 0.0

    rms = float(np.sqrt(np.mean(np.abs(k_meas[:, mask_2d > 0.5]) ** 2))) + 1e-12
    rel_noise_log = float(np.log1p((sigma_c / rms) * 1e3))

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt(((yy - cy) / (0.5 * h)) ** 2 + ((xx - cx) / (0.5 * w)) ** 2)
    outer_cov = float(np.mean(mask_2d[dist > 0.65]))
    low_e = float(np.sum(power_sum[dist <= 0.25])) / total_power
    mid_e = float(np.sum(power_sum[(dist > 0.25) & (dist <= 0.65)])) / total_power
    high_e = float(np.sum(power_sum[dist > 0.65])) / total_power
    mid_pow = float(np.median(power_sum[(dist > 0.25) & (dist <= 0.65)])) + 1e-12
    corner_to_mid = float(np.log1p((corner_pow / mid_pow) * 1e2))

    return np.array(
        [
            sample_ratio,
            pe_mask_aniso,
            per_x,
            per_y,
            outer_cov,
            pj_x_mean,
            pj_x_std,
            pj_y_mean,
            pj_y_std,
            pj_aniso,
            conj_corr,
            rel_noise_log,
            corner_to_mid,
            low_e,
            mid_e,
            high_e,
        ],
        dtype=np.float32,
    )


def extract_image_domain_mmrqa_text(img: np.ndarray) -> str:
    """MMRQA-style magnitude-image quality descriptors (no raw k-space) formatted as text."""
    bg = np.concatenate([img[:24, :24].ravel(), img[:24, -24:].ravel()])
    fg = img[80:240, 80:240]
    snr_est = float(np.mean(fg) / (np.std(bg) + 1e-8))
    gx = np.abs(img[:, 1:] - img[:, :-1])
    gy = np.abs(img[1:, :] - img[:-1, :])
    sharp_x = float(np.mean(gx) / (np.mean(img) + 1e-8))
    sharp_y = float(np.mean(gy) / (np.mean(img) + 1e-8))
    return (
        f"[Image Signal Stats: bg_std={np.std(bg):.2e}, est_SNR={snr_est:.2f}, "
        f"grad_x={sharp_x:.3f}, grad_y={sharp_y:.3f}]"
    )


def build_or_load_dataset(
    splits_path: Path,
    knee_csv_path: Path,
    cache_path: Path,
    split_name: str,
    max_volumes: int,
    slices_per_vol: int,
    target_ssim: float,
    seed: int,
) -> List[Dict]:
    if cache_path.exists():
        print(f"从缓存加载数据集: {cache_path}")
        return torch.load(cache_path, weights_only=False)

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    df_csv = pd.read_csv(knee_csv_path)
    file_col = "file" if "file" in df_csv.columns else df_csv.columns[0]

    vol_ids = splits[split_name][:max_volumes]
    id_to_path = splits["id_to_path"]
    rng = np.random.default_rng(seed)

    items = []
    for v_idx, fid in enumerate(vol_ids):
        df_f = df_csv[df_csv[file_col].astype(str) == fid]
        lesion_slices = set(df_f["slice"].astype(int).tolist())
        with h5py.File(id_to_path[fid], "r") as hf:
            k_vol = hf["kspace"][:]
        n_s = k_vol.shape[0]
        s_indices = np.linspace(n_s // 5, 4 * n_s // 5, slices_per_vol, dtype=int)

        for s_idx in s_indices:
            full_k = k_vol[int(s_idx)].astype(np.complex64)
            gt_rss = kspace_to_rss(full_k)
            has_lesion = int(s_idx) in lesion_slices
            lesion_labels = (
                sorted(df_f[df_f["slice"] == int(s_idx)]["label"].astype(str).unique().tolist()) if has_lesion else []
            )

            for a_idx, art in enumerate(ARTIFACTS):
                pe_axis = -1 if int(rng.integers(0, 2)) == 0 else -2
                k_deg, mask_2d, _, img_deg, s_val = synthesize_matched_ssim(
                    full_k, gt_rss, art, target_ssim=target_ssim, pe_axis=pe_axis, seed=v_idx * 1000 + int(s_idx) * 10 + a_idx
                )
                items.append(
                    {
                        "file": fid,
                        "slice": int(s_idx),
                        "artifact": art,
                        "pe_axis": pe_axis,
                        "ssim": float(s_val),
                        "image": to_pil_uint8(img_deg),
                        "phys_vec": extract_16d_kspace_physics(k_deg, mask_2d),
                        "mmrqa_text": extract_image_domain_mmrqa_text(img_deg),
                        "has_lesion": has_lesion,
                        "lesion_labels": lesion_labels,
                    }
                )
        print(f"[{split_name}] 已准备病例 {v_idx+1}/{len(vol_ids)}: 累计样本 {len(items)}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cache_path)
    return items


class PhysicsAdapter(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, num_tokens: int = NUM_PHYS_TOKENS):
        super().__init__()
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, num_tokens * hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(x.shape[0], self.num_tokens, self.hidden_size)


ARTIFACT_Q = """Identify the single dominant artifact present in this knee MRI image:
A. Equispaced Cartesian undersampling (periodic aliasing)
B. Random Cartesian undersampling (incoherent aliasing)
C. Rigid patient motion ghosting
D. Additive Gaussian thermal noise
E. High-frequency truncation blur / Gibbs ringing
Answer with ONLY the option letter (A, B, C, D, or E)."""

PE_Q = """Identify the phase-encoding (PE) direction along which the aliasing or motion spreads:
A. Horizontal (left-right)
B. Vertical (top-bottom)
Answer with ONLY A or B."""

LESION_Q = """Are there any visible knee joint pathologies (e.g., meniscus tear, cartilage defect, bone edema, effusion, or ligament sprain) in this slice?
Answer with ONLY 'Yes' or 'No'."""


def build_qa_samples(items: List[Dict], mode: str, seed: int = 42) -> List[Dict]:
    rng = np.random.default_rng(seed)
    prefix = "".join([PHYS_TOKEN] * NUM_PHYS_TOKENS) + "\n" if mode == "physics_lora" else ""
    qa_list = []

    for it in items:
        extra = (it["mmrqa_text"] + "\n") if mode == "mmrqa_text_lora" else ""
        # 1. 伪影分类 QA
        qa_list.append(
            {
                "image": it["image"],
                "phys_vec": it["phys_vec"],
                "prompt": prefix + extra + ARTIFACT_Q,
                "answer": ART_TO_LETTER[it["artifact"]],
                "task": "artifact",
                "meta": it,
            }
        )
        # 2. PE 方向 QA (针对具备方向性的 3 类)
        if it["artifact"] in ("equispaced", "random", "motion"):
            qa_list.append(
                {
                    "image": it["image"],
                    "phys_vec": it["phys_vec"],
                    "prompt": prefix + extra + PE_Q,
                    "answer": "A" if it["pe_axis"] == -1 else "B",
                    "task": "pe",
                    "meta": it,
                }
            )
        # 3. 30% 概率混入病灶存在性 QA（防止微调遗忘解剖/病灶认知）
        if rng.random() < 0.30:
            qa_list.append(
                {
                    "image": it["image"],
                    "phys_vec": it["phys_vec"],
                    "prompt": prefix + LESION_Q,
                    "answer": "Yes" if it["has_lesion"] else "No",
                    "task": "lesion",
                    "meta": it,
                }
            )
    return qa_list


def parse_choice(resp: str, valid: str) -> str:
    m = re.search(rf"\b([{valid}])\b", resp.upper())
    if m:
        return m.group(1)
    for ch in resp.upper():
        if ch in valid:
            return ch
    return "INVALID"


def evaluate_model(model, processor, test_items: List[Dict], mode: str, hook_state: Dict, phys_adapter, phys_mean, phys_std):
    model.eval()
    if phys_adapter is not None:
        phys_adapter.eval()

    art_records, pe_records, lesion_records = [], [], []
    prefix = "".join([PHYS_TOKEN] * NUM_PHYS_TOKENS) + "\n" if mode == "physics_lora" else ""

    def infer_one(pil_img: Image.Image, prompt: str, phys_vec: np.ndarray) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img_in, vid_in = process_vision_info(messages)
        inputs = processor(text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            if mode == "physics_lora":
                pv = torch.from_numpy((phys_vec - phys_mean) / (phys_std + 1e-6)).unsqueeze(0).to(
                    model.device, dtype=torch.bfloat16
                )
                hook_state["phys_embeds"] = phys_adapter(pv)
            else:
                hook_state["phys_embeds"] = None
            gen = model.generate(**inputs, max_new_tokens=10, do_sample=False)
            hook_state["phys_embeds"] = None
        out_ids = gen[0][len(inputs.input_ids[0]) :]
        return processor.decode(out_ids, skip_special_tokens=True).strip()

    for idx, it in enumerate(test_items):
        extra = (it["mmrqa_text"] + "\n") if mode == "mmrqa_text_lora" else ""
        # 1. 伪影
        raw_a = infer_one(it["image"], prefix + extra + ARTIFACT_Q, it["phys_vec"])
        pred_a = LETTER_TO_ART.get(parse_choice(raw_a, "ABCDE"), "invalid")
        art_records.append({"true": it["artifact"], "pred": pred_a, "correct": float(pred_a == it["artifact"]), "ssim": it["ssim"]})

        # 2. PE 方向
        if it["artifact"] in ("equispaced", "random", "motion"):
            raw_p = infer_one(it["image"], prefix + extra + PE_Q, it["phys_vec"])
            let_p = parse_choice(raw_p, "AB")
            true_p = "A" if it["pe_axis"] == -1 else "B"
            pe_records.append({"correct": float(let_p == true_p)})

        # 3. 病灶存在性保真 (每 5 张测 1 张加速评测)
        if idx % 5 == 0:
            raw_l = infer_one(it["image"], prefix + LESION_Q, it["phys_vec"])
            pred_yes = "yes" in raw_l.lower()
            lesion_records.append({"true": it["has_lesion"], "correct": float(pred_yes == bool(it["has_lesion"]))})

    df_a = pd.DataFrame(art_records)
    print(f"\n================ 评测结果 [{mode}] ================")
    print("等 SSIM 均值:\n", df_a.groupby("true")["ssim"].mean().round(4))
    print(f"\n伪影分类总体准确率 (5选1随机=0.20): {df_a['correct'].mean():.4f}")
    print("预测标签分布:\n", df_a["pred"].value_counts())
    print("\n混淆矩阵:\n", pd.crosstab(df_a["true"], df_a["pred"]))
    print(f"\nPE 方向准确率 (随机=0.50): {pd.DataFrame(pe_records)['correct'].mean():.4f}")
    print(f"病灶存在性识别准确率 (防遗忘保真检查): {pd.DataFrame(lesion_records)['correct'].mean():.4f}")
    return df_a


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["zeroshot", "image_lora", "mmrqa_text_lora", "physics_lora"])
    parser.add_argument("--splits", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--knee-csv", type=Path, default=Path("external/fastmri-plus/Annotations/knee.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/scratch1/zechuanl/vlm_align_cache"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--train-vols", type=int, default=35)
    parser.add_argument("--test-vols", type=int, default=15)
    parser.add_argument("--slices-per-vol", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum-steps", type=int, default=8)
    args = parser.parse_args()

    train_items = build_or_load_dataset(
        args.splits,
        args.knee_csv,
        args.cache_dir / f"train_v{args.train_vols}_s{args.slices_per_vol}.pt",
        "probe_train",
        args.train_vols,
        args.slices_per_vol,
        target_ssim=0.78,
        seed=42,
    )
    test_items = build_or_load_dataset(
        args.splits,
        args.knee_csv,
        args.cache_dir / f"test_v{args.test_vols}_s2.pt",
        "test",
        args.test_vols,
        2,
        target_ssim=0.78,
        seed=999,
    )

    phys_mat = np.stack([it["phys_vec"] for it in train_items], axis=0)
    phys_mean = phys_mat.mean(axis=0).astype(np.float32)
    phys_std = phys_mat.std(axis=0).astype(np.float32)

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )

    phys_token_id = None
    phys_adapter = None
    hook_state = {"phys_embeds": None}

    if args.mode == "physics_lora":
        processor.tokenizer.add_special_tokens({"additional_special_tokens": [PHYS_TOKEN]})
        phys_token_id = processor.tokenizer.convert_tokens_to_ids(PHYS_TOKEN)
        if len(processor.tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(processor.tokenizer))

        hidden_size = model.get_input_embeddings().weight.shape[1]
        phys_adapter = PhysicsAdapter(16, hidden_size, NUM_PHYS_TOKENS).to(model.device, dtype=torch.bfloat16)

        def embed_hook(module, hook_args, output):
            pe = hook_state["phys_embeds"]
            if pe is None:
                return output
            in_ids = hook_args[0]
            mask = in_ids == phys_token_id
            if not mask.any():
                return output
            assert int(mask.sum().item()) == pe.shape[0] * NUM_PHYS_TOKENS, "Physics token count mismatch!"
            out = output.clone()
            out[mask] = pe.reshape(-1, pe.shape[-1]).to(out.dtype)
            return out

        model.get_input_embeddings().register_forward_hook(embed_hook)

    if args.mode != "zeroshot":
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.enable_input_require_grads()

        train_qa = build_qa_samples(train_items, args.mode, seed=42)
        params = [p for p in model.parameters() if p.requires_grad]
        if phys_adapter is not None:
            params += list(phys_adapter.parameters())
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

        rng = np.random.default_rng(42)
        print(f"\n=== 开始训练 [{args.mode}] | QA总数={len(train_qa)} | epochs={args.epochs} ===")

        for ep in range(1, args.epochs + 1):
            model.train()
            if phys_adapter is not None:
                phys_adapter.train()
            order = rng.permutation(len(train_qa))
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0

            for step, q_idx in enumerate(order, start=1):
                qa = train_qa[int(q_idx)]
                msg_prompt = [{"role": "user", "content": [{"type": "image", "image": qa["image"]}, {"type": "text", "text": qa["prompt"]}]}]
                msg_full = msg_prompt + [{"role": "assistant", "content": [{"type": "text", "text": qa["answer"]}]}]

                txt_prompt = processor.apply_chat_template(msg_prompt, tokenize=False, add_generation_prompt=True)
                txt_full = processor.apply_chat_template(msg_full, tokenize=False, add_generation_prompt=False)
                img_in, vid_in = process_vision_info(msg_full)

                inputs_p = processor(text=[txt_prompt], images=img_in, videos=vid_in, padding=True, return_tensors="pt")
                inputs_f = processor(text=[txt_full], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to(
                    model.device
                )

                prompt_len = inputs_p["input_ids"].shape[1]
                labels = inputs_f["input_ids"].clone()
                labels[:, :prompt_len] = -100

                if args.mode == "physics_lora":
                    pv = torch.from_numpy((qa["phys_vec"] - phys_mean) / (phys_std + 1e-6)).unsqueeze(0).to(
                        model.device, dtype=torch.bfloat16
                    )
                    hook_state["phys_embeds"] = phys_adapter(pv)
                else:
                    hook_state["phys_embeds"] = None

                out = model(**inputs_f, labels=labels)
                hook_state["phys_embeds"] = None
                loss = out.loss / args.accum_steps
                loss.backward()
                total_loss += float(out.loss.item())

                if step % args.accum_steps == 0 or step == len(order):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 200 == 0 or step == len(order):
                    print(f"[{args.mode}] Ep {ep} step {step}/{len(order)} | avg_loss={total_loss/step:.4f}")

    df_out = evaluate_model(model, processor, test_items, args.mode, hook_state, phys_adapter, phys_mean, phys_std)
    out_path = Path(f"outputs/vlm_eval_{args.mode}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f"评测明细已保存: {out_path}")


if __name__ == "__main__":
    main()