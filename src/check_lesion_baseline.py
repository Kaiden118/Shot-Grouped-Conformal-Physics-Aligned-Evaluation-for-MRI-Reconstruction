import json
import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

def kspace_to_rss(k_mc):
    img_c = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k_mc, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )
    rss = np.sqrt(np.sum(np.abs(img_c) ** 2, axis=0))
    h, w = rss.shape
    h0, w0 = max(0, (h - 320) // 2), max(0, (w - 320) // 2)
    return rss[h0:h0+320, w0:w0+320]

def to_pil(img):
    lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
    norm = np.clip((img - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return Image.fromarray((norm * 255.0).astype(np.uint8)).convert("RGB")

splits = json.load(open("data/splits_mc.json"))
df = pd.read_csv("external/fastmri-plus/Annotations/knee.csv")
fcol = "file" if "file" in df.columns else df.columns[0]

pos_items, neg_items = [], []
for fid in splits["test"]:
    df_f = df[df[fcol].astype(str) == fid]
    les_slices = set(df_f["slice"].astype(int).tolist())
    with h5py.File(splits["id_to_path"][fid], "r") as hf:
        k_vol = hf["kspace"][:]
    n_s = k_vol.shape[0]
    mid = [s for s in range(n_s // 5, 4 * n_s // 5)]
    for s in mid:
        if s in les_slices and len(pos_items) < 30:
            pos_items.append((fid, s, kspace_to_rss(k_vol[s]), True))
            break
    for s in mid:
        if s not in les_slices and len(neg_items) < 30:
            neg_items.append((fid, s, kspace_to_rss(k_vol[s]), False))
            break
    if len(pos_items) >= 30 and len(neg_items) >= 30:
        break

items = pos_items + neg_items
print(f"已构建平衡原图测试集: 正例={len(pos_items)}, 负例={len(neg_items)}")

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

PROMPT = (
    "Look closely at this clean knee MRI slice. Is there any knee joint pathology "
    "(e.g., meniscus tear, cartilage loss, bone marrow edema, joint effusion, or ligament sprain)? "
    "Answer ONLY 'Yes' or 'No'."
)

tp = fp = tn = fn = 0
for _, _, img, y_true in items:
    msg = [{"role": "user", "content": [{"type": "image", "image": to_pil(img)}, {"type": "text", "text": PROMPT}]}]
    txt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    img_in, vid_in = process_vision_info(msg)
    inp = processor(text=[txt], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=6, do_sample=False)
    ans = processor.decode(gen[0][len(inp.input_ids[0]):], skip_special_tokens=True).strip().lower()
    y_pred = "yes" in ans
    if y_true and y_pred: tp += 1
    elif y_true and not y_pred: fn += 1
    elif not y_true and y_pred: fp += 1
    else: tn += 1

tpr = tp / max(1, tp + fn)
tnr = tn / max(1, tn + fp)
bacc = 0.5 * (tpr + tnr)
print(f"TP={tp}, FN={fn}, FP={fp}, TN={tn}")
print(f"正例召回(TPR)={tpr:.4f}, 负例特异度(TNR)={tnr:.4f}, 平衡准确率(Balanced Acc)={bacc:.4f}")
