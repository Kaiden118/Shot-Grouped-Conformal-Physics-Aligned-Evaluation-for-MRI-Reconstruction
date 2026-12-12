import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


def find_knee_csv(external_dir: Path) -> Path:
    candidates = list(external_dir.rglob("knee.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"未在 {external_dir} 下找到 knee.csv，请确认已 clone microsoft/fastmri-plus。"
        )
    return candidates[0]


def inspect_h5_sample(h5_path: Path) -> Dict[str, str]:
    info = {}
    with h5py.File(h5_path, "r") as hf:
        for k in hf.keys():
            info[k] = f"shape={hf[k].shape}, dtype={hf[k].dtype}"
    return info


def plot_sanity_check(h5_path: Path, df_file: pd.DataFrame, out_dir: Path, flip_ud: bool = True) -> None:
    if df_file.empty:
        return
    # 取第一个带标注的切片
    first_slice = int(df_file.iloc[0]["slice"])
    slice_rows = df_file[df_file["slice"] == first_slice]

    with h5py.File(h5_path, "r") as hf:
        key = "reconstruction_esc" if "reconstruction_esc" in hf else "reconstruction_rss"
        img = hf[key][first_slice].astype(np.float32)

    if flip_ud:
        img = img[::-1, :]

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(img, cmap="gray")
    for _, row in slice_rows.iterrows():
        # fastmri-plus 常见列: file, slice, study_level(或空), x, y, width, height, label
        x = float(row["x"])
        y = float(row["y"])
        w = float(row["width"]) if "width" in row else float(row["w"])
        h = float(row["height"]) if "height" in row else float(row["h"])
        label = str(row["label"])
        rect = patches.Rectangle((x, y), w, h, linewidth=1.8, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.text(x, max(0, y - 5), label, color="lime", fontsize=8, backgroundcolor="black")

    ax.set_title(f"{h5_path.stem} | slice={first_slice} | flip_ud={flip_ud}")
    ax.axis("off")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sanity_{h5_path.stem}_s{first_slice}.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[Sanity Check] 已保存带框检查图: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/singlecoil_val"))
    parser.add_argument("--external-dir", type=Path, default=Path("external"))
    parser.add_argument("--out-splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--out-vis", type=Path, default=Path("outputs/sanity_checks"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    h5_files = sorted(args.data_dir.glob("*.h5"))
    if not h5_files:
        h5_files = sorted(args.data_dir.rglob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"未在 {args.data_dir} 下找到任何 .h5 文件。")

    print(f"找到 .h5 病例文件数: {len(h5_files)}")
    print(f"示例文件 {h5_files[0].name} 字段结构:", inspect_h5_sample(h5_files[0]))

    knee_csv = find_knee_csv(args.external_dir)
    df = pd.read_csv(knee_csv)
    print(f"读取标注文件: {knee_csv} | 列名: {df.columns.tolist()}")

    file_col = "file" if "file" in df.columns else df.columns[0]
    local_ids = {p.stem: str(p) for p in h5_files}
    df_local = df[df[file_col].astype(str).isin(local_ids.keys())].copy()

    pos_ids = sorted(df_local[file_col].astype(str).unique().tolist())
    neg_ids = sorted([fid for fid in local_ids.keys() if fid not in set(pos_ids)])
    print(f"本地病例匹配统计 -> 含病灶框病例: {len(pos_ids)}, 无病灶框病例: {len(neg_ids)}")
    print(f"本地含病灶标注总框数: {len(df_local)}, 病灶类别数: {df_local['label'].nunique()}")
    print("Top-10 病灶类别:\n", df_local["label"].value_counts().head(10))

    # 分层按病例切分 (约 50% probe_train / 15% probe_val / 35% test)
    rng = np.random.default_rng(args.seed)
    pos_shuffled = list(rng.permutation(pos_ids))
    neg_shuffled = list(rng.permutation(neg_ids))

    def split_list(items: List[str]):
        n = len(items)
        n_train = int(round(n * 0.50))
        n_val = int(round(n * 0.15))
        return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]

    p_tr, p_va, p_te = split_list(pos_shuffled)
    n_tr, n_va, n_te = split_list(neg_shuffled)

    splits = {
        "probe_train": sorted(p_tr + n_tr),
        "probe_val": sorted(p_va + n_va),
        "test": sorted(p_te + n_te),
        "meta": {
            "total_volumes": len(local_ids),
            "positive_volumes": len(pos_ids),
            "negative_volumes": len(neg_ids),
            "seed": args.seed,
            "data_dir": str(args.data_dir),
            "knee_csv": str(knee_csv),
        },
        "id_to_path": local_ids,
    }

    args.out_splits.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_splits, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)
    print(
        f"已生成防泄露划分 {args.out_splits}: "
        f"probe_train={len(splits['probe_train'])}, "
        f"probe_val={len(splits['probe_val'])}, "
        f"test={len(splits['test'])}"
    )

    # 输出前 3 个带病灶病例的可视化确认框位置
    for fid in pos_ids[:3]:
        plot_sanity_check(Path(local_ids[fid]), df_local[df_local[file_col] == fid], args.out_vis, flip_ud=True)


if __name__ == "__main__":
    main()