#!/usr/bin/env python3
"""
Discover unused .h5 volumes in data_dir (and optional extra_dir) not present in data/splits_mc.json,
and create disjoint `calib_only` and `test_unseen` splits to satisfy C001 (independent calibration) and C007.
"""

import argparse
import json
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-in", type=Path, default=Path("data/splits_mc.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/multicoil_val"))
    parser.add_argument("--extra-dir", type=Path, default=None, help="Optional extra directory (e.g. data/multicoil_train)")
    parser.add_argument("--out", type=Path, default=Path("data/splits_r1_clean.json"))
    parser.add_argument("--calib-frac", type=float, default=0.5)
    parser.add_argument("--max-unused", type=int, default=100)
    parser.add_argument("--blind-only", action="store_true", help="Create a single untouched `blind_confirm` split instead of calib_only/test_unseen.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    sp = json.loads(args.splits_in.read_text(encoding="utf-8"))
    used = (
        set(sp.get("probe_train", []))
        | set(sp.get("probe_val", []))
        | set(sp.get("test", []))
        | set(sp.get("calib_only", []))
        | set(sp.get("test_unseen", []))
        | set(sp.get("blind_confirm", []))
    )
    id_to_path = dict(sp.get("id_to_path", {}))

    candidates = {}
    for d in [args.data_dir] + ([args.extra_dir] if args.extra_dir else []):
        if d and d.exists():
            for p in sorted(d.rglob("*.h5")):
                if p.stem not in used and p.stem not in candidates:
                    candidates[p.stem] = str(p)

    unused_ids = sorted(candidates.keys())
    print(f"Existing splits volumes: {len(used)} | Newly discovered unused .h5 volumes: {len(unused_ids)}")
    if not unused_ids:
        print("No unused .h5 volumes found. Check --extra-dir if additional fastMRI volumes exist on CARC.")
        return

    rng = np.random.default_rng(args.seed)
    perm = list(rng.permutation(unused_ids))[: args.max_unused]
    out_sp = dict(sp)
    if args.blind_only:
        blind_confirm = sorted(perm)
        for fid in blind_confirm:
            id_to_path[fid] = candidates[fid]
        out_sp["blind_confirm"] = blind_confirm
        out_sp["id_to_path"] = id_to_path
        out_sp["meta_p2_blind"] = {
            "source_splits": str(args.splits_in),
            "blind_confirm_count": len(blind_confirm),
            "seed": args.seed,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_sp, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {args.out}: blind_confirm={len(blind_confirm)}")
        return

    n_cal = int(round(len(perm) * args.calib_frac))
    calib_only = sorted(perm[:n_cal])
    test_unseen = sorted(perm[n_cal:])

    for fid in calib_only + test_unseen:
        id_to_path[fid] = candidates[fid]

    out_sp["calib_only"] = calib_only
    out_sp["test_unseen"] = test_unseen
    out_sp["id_to_path"] = id_to_path
    out_sp["meta_r1"] = {
        "source_splits": str(args.splits_in),
        "calib_only_count": len(calib_only),
        "test_unseen_count": len(test_unseen),
        "seed": args.seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_sp, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {args.out}: calib_only={len(calib_only)}, test_unseen={len(test_unseen)}")


if __name__ == "__main__":
    main()
