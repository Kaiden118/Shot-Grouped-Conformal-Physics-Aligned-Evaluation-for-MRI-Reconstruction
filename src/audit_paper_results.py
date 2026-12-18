#!/usr/bin/env python3
"""
Frozen MICCAI Paper Audit & Case-Study Selector (Zero-GPU, Pure Python 3 Stdlib).

Implements the finalized frozen protocol:
  - Compares zero-holdout baseline GD = 0.5*(z_grad + z_fdc) against
    Dual = 0.5*(z_shot + z_grad), Tri = (z_shot + z_grad + z_fdc)/3,
    TriRand = (z_rand_aligned + z_grad + z_fdc)/3, and individual signals.
    (Legacy MidBand `_ours` is the sole shot-holdout signal; Adaptive Wiener and
     Fast Pose-Reuse are excluded from primary evaluation.)
  - Computes 10,000-rep volume-clustered Bootstrap 95% CIs including the paired
    regime-interaction effect: Delta = (Tri - GD)_{MISMATCH-2} - (Tri - GD)_{ORIGINAL-6}.
  - Audits confounding & robustness: static-fail 8 CORPDFS volume exclusion (PASS46),
    per-sequence stratification (CORPD_FBK vs CORPDFS_FBK), threshold sensitivity
    (0.72, 0.75, 0.78), SENSE vs official RSS LossAURC.
  - Runs 500-split Disjoint CRC (15-vol standardization + 30-vol CRC calibration ->
    54-vol matched 8-regime evaluation) reporting Coverage, Joint-Fail, Conditional-Fail.
  - Evaluates M4Raw 0.3T cross-domain & real intra-scan motion (plus shift=0 audit).
  - Exports top paired illustrative case candidates for figure rendering.
  - Optionally evaluates an untouched P2 `--blind-csv` with frozen parameters.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ORIG_REGIMES = {
    "static_clean",
    "sparse_motion",
    "segmented_motion",
    "jitter_motion",
    "severe_compound",
    "block_seg_motion",
}


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def get_floats(rows: Sequence[Dict[str, str]], col: str) -> List[float]:
    return [float(r[col]) if r.get(col, "") not in ("", "nan", "NaN") else float("nan") for r in rows]


def average_ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    idx_sorted = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = vals[idx_sorted[i]]
        while j < n and vals[idx_sorted[j]] == vi:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[idx_sorted[k]] = avg_r
        i = j
    return ranks


def spearman_fail(scores: Sequence[float], ssim: Sequence[float]) -> float:
    n = len(scores)
    if n < 3:
        return float("nan")
    ms, mt = sum(scores) / n, sum(ssim) / n
    if sum((x - ms) ** 2 for x in scores) < 1e-30 or sum((y - mt) ** 2 for y in ssim) < 1e-30:
        return float("nan")
    rx = average_ranks(scores)
    ry = average_ranks([-y for y in ssim])
    mrx, mry = sum(rx) / n, sum(ry) / n
    num = sum((a - mrx) * (b - mry) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mrx) ** 2 for a in rx) * sum((b - mry) ** 2 for b in ry))
    return num / den if den > 1e-15 else float("nan")


def fast_aurc(scores: Sequence[float], fails: Sequence[float]) -> float:
    """Fast Fail-AURC over uniform coverage grid (identical to rc_metrics['aurc'])."""
    n = len(scores)
    if n == 0:
        return float("nan")
    if n == 1:
        return fails[0]
    order = sorted(range(n), key=scores.__getitem__)
    sf = 0.0
    total = 0.0
    for rank_i in range(n):
        sf += fails[order[rank_i]]
        cf = sf / (rank_i + 1)
        w = 0.5 if (rank_i == 0 or rank_i == n - 1) else 1.0
        total += w * cf
    return total / n


def rc_metrics(scores: Sequence[float], ssim: Sequence[float], fail_thr: float = 0.75) -> Dict[str, float]:
    n = len(scores)
    order = sorted(range(n), key=scores.__getitem__)
    cum_fail = [0.0] * n
    cum_loss = [0.0] * n
    sf = 0.0
    sl = 0.0
    sum_s_k70 = 0.0
    k70 = max(1, min(n, int(round(0.70 * n))))
    for k, idx in enumerate(order):
        s = ssim[idx]
        if s < fail_thr:
            sf += 1.0
        sl += 1.0 - s
        inv = 1.0 / (k + 1)
        cum_fail[k] = sf * inv
        cum_loss[k] = sl * inv
        if k < k70:
            sum_s_k70 += s
    dx = 1.0 / n
    aurc = dx * (0.5 * cum_fail[0] + sum(cum_fail[1:-1]) + 0.5 * cum_fail[-1]) if n >= 2 else cum_fail[0]
    aurc_loss = dx * (0.5 * cum_loss[0] + sum(cum_loss[1:-1]) + 0.5 * cum_loss[-1]) if n >= 2 else cum_loss[0]
    return {
        "aurc": aurc,
        "aurc_loss": aurc_loss,
        "fail_70": cum_fail[k70 - 1] * 100.0,
        "ssim_70": sum_s_k70 / k70,
    }


def _quantile(sorted_vals: Sequence[float], p: float) -> float:
    n = len(sorted_vals)
    pos = p * (n - 1)
    i0 = int(math.floor(pos))
    i1 = min(n - 1, i0 + 1)
    frac = pos - i0
    return sorted_vals[i0] * (1.0 - frac) + sorted_vals[i1] * frac


def clustered_aurc_ci(
    files: Sequence[str],
    sa: Sequence[float],
    sb: Sequence[float],
    ssim: Sequence[float],
    fail_thr: float = 0.75,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    fails = [1.0 if s < fail_thr else 0.0 for s in ssim]
    by_file = defaultdict(list)
    for i, f in enumerate(files):
        by_file[f].append(i)
    clusters = list(by_file.values())
    n_c = len(clusters)
    pt = fast_aurc(sa, fails) - fast_aurc(sb, fails)
    rng = random.Random(seed)
    boots = [0.0] * n_boot
    for b in range(n_boot):
        idx = []
        for _ in range(n_c):
            idx.extend(clusters[rng.randrange(n_c)])
        sa_b = [sa[i] for i in idx]
        sb_b = [sb[i] for i in idx]
        fl_b = [fails[i] for i in idx]
        boots[b] = fast_aurc(sa_b, fl_b) - fast_aurc(sb_b, fl_b)
    boots.sort()
    return pt, _quantile(boots, 0.025), _quantile(boots, 0.975)


def clustered_interaction_ci(
    files: Sequence[str],
    is_mis: Sequence[bool],
    sa: Sequence[float],
    sb: Sequence[float],
    ssim: Sequence[float],
    fail_thr: float = 0.75,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap CI for Delta = (AURC(sa)-AURC(sb))_{MISMATCH-2} - (AURC(sa)-AURC(sb))_{ORIG-6}."""
    fails = [1.0 if s < fail_thr else 0.0 for s in ssim]
    orig_by_f = defaultdict(list)
    mis_by_f = defaultdict(list)
    for i, (f, m) in enumerate(zip(files, is_mis)):
        (mis_by_f if m else orig_by_f)[f].append(i)
    vol_list = sorted(set(files))
    clusters = [(orig_by_f[v], mis_by_f[v]) for v in vol_list]
    n_c = len(clusters)

    idx_o_all = [i for i, m in enumerate(is_mis) if not m]
    idx_m_all = [i for i, m in enumerate(is_mis) if m]
    d_orig = fast_aurc([sa[i] for i in idx_o_all], [fails[i] for i in idx_o_all]) - fast_aurc([sb[i] for i in idx_o_all], [fails[i] for i in idx_o_all])
    d_mis = fast_aurc([sa[i] for i in idx_m_all], [fails[i] for i in idx_m_all]) - fast_aurc([sb[i] for i in idx_m_all], [fails[i] for i in idx_m_all])
    pt = d_mis - d_orig

    rng = random.Random(seed)
    boots = [0.0] * n_boot
    for b in range(n_boot):
        io, im = [], []
        for _ in range(n_c):
            co, cm = clusters[rng.randrange(n_c)]
            io.extend(co)
            im.extend(cm)
        do = fast_aurc([sa[i] for i in io], [fails[i] for i in io]) - fast_aurc([sb[i] for i in io], [fails[i] for i in io])
        dm = fast_aurc([sa[i] for i in im], [fails[i] for i in im]) - fast_aurc([sb[i] for i in im], [fails[i] for i in im])
        boots[b] = dm - do
    boots.sort()
    return pt, _quantile(boots, 0.025), _quantile(boots, 0.975)


def fit_z(vals: Sequence[float]) -> Tuple[float, float]:
    clean = [v for v in vals if not math.isnan(v)]
    mu = sum(clean) / len(clean)
    var = sum((v - mu) ** 2 for v in clean) / len(clean)
    return mu, max(math.sqrt(var), 1e-12)


def apply_z(vals: Sequence[float], p: Tuple[float, float]) -> List[float]:
    return [(v - p[0]) / p[1] for v in vals]


def loo_z(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    out = [0.0] * n
    for i in range(n):
        rest = [vals[j] for j in range(n) if j != i]
        mu = sum(rest) / len(rest)
        sd = max(math.sqrt(sum((v - mu) ** 2 for v in rest) / len(rest)), 1e-12)
        out[i] = (vals[i] - mu) / sd
    return out


def build_scores(rows: Sequence[Dict[str, str]], m: str, fp: Dict[str, Tuple[float, float]]) -> Dict[str, List[float]]:
    s_o = get_floats(rows, f"{m}_ours")
    s_ra = get_floats(rows, f"{m}_random_aligned_mid")
    s_g = get_floats(rows, f"{m}_img_grad_entropy")
    s_f = get_floats(rows, f"{m}_fulldc")
    zo = apply_z(s_o, fp["o"])
    zra = apply_z(s_ra, fp["ra"])
    zg = apply_z(s_g, fp["g"])
    zf = apply_z(s_f, fp["f"])
    return {
        "Grad Entropy": s_g,
        "Full-DC": s_f,
        "Shot-Holdout": s_o,
        "Random-Aligned": s_ra,
        "GD (Grad+FullDC)": [0.5 * b + 0.5 * c for b, c in zip(zg, zf)],
        "Dual (Shot+Grad)": [0.5 * a + 0.5 * b for a, b in zip(zo, zg)],
        "Tri (Shot+Grad+FDC)": [(a + b + c) / 3.0 for a, b, c in zip(zo, zg, zf)],
        "TriRand (Rand+Grad+FDC)": [(a + b + c) / 3.0 for a, b, c in zip(zra, zg, zf)],
    }


def eval_disjoint_crc(
    cal_files: Sequence[str],
    cal_scores: Sequence[float],
    cal_ssim: Sequence[float],
    te_files: Sequence[str],
    te_scores: Sequence[float],
    te_ssim: Sequence[float],
    alpha: float,
) -> Tuple[float, float, float, float]:
    cal_by_v = defaultdict(list)
    for f, sc, ss in zip(cal_files, cal_scores, cal_ssim):
        cal_by_v[f].append((sc, ss))
    n_cal = len(cal_by_v)
    cand_taus = sorted(set(cal_scores))
    chosen_tau = float("-inf")
    for tau in cand_taus:
        v_losses = [sum(1.0 for sc, ss in items if ss < 0.75 and sc <= tau) / len(items) for items in cal_by_v.values()]
        crc_ub = (n_cal * (sum(v_losses) / n_cal) + 1.0) / (n_cal + 1.0)
        if crc_ub <= alpha:
            chosen_tau = tau
        else:
            break
    acc = [i for i, sc in enumerate(te_scores) if sc <= chosen_tau]
    cov = len(acc) / len(te_scores) * 100.0
    jf = sum(1.0 for i in acc if te_ssim[i] < 0.75) / len(te_scores) * 100.0
    cf = (sum(1.0 for i in acc if te_ssim[i] < 0.75) / len(acc) * 100.0) if acc else float("nan")
    return chosen_tau, cov, jf, cf


def print_table_block(label: str, rows: Sequence[Dict[str, str]], models: Sequence[str], fp_map: Dict[str, Dict], n_boot: int) -> None:
    files = [r["file"] for r in rows]
    regimes = [r["regime"] for r in rows]
    uniq_r = sorted(set(regimes))
    print(f"\n--- [{label}] (n={len(rows)}, vols={len(set(files))}) ---")
    for m in models:
        target = get_floats(rows, f"{m}_ssim")
        sc_map = build_scores(rows, m, fp_map[m])
        bf = sum(1 for x in target if x < 0.75) / len(target) * 100.0
        print(f"\n  Model: {m} | SSIM={sum(target)/len(target):.4f} | BaseFail(<0.75)={bf:.1f}%")
        print(f"  {'Scorer':26s} | {'FailAURC':8s} | {'LossAURC':8s} | {'Fail@70':7s} | {'SSIM@70':7s} | {'PoolRho':7s} | {'RegRho':7s}")
        for name, sc in sc_map.items():
            rc = rc_metrics(sc, target)
            pr = spearman_fail(sc, target)
            rrs = [spearman_fail([sc[i] for i, rg in enumerate(regimes) if rg == r], [target[i] for i, rg in enumerate(regimes) if rg == r]) for r in uniq_r]
            rrs = [x for x in rrs if not math.isnan(x)]
            mr = sum(rrs) / len(rrs) if rrs else float("nan")
            print(f"  {name:26s} | {rc['aurc']:8.4f} | {rc['aurc_loss']:8.4f} | {rc['fail_70']:6.1f}% | {rc['ssim_70']:7.4f} | {pr:+7.3f} | {mr:+7.3f}")
        for a, b in [
            ("Tri (Shot+Grad+FDC)", "GD (Grad+FullDC)"),
            ("Dual (Shot+Grad)", "GD (Grad+FullDC)"),
            ("Tri (Shot+Grad+FDC)", "TriRand (Rand+Grad+FDC)"),
        ]:
            pt, lo, hi = clustered_aurc_ci(files, sc_map[a], sc_map[b], target, n_boot=n_boot)
            sig = " [SIG BETTER]" if hi < 0 else (" [SIG WORSE]" if lo > 0 else "")
            print(f"    CI [{a} - {b}]: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")


def export_cases(te_all: Sequence[Dict[str, str]], m4_rows: Sequence[Dict[str, str]], fp_map: Dict[str, Dict], out_path: Path) -> None:
    """Export paired illustrative cases for figure rendering."""
    static_fail = {r["file"] for r in te_all if r["regime"] == "static_clean" and float(r["motion_varnet_ssim"]) < 0.75}
    pass_rows = [r for r in te_all if r["file"] not in static_fail]
    m = "motion_varnet"
    sc = build_scores(pass_rows, m, fp_map[m])
    n = len(pass_rows)
    r_gd = [r / n for r in average_ranks(sc["GD (Grad+FullDC)"])]
    r_tri = [r / n for r in average_ranks(sc["Tri (Shot+Grad+FDC)"])]
    r_shot = [r / n for r in average_ranks(sc["Shot-Holdout"])]
    target = get_floats(pass_rows, f"{m}_ssim")

    cand_rows = []
    # Type A: Shot/Tri catches failure on ORIG-6 missed by GD
    orig_fail_idx = [i for i, r in enumerate(pass_rows) if r["regime"] in ORIG_REGIMES and target[i] < 0.72]
    orig_fail_idx.sort(key=lambda i: (r_tri[i] - r_gd[i]), reverse=True)
    for i in orig_fail_idx[:10]:
        r = pass_rows[i]
        cand_rows.append({"dataset": "fastmri_knee", "case_type": "A_orig_fail_tri_catches_gd_misses", "file": r["file"], "seq": r["seq"], "slice": r["slice"], "regime": r["regime"], "ssim": f"{target[i]:.4f}", "gd_pct": f"{r_gd[i]:.3f}", "tri_pct": f"{r_tri[i]:.3f}", "shot_pct": f"{r_shot[i]:.3f}"})

    # Type B: MISMATCH-2 failure caught by GD, missed by Shot/Tri
    mis_fail_idx = [i for i, r in enumerate(pass_rows) if r["regime"] not in ORIG_REGIMES and target[i] < 0.74]
    mis_fail_idx.sort(key=lambda i: (r_gd[i] - r_shot[i]), reverse=True)
    for i in mis_fail_idx[:10]:
        r = pass_rows[i]
        cand_rows.append({"dataset": "fastmri_knee", "case_type": "B_mismatch_fail_gd_catches_shot_misses", "file": r["file"], "seq": r["seq"], "slice": r["slice"], "regime": r["regime"], "ssim": f"{target[i]:.4f}", "gd_pct": f"{r_gd[i]:.3f}", "tri_pct": f"{r_tri[i]:.3f}", "shot_pct": f"{r_shot[i]:.3f}"})

    # Type C: MISMATCH-2 good reconstruction falsely flagged by 1D Shot
    mis_ok_idx = [i for i, r in enumerate(pass_rows) if r["regime"] not in ORIG_REGIMES and target[i] >= 0.80]
    mis_ok_idx.sort(key=lambda i: (r_shot[i] - r_gd[i]), reverse=True)
    for i in mis_ok_idx[:10]:
        r = pass_rows[i]
        cand_rows.append({"dataset": "fastmri_knee", "case_type": "C_mismatch_good_shot_false_alarm", "file": r["file"], "seq": r["seq"], "slice": r["slice"], "regime": r["regime"], "ssim": f"{target[i]:.4f}", "gd_pct": f"{r_gd[i]:.3f}", "tri_pct": f"{r_tri[i]:.3f}", "shot_pct": f"{r_shot[i]:.3f}"})

    # M4Raw real intra-scan motion cases where Shot catches low inter_rep_ssim while GD misses
    m4_real = [r for r in m4_rows if r["subset"] == "real_intra_scan_motion"]
    if m4_real:
        nm = len(m4_real)
        t_rep = get_floats(m4_real, "inter_rep_ssim")
        sn = get_floats(m4_real, f"{m}_shot_aligned_now")
        zg = loo_z(get_floats(m4_real, f"{m}_img_grad_entropy"))
        zf = loo_z(get_floats(m4_real, f"{m}_fulldc"))
        gd_m4 = [0.5 * a + 0.5 * b for a, b in zip(zg, zf)]
        rgd_m4 = [r / nm for r in average_ranks(gd_m4)]
        rsh_m4 = [r / nm for r in average_ranks(sn)]
        idx_m4 = sorted(range(nm), key=lambda i: (rsh_m4[i] - rgd_m4[i]) - 2.0 * (t_rep[i] - 0.56), reverse=True)
        for i in idx_m4[:8]:
            r = m4_real[i]
            cand_rows.append({"dataset": "m4raw_real", "case_type": "D_m4raw_real_motion_shot_catches_gd_misses", "file": r["scan_id"], "seq": r["seq"], "slice": "mid", "regime": r["subset"], "ssim": f"{t_rep[i]:.4f}", "gd_pct": f"{rgd_m4[i]:.3f}", "tri_pct": "nan", "shot_pct": f"{rsh_m4[i]:.3f}"})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "case_type", "file", "seq", "slice", "regime", "ssim", "gd_pct", "tri_pct", "shot_pct"])
        w.writeheader()
        w.writerows(cand_rows)
    print(f"\nExported {len(cand_rows)} illustrative case candidates -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen MICCAI Paper Audit (15/30/54 split, 10k boot, 500 CRC).")
    parser.add_argument("--knee-csv", type=Path, default=Path("outputs/r1_knee_clean_99.csv"))
    parser.add_argument("--m4raw-csv", type=Path, default=Path("outputs/r1_m4raw_clean.csv"))
    parser.add_argument("--blind-csv", type=Path, default=None, help="Optional untouched P2 blind_confirm CSV.")
    parser.add_argument("--export-cases-csv", type=Path, default=Path("outputs/paper_case_candidates.csv"))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-crc-splits", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    knee = load_csv(args.knee_csv)
    m4 = load_csv(args.m4raw_csv) if args.m4raw_csv.exists() else []
    models = ["motion_varnet", "moco_varnet", "official_varnet", "moco_modl"]

    cal_all = [r for r in knee if r["split"] == "calib_only"]
    te_all = [r for r in knee if r["split"] == "test_unseen"]
    te_orig = [r for r in te_all if r["regime"] in ORIG_REGIMES]
    te_mis = [r for r in te_all if r["regime"] not in ORIG_REGIMES]

    # Fixed 15-vol standardization / 30-vol CRC split (8-regime matched) so zero norm-CRC reuse
    cal_vols = sorted(set(r["file"] for r in cal_all))
    rng = random.Random(args.seed)
    perm = cal_vols[:]
    rng.shuffle(perm)
    norm_vols = set(perm[:15])
    crc_vols = set(perm[15:])
    cal_norm = [r for r in cal_all if r["file"] in norm_vols]
    cal_crc = [r for r in cal_all if r["file"] in crc_vols]

    fp_norm15 = {}
    for m in models:
        fp_norm15[m] = {
            "o": fit_z(get_floats(cal_norm, f"{m}_ours")),
            "ra": fit_z(get_floats(cal_norm, f"{m}_random_aligned_mid")),
            "g": fit_z(get_floats(cal_norm, f"{m}_img_grad_entropy")),
            "f": fit_z(get_floats(cal_norm, f"{m}_fulldc")),
        }

    print(f"=== [1] Main Frozen Evaluation (z-norm on 15 calib_norm vols -> 54 test_unseen vols, n_boot={args.n_boot}) ===")
    for lbl, sub in [("ORIGINAL-6", te_orig), ("MISMATCH-2", te_mis), ("ALL-REGIMES", te_all)]:
        print_table_block(lbl, sub, models, fp_norm15, args.n_boot)

    print(f"\n=== [2] Paired Regime Interaction: Delta = (Tri - GD)_MISMATCH2 - (Tri - GD)_ORIG6 (n_boot={args.n_boot}) ===")
    files_all = [r["file"] for r in te_all]
    is_mis_all = [r["regime"] not in ORIG_REGIMES for r in te_all]
    for m in models:
        target = get_floats(te_all, f"{m}_ssim")
        sc_map = build_scores(te_all, m, fp_norm15[m])
        pt, lo, hi = clustered_interaction_ci(files_all, is_mis_all, sc_map["Tri (Shot+Grad+FDC)"], sc_map["GD (Grad+FullDC)"], target, n_boot=args.n_boot)
        print(f"  {m:15s} | Interaction Delta = {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    print(f"\n=== [3] Static-Fail Exclusion (PASS46) & Threshold Sensitivity (0.72/0.75/0.78) + RSS ===")
    static_fail = {r["file"] for r in te_all if r["regime"] == "static_clean" and float(r["motion_varnet_ssim"]) < 0.75}
    pass46 = [r for r in te_all if r["file"] not in static_fail]
    print(f"  Excluded static-fail CORPDFS vols (n={len(static_fail)}): {sorted(static_fail)}")
    for m in ["motion_varnet", "moco_varnet"]:
        sc_p46 = build_scores(pass46, m, fp_norm15[m])
        t_p46 = get_floats(pass46, f"{m}_ssim")
        f_p46 = [r["file"] for r in pass46]
        m_p46 = [r["regime"] not in ORIG_REGIMES for r in pass46]
        pt, lo, hi = clustered_interaction_ci(f_p46, m_p46, sc_p46["Tri (Shot+Grad+FDC)"], sc_p46["GD (Grad+FullDC)"], t_p46, n_boot=args.n_boot)
        print(f"  PASS46 {m:15s} | Interaction Delta = {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        sc_all = build_scores(te_all, m, fp_norm15[m])
        rss_all = get_floats(te_all, f"{m}_ssim_rss")
        print(f"  {m:15s} RSS LossAURC | GD={rc_metrics(sc_all['GD (Grad+FullDC)'], rss_all)['aurc_loss']:.4f} vs Tri={rc_metrics(sc_all['Tri (Shot+Grad+FDC)'], rss_all)['aurc_loss']:.4f}")
        for thr in (0.72, 0.75, 0.78):
            t_all = get_floats(te_all, f"{m}_ssim")
            print(
                f"    thr={thr:.2f} | ALL-REGIMES GD={rc_metrics(sc_all['GD (Grad+FullDC)'], t_all, thr)['aurc']:.4f} "
                f"vs Tri={rc_metrics(sc_all['Tri (Shot+Grad+FDC)'], t_all, thr)['aurc']:.4f}"
            )

    print(f"\n=== [4] Clean 500-Split Disjoint CRC (15 norm + 30 risk-calib -> 54 test, 8-regime matched) ===")
    crc_rng = random.Random(args.seed)
    te_files = [r["file"] for r in te_all]
    for m in ["motion_varnet", "moco_varnet"]:
        te_t = get_floats(te_all, f"{m}_ssim")
        stats = defaultdict(lambda: {"cov": [], "jf": [], "cf": []})
        for _ in range(args.n_crc_splits):
            p = cal_vols[:]
            crc_rng.shuffle(p)
            nset, cset = set(p[:15]), set(p[15:])
            cn = [r for r in cal_all if r["file"] in nset]
            cc = [r for r in cal_all if r["file"] in cset]
            fp_tmp = {
                "o": fit_z(get_floats(cn, f"{m}_ours")),
                "ra": fit_z(get_floats(cn, f"{m}_random_aligned_mid")),
                "g": fit_z(get_floats(cn, f"{m}_img_grad_entropy")),
                "f": fit_z(get_floats(cn, f"{m}_fulldc")),
            }
            sc_c = build_scores(cc, m, fp_tmp)
            sc_t = build_scores(te_all, m, fp_tmp)
            c_files = [r["file"] for r in cc]
            c_t = get_floats(cc, f"{m}_ssim")
            for kname in ["GD (Grad+FullDC)", "Dual (Shot+Grad)", "Tri (Shot+Grad+FDC)"]:
                for alpha in (0.15, 0.12):
                    _, cov, jf, cf = eval_disjoint_crc(c_files, sc_c[kname], c_t, te_files, sc_t[kname], te_t, alpha)
                    stats[(kname, alpha)]["cov"].append(cov)
                    stats[(kname, alpha)]["jf"].append(jf)
                    if not math.isnan(cf):
                        stats[(kname, alpha)]["cf"].append(cf)
        print(f"  Model: {m}")
        for (kname, alpha), d in stats.items():
            mc = sum(d["cov"]) / len(d["cov"])
            mjf = sum(d["jf"]) / len(d["jf"])
            mcf = sum(d["cf"]) / len(d["cf"]) if d["cf"] else float("nan")
            sj = sorted(d["jf"])
            print(f"    {kname:22s} | a<={alpha:.2f} | Cov={mc:5.1f}% | JointFail={mjf:5.1f}% (p95={_quantile(sj,0.95):4.1f}%) | CondFail={mcf:5.1f}%")

    if m4:
        print("\n=== [5] M4Raw 0.3T Audit (incl. nonzero_est_shifts check) ===")
        for sub_name in ["val_static_real_0.3T", "val_brain_seg_motion", "real_intra_scan_motion"]:
            sub = [r for r in m4 if r["subset"] == sub_name]
            nz = sum(1 for r in sub if float(r["max_est_shift"]) > 0)
            print(f"  Subset: {sub_name} (n={len(sub)}, nonzero_shifts={nz})")
            for m in ["motion_varnet", "moco_varnet"]:
                tc = "inter_rep_ssim" if sub_name == "real_intra_scan_motion" else f"{m}_ssim"
                tgt = get_floats(sub, tc)
                s_med = sorted(tgt)
                med = s_med[len(s_med) // 2] if len(s_med) % 2 == 1 else 0.5 * (s_med[len(s_med) // 2 - 1] + s_med[len(s_med) // 2])
                zsn = loo_z(get_floats(sub, f"{m}_shot_aligned_now"))
                zo = loo_z(get_floats(sub, f"{m}_ours"))
                zg = loo_z(get_floats(sub, f"{m}_img_grad_entropy"))
                zf = loo_z(get_floats(sub, f"{m}_fulldc"))
                for lbl, sc in [
                    ("Shot+NoW", get_floats(sub, f"{m}_shot_aligned_now")),
                    ("Grad", get_floats(sub, f"{m}_img_grad_entropy")),
                    ("GD LOO", [0.5 * a + 0.5 * b for a, b in zip(zg, zf)]),
                    ("Dual LOO", [0.5 * a + 0.5 * b for a, b in zip(zo, zg)]),
                    ("Tri LOO", [(a + b + c) / 3.0 for a, b, c in zip(zo, zg, zf)]),
                ]:
                    rc = rc_metrics(sc, tgt, med)
                    print(f"    {m:14s} | {lbl:10s} | MedFail={rc['aurc']:.4f} | Rho={spearman_fail(sc, tgt):+.3f}")

    export_cases(te_all, m4, fp_norm15, args.export_cases_csv)

    if args.blind_csv and args.blind_csv.exists():
        blind = load_csv(args.blind_csv)
        bl_orig = [r for r in blind if r["regime"] in ORIG_REGIMES]
        bl_mis = [r for r in blind if r["regime"] not in ORIG_REGIMES]
        print(f"\n=== [6] Untouched P2 Blind Confirmation ({args.blind_csv}, n={len(blind)}, vols={len(set(r['file'] for r in blind))}) ===")
        for lbl, sub in [("BLIND ORIG-6", bl_orig), ("BLIND MISMATCH-2", bl_mis), ("BLIND ALL-8", blind)]:
            if sub:
                print_table_block(lbl, sub, models, fp_norm15, args.n_boot)
        # Frozen CRC evaluation using the fixed 30-vol `cal_crc` threshold
        bl_files = [r["file"] for r in blind]
        print("\n  --- Frozen CRC on Blind Cohort (tau fitted strictly on 30-vol cal_crc) ---")
        for m in ["motion_varnet", "moco_varnet"]:
            sc_c = build_scores(cal_crc, m, fp_norm15[m])
            sc_b = build_scores(blind, m, fp_norm15[m])
            c_t = get_floats(cal_crc, f"{m}_ssim")
            b_t = get_floats(blind, f"{m}_ssim")
            c_f = [r["file"] for r in cal_crc]
            for kname in ["GD (Grad+FullDC)", "Dual (Shot+Grad)", "Tri (Shot+Grad+FDC)"]:
                for alpha in (0.15, 0.12):
                    _, cov, jf, cf = eval_disjoint_crc(c_f, sc_c[kname], c_t, bl_files, sc_b[kname], b_t, alpha)
                    print(f"    {m:14s} | {kname:20s} | a<={alpha:.2f} | Cov={cov:5.1f}% | Joint={jf:4.1f}% | Cond={cf:4.1f}%")


if __name__ == "__main__":
    main()
