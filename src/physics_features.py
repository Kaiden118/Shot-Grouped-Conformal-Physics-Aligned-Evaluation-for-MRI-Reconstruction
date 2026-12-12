from typing import Dict, Tuple

import numpy as np


def estimate_kspace_noise_sigma_c(kspace: np.ndarray, mask_2d: np.ndarray) -> float:
    """
    Estimate complex noise std sigma_c from sampled outer high-frequency k-space corners
    (NEVER using zero-filled unmeasured locations).
    For CN(0, sigma_c^2), Re and Im each have std = sigma_c / sqrt(2).
    """
    h, w = kspace.shape
    ch, cw = max(8, h // 8), max(8, w // 8)
    corner_mask = np.zeros_like(mask_2d, dtype=bool)
    corner_mask[:ch, :cw] = True
    corner_mask[:ch, -cw:] = True
    corner_mask[-ch:, :cw] = True
    corner_mask[-ch:, -cw:] = True

    sampled_corners = kspace[corner_mask & (mask_2d > 0.5)]
    if sampled_corners.size < 32:
        # 备选：使用外围高频已采区域（距中心 > 75%）
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        outer = (((yy - cy) / (0.5 * h)) ** 2 + ((xx - cx) / (0.5 * w)) ** 2) > 0.75**2
        sampled_corners = kspace[outer & (mask_2d > 0.5)]

    if sampled_corners.size < 16:
        return 1e-6

    vals = np.concatenate([sampled_corners.real, sampled_corners.imag])
    mad = float(np.median(np.abs(vals - np.median(vals))))
    sigma_ri = mad / 0.67448975
    return float(max(1e-8, sigma_ri * np.sqrt(2.0)))


def extract_phase_sensitive_diagnostics(
    kspace: np.ndarray,
    mask_2d: np.ndarray,
    acs_1d: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract diagnostics for UNKNOWN encoding/phase anomalies and noise only
    (does not re-predict known metadata like mask/accel/PE axis).
    Sensitive to pure-phase perturbations |exp(i*phi)*y| == |y|.
    """
    h, w = kspace.shape
    mask_1d = mask_2d[0] > 0.5
    sigma_c_hat = estimate_kspace_noise_sigma_c(kspace, mask_2d)

    # 1. 相邻已采 PE 线的复数内积相位差（对纯相位斜坡敏感）
    valid_adj = mask_1d[:-1] & mask_1d[1:]
    if np.any(valid_adj):
        c_adj = np.sum(kspace[:, 1:][:, valid_adj] * np.conj(kspace[:, :-1][:, valid_adj]), axis=0)
        dphi_adj = np.abs(np.angle(c_adj))
        # 对非 ACS 外围相邻线的跳变更聚焦
        non_acs_adj = valid_adj & (~acs_1d[:-1]) & (~acs_1d[1:])
        if np.any(non_acs_adj):
            c_outer = np.sum(kspace[:, 1:][:, non_acs_adj] * np.conj(kspace[:, :-1][:, non_acs_adj]), axis=0)
            outer_phase_jump_mean = float(np.mean(np.abs(np.angle(c_outer))))
            outer_phase_jump_max = float(np.max(np.abs(np.angle(c_outer))))
        else:
            outer_phase_jump_mean = float(np.mean(dphi_adj))
            outer_phase_jump_max = float(np.max(dphi_adj))
        adj_phase_jump_std = float(np.std(dphi_adj))
    else:
        outer_phase_jump_mean, outer_phase_jump_max, adj_phase_jump_std = 0.0, 0.0, 0.0

    # 2. 共轭对称局部破坏度（仅对比同时被采样的对称共轭点对）
    k_conj_rev = np.conj(kspace[::-1, ::-1])
    m_sym = (mask_2d > 0.5) & (mask_2d[::-1, ::-1] > 0.5)
    # 去除线性背景相位影响：只看相邻对称点对之间的相位差一致性
    if np.sum(m_sym) > 32:
        # 构造局部共轭一致性指标（幅值差与复归一化相关）
        a = kspace[m_sym]
        b = k_conj_rev[m_sym]
        conj_corr = float(np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    else:
        conj_corr = 1.0

    # 3. 相对信噪比指标
    rms = float(np.sqrt(np.mean(np.abs(kspace[mask_2d > 0.5]) ** 2))) + 1e-12
    rel_noise = float(sigma_c_hat / rms)

    diag = {
        "sigma_c_hat": sigma_c_hat,
        "rel_noise_hat": rel_noise,
        "outer_phase_jump_mean": outer_phase_jump_mean,
        "outer_phase_jump_max": outer_phase_jump_max,
        "adj_phase_jump_std": adj_phase_jump_std,
        "conj_symmetry_corr": conj_corr,
    }
    vec = np.array(list(diag.values()), dtype=np.float32)
    return vec, diag