from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from skimage.metrics import structural_similarity as ssim


def fft2c(img: np.ndarray) -> np.ndarray:
    """Centered 2D orthonormal FFT (fastMRI convention)."""
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Centered 2D orthonormal IFFT (fastMRI convention)."""
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kspace, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def center_crop(data: np.ndarray, shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    h, w = data.shape[-2], data.shape[-1]
    th, tw = shape
    w_from = max(0, (w - tw) // 2)
    h_from = max(0, (h - th) // 2)
    return data[..., h_from : h_from + th, w_from : w_from + tw]


def kspace_to_mag(kspace: np.ndarray, crop_shape: Tuple[int, int] = (320, 320)) -> np.ndarray:
    img = np.abs(ifft2c(kspace))
    if crop_shape is not None:
        img = center_crop(img, crop_shape)
    return img.astype(np.float32)


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    if mse <= 1e-16:
        return 100.0
    data_range = float(gt.max() - gt.min()) + 1e-8
    return float(20.0 * np.log10(data_range / np.sqrt(mse)))


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    data_range = float(gt.max() - gt.min()) + 1e-8
    return float(ssim(gt, pred, data_range=data_range))


def get_acs_bounds(num_pe: int, center_fraction: float = 0.08) -> Tuple[int, int]:
    num_low = max(4, int(round(num_pe * center_fraction)))
    pad = (num_pe - num_low + 1) // 2
    return pad, pad + num_low


def make_1d_cartesian_mask(
    shape: Tuple[int, int],
    accel: float = 4.0,
    center_fraction: float = 0.08,
    mode: str = "random",
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return 2D mask (H, W) along PE=-1 (columns) and boolean ACS 1D vector."""
    rng = np.random.default_rng(seed)
    h, w = shape
    acs_l, acs_r = get_acs_bounds(w, center_fraction)
    acs_1d = np.zeros(w, dtype=bool)
    acs_1d[acs_l:acs_r] = True

    mask_1d = np.zeros(w, dtype=np.float32)
    mask_1d[acs_1d] = 1.0
    num_low = int(np.sum(acs_1d))

    if accel > 1.0:
        if mode == "equispaced":
            step = max(1, int(round(accel)))
            offset = int(rng.integers(0, step))
            mask_1d[offset::step] = 1.0
        elif mode == "random":
            prob = max(0.0, min(1.0, (w / accel - num_low) / max(1, w - num_low)))
            mask_1d[rng.random(w) < prob] = 1.0
        else:
            raise ValueError(f"Unknown mask mode: {mode}")
    else:
        mask_1d[:] = 1.0

    return np.broadcast_to(mask_1d[None, :], (h, w)).copy(), acs_1d


def assign_shots(num_pe: int, acs_1d: np.ndarray, shot_size: int = 16) -> np.ndarray:
    """Assign each PE line to a shot group (ACS gets group -1 = static reference)."""
    shot_ids = np.full(num_pe, -1, dtype=np.int32)
    non_acs = np.where(~acs_1d)[0]
    for idx, col in enumerate(non_acs):
        shot_ids[col] = idx // max(2, shot_size)
    return shot_ids


def apply_shot_grouped_motion_pe(
    kspace: np.ndarray,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    motion_std_px: float = 3.0,
    corrupt_shot_frac: float = 0.5,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[int, float]]:
    """
    Simulate piecewise-constant rigid translational motion grouped by shots.
    Lines in the same shot share the exact shift (enabling T -> V prediction).
    """
    rng = np.random.default_rng(seed)
    out = kspace.copy()
    h, _ = out.shape
    fe_coords = np.linspace(-0.5, 0.5, h, dtype=np.float32)

    unique_shots = [int(s) for s in np.unique(shot_ids) if s >= 0]
    n_corrupt = max(1, int(round(len(unique_shots) * corrupt_shot_frac)))
    corrupt_shots = set(rng.choice(unique_shots, size=min(n_corrupt, len(unique_shots)), replace=False).tolist())

    true_shifts: Dict[int, float] = {}
    for sid in unique_shots:
        shift_px = float(rng.normal(0.0, motion_std_px)) if sid in corrupt_shots else 0.0
        true_shifts[sid] = shift_px
        if shift_px != 0.0:
            ramp = np.exp(-1j * 2.0 * np.pi * shift_px * fe_coords).astype(np.complex64)
            cols = np.where(shot_ids == sid)[0]
            out[:, cols] *= ramp[:, None]
    return out, true_shifts


def apply_kspace_noise(kspace: np.ndarray, noise_rel_std: float = 0.05, seed: int = 0) -> Tuple[np.ndarray, float]:
    """Add complex white Gaussian noise CN(0, sigma_c^2). Return noisy kspace and sigma_c."""
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt(np.mean(np.abs(kspace) ** 2))) + 1e-12
    sigma_c = noise_rel_std * rms
    sigma_ri = sigma_c / np.sqrt(2.0)
    noise = (rng.normal(0.0, sigma_ri, kspace.shape) + 1j * rng.normal(0.0, sigma_ri, kspace.shape)).astype(np.complex64)
    return (kspace + noise).astype(np.complex64), float(sigma_c)


def make_shot_grouped_holdout_folds(
    mask_2d: np.ndarray,
    acs_1d: np.ndarray,
    shot_ids: np.ndarray,
    n_folds: int = 4,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create K cross-fitted splits (T_mask, V_mask) stratified inside each shot.
    ACS lines ALWAYS stay in T_mask so sensitivity / center estimation never breaks.
    """
    rng = np.random.default_rng(seed)
    h, w = mask_2d.shape
    mask_1d = mask_2d[0] > 0.5
    fold_assign = np.full(w, -1, dtype=np.int32)

    unique_shots = [int(s) for s in np.unique(shot_ids) if s >= 0]
    for sid in unique_shots:
        cols = np.where((shot_ids == sid) & mask_1d & (~acs_1d))[0]
        if len(cols) == 0:
            continue
        shuffled = rng.permutation(cols)
        for i, col in enumerate(shuffled):
            fold_assign[col] = i % n_folds

    folds = []
    for k in range(n_folds):
        v_1d = (fold_assign == k)
        t_1d = mask_1d & (~v_1d)
        t_2d = np.broadcast_to(t_1d[None, :], (h, w)).astype(np.float32).copy()
        v_2d = np.broadcast_to(v_1d[None, :], (h, w)).astype(np.float32).copy()
        folds.append((t_2d, v_2d))
    return folds


@dataclass
class CompoundSimData:
    kspace_measured: np.ndarray
    mask_2d: np.ndarray
    acs_1d: np.ndarray
    shot_ids: np.ndarray
    img_gt: np.ndarray
    sigma_c_true: float
    true_shifts: Dict[int, float]


def simulate_compound_scan(
    full_kspace: np.ndarray,
    accel: float = 4.0,
    mask_mode: str = "random",
    shot_size: int = 16,
    motion_std_px: float = 3.0,
    corrupt_shot_frac: float = 0.5,
    noise_rel_std: float = 0.05,
    seed: int = 0,
) -> CompoundSimData:
    """Simulate realistic compound acquisition: shot-grouped motion + noise + 1D undersampling."""
    img_gt = kspace_to_mag(full_kspace)
    mask_2d, acs_1d = make_1d_cartesian_mask(full_kspace.shape, accel=accel, mode=mask_mode, seed=seed)
    shot_ids = assign_shots(full_kspace.shape[1], acs_1d, shot_size=shot_size)

    k_motion, true_shifts = apply_shot_grouped_motion_pe(
        full_kspace, acs_1d, shot_ids, motion_std_px=motion_std_px, corrupt_shot_frac=corrupt_shot_frac, seed=seed + 1
    )
    k_noisy, sigma_c = apply_kspace_noise(k_motion, noise_rel_std=noise_rel_std, seed=seed + 2)
    k_meas = (k_noisy * mask_2d).astype(np.complex64)

    return CompoundSimData(
        kspace_measured=k_meas,
        mask_2d=mask_2d,
        acs_1d=acs_1d,
        shot_ids=shot_ids,
        img_gt=img_gt,
        sigma_c_true=sigma_c,
        true_shifts=true_shifts,
    )