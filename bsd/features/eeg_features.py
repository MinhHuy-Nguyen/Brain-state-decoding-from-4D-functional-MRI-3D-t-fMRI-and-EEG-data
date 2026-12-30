"""Đặc trưng EEG cho từng epoch 30 s (ý tưởng giống các bộ chấm giấc ngủ tự động như YASA)."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def _hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx, ddx = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    v0, v1, v2 = x.var(-1), dx.var(-1), ddx.var(-1)
    mob = np.sqrt(v1 / (v0 + 1e-12))
    comp = np.sqrt(v2 / (v1 + 1e-12)) / (mob + 1e-12)
    return mob, comp


def epoch_features(epochs: np.ndarray, sfreq: float, ch_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """epochs: (n_epochs, n_channels, n_times) -> (n_epochs, n_features), tên cột."""
    f, psd = welch(epochs, fs=sfreq, nperseg=int(4 * sfreq), axis=-1)       # (e, c, f)
    total_mask = (f >= 0.5) & (f < 30)
    total = psd[..., total_mask].sum(-1) + 1e-12
    feats, names = [], []
    for band, (lo, hi) in BANDS.items():
        bp = psd[..., (f >= lo) & (f < hi)].sum(-1)
        feats.append(bp / total)
        names += [f"eeg_{c}_rel_{band}" for c in ch_names]
    abs_bp = {b: psd[..., (f >= lo) & (f < hi)].sum(-1) + 1e-12 for b, (lo, hi) in BANDS.items()}
    feats.append(np.log10(total))
    names += [f"eeg_{c}_logpow" for c in ch_names]
    feats.append(np.log10(abs_bp["theta"] / abs_bp["alpha"]))
    names += [f"eeg_{c}_theta_alpha" for c in ch_names]
    feats.append(np.log10(abs_bp["delta"] / abs_bp["beta"]))
    names += [f"eeg_{c}_delta_beta" for c in ch_names]
    p = psd[..., total_mask] / total[..., None]
    feats.append(-(p * np.log2(p + 1e-12)).sum(-1) / np.log2(p.shape[-1]))
    names += [f"eeg_{c}_spec_entropy" for c in ch_names]
    mob, comp = _hjorth(epochs)
    feats += [mob, comp]
    names += [f"eeg_{c}_hjorth_mob" for c in ch_names] + [f"eeg_{c}_hjorth_comp" for c in ch_names]
    # Biên độ đỉnh-đỉnh (theo dõi nhiễu còn sót)
    feats.append(np.log10(np.ptp(epochs, axis=-1) + 1e-6))
    names += [f"eeg_{c}_log_ptp" for c in ch_names]
    return np.concatenate(feats, axis=1).astype(np.float32), names
