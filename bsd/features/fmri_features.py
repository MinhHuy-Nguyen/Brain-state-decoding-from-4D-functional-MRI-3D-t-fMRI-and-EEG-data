"""Đặc trưng fMRI cho từng epoch từ chuỗi thời gian theo vùng (ROI)."""
from __future__ import annotations

import numpy as np


def _upper(m: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(m.shape[0], k=1)
    return m[i, j]


def epoch_features(ts: np.ndarray, vol_idx: list[np.ndarray], networks: list[str],
                   full_connectivity: bool = False) -> tuple[np.ndarray, list[str]]:
    """ts: (n_volumes, n_rois). Trả về (n_epochs, n_features), tên cột.

    - Biên độ trung bình và độ lệch chuẩn của từng ROI trong epoch.
    - Trung bình theo 7 mạng Yeo + tín hiệu toàn cục.
    - Kết nối chức năng động giữa 7 mạng (21 cạnh), tùy chọn toàn bộ 19.900 cạnh ROI–ROI.
    """
    n_rois = ts.shape[1]
    net_names = sorted(set(networks))
    net_idx = [np.array([i for i, n in enumerate(networks) if n == k]) for k in net_names]
    rows, names = [], None
    for idx in vol_idx:
        if len(idx) < 5:
            rows.append(None)
            continue
        x = ts[idx]                                        # (v, r)
        net = np.stack([x[:, ii].mean(1) for ii in net_idx], 1)   # (v, 7)
        with np.errstate(invalid="ignore", divide="ignore"):
            net_fc = np.nan_to_num(np.corrcoef(net.T))
        parts = [x.mean(0), x.std(0), net.mean(0), net.std(0),
                 [x.mean(), x.mean(1).std()], np.arctanh(np.clip(_upper(net_fc), -0.999, 0.999))]
        if full_connectivity:
            with np.errstate(invalid="ignore", divide="ignore"):
                fc = np.nan_to_num(np.corrcoef(x.T))
            parts.append(np.arctanh(np.clip(_upper(fc), -0.999, 0.999)))
        rows.append(np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts]))
        if names is None:
            names = ([f"fmri_roi{r:03d}_mean" for r in range(n_rois)]
                     + [f"fmri_roi{r:03d}_std" for r in range(n_rois)]
                     + [f"fmri_net_{n}_mean" for n in net_names]
                     + [f"fmri_net_{n}_std" for n in net_names]
                     + ["fmri_global_mean", "fmri_global_std"]
                     + [f"fmri_fc_{a}_{b}" for i, a in enumerate(net_names) for b in net_names[i + 1:]])
            if full_connectivity:
                names += [f"fmri_fc_roi{a:03d}_{b:03d}" for a in range(n_rois) for b in range(a + 1, n_rois)]
    width = len(names) if names else 0
    out = np.full((len(vol_idx), width), np.nan, dtype=np.float32)
    for e, r in enumerate(rows):
        if r is not None:
            out[e] = r
    return out, names or []
