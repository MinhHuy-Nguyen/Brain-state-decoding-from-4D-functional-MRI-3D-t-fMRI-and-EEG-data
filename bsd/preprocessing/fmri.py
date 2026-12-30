"""Tiền xử lý fMRI 4D: từ NIfTI (x, y, z, t) về ma trận chuỗi thời gian theo vùng (t × ROI).

Dùng bản fMRI đã được nhóm tác giả tiền xử lý và đưa về không gian MNI 2 mm
(sourcedata/fMRI_processed_file_1, 91×109×91×429). Nếu dùng BOLD thô thì cần chạy
fMRIPrep trước (xem README); hàm ở đây giả định ảnh đã ở không gian MNI.

Một run 15 phút ≈ 1,6 GB trong RAM; sau khi trích theo atlas Schaefer 200 vùng chỉ còn
429 × 200 số thực ≈ 0,3 MB — giảm khoảng 5.000 lần. Đây là bước "thu gọn" quan trọng nhất
của pipeline dữ liệu lớn.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass
class Atlas:
    maps: str
    labels: list[str]        # tên vùng, không có Background
    networks: list[str]      # mạng Yeo của từng vùng (Vis, SomMot, DorsAttn, ...)


@lru_cache(maxsize=4)
def load_atlas(n_rois: int = 200, yeo_networks: int = 7, data_dir: str = "data/atlas") -> Atlas:
    from nilearn import datasets

    a = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=yeo_networks,
                                           resolution_mm=2, data_dir=data_dir, verbose=0)
    labels = [lab.decode() if isinstance(lab, bytes) else str(lab) for lab in a.labels]
    labels = [lab for lab in labels if lab.lower() != "background"]
    nets = [lab.split("_")[2] for lab in labels]
    return Atlas(str(a.maps), labels, nets)


def extract_roi_timeseries(nifti: str | Path, atlas: Atlas, tr: float,
                           high_pass: float = 0.01, low_pass: float = 0.1) -> np.ndarray:
    """Trả về (n_volumes, n_rois) float32 đã detrend, lọc thông dải và chuẩn hóa z."""
    import nibabel as nib
    from nilearn.maskers import NiftiLabelsMasker

    img = nib.load(str(nifti))
    masker = NiftiLabelsMasker(labels_img=atlas.maps, standardize="zscore_sample", detrend=True,
                               high_pass=high_pass, low_pass=low_pass, t_r=tr,
                               resampling_target="labels", verbose=0)
    ts = masker.fit_transform(img)
    return ts.astype(np.float32)


def epoch_volume_index(n_volumes: int, tr: float, epoch_sec: float, n_epochs: int,
                       hrf_shift_sec: float) -> list[np.ndarray]:
    """Chỉ số các volume thuộc mỗi epoch, sau khi dịch theo độ trễ huyết động (HRF).

    Volume i được thu tại thời điểm i·TR. Epoch e (tính từ volume đầu tiên) ứng với hoạt động
    thần kinh trong [30e, 30e+30); tín hiệu BOLD tương ứng xuất hiện muộn hơn ``hrf_shift_sec``.
    """
    t = np.arange(n_volumes) * tr
    out = []
    for e in range(n_epochs):
        lo, hi = e * epoch_sec + hrf_shift_sec, (e + 1) * epoch_sec + hrf_shift_sec
        out.append(np.where((t >= lo) & (t < hi))[0])
    return out
