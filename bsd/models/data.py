"""Nạp bảng đặc trưng Gold và chuẩn hóa theo từng người."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

KEYS = ["subject", "task", "run", "epoch", "stage_raw", "label"]


def load_gold(gold: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(Path(gold) / "features")
    # phân vùng Hive "subject=01" bị suy ra kiểu số -> khôi phục mã 2 chữ số
    df["subject"] = df["subject"].astype(str).str.zfill(2)
    return df.sort_values(["subject", "task", "run", "epoch"]).reset_index(drop=True)


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    eeg = [c for c in df.columns if c.startswith("eeg_")]
    fmri = [c for c in df.columns if c.startswith("fmri_")]
    return {"EEG": eeg, "fMRI": fmri, "EEG+fMRI": eeg + fmri}


def subject_normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Chuẩn hóa z trong từng người (không dùng nhãn nên không rò rỉ nhãn).

    Ý tưởng: loại khác biệt biên độ giữa người (trở kháng điện cực, vị trí đầu trong máy).
    Nhược điểm đã đo được (RESULTS.md, thí nghiệm loại bỏ): tỷ lệ giai đoạn ngủ khác nhau rất
    nhiều giữa người (có người toàn Thức, có người gần như toàn N2), nên trừ trung bình của
    từng người cũng xóa mất thông tin về trạng thái -> kết quả KÉM hơn không chuẩn hóa.
    Ngoài ra đây là cách làm "transductive": cần dữ liệu (không nhãn) của người kiểm tra.
    Bật/tắt bằng ``model.subject_norm`` trong config (mặc định: tắt).
    """
    out = df.copy()
    g = out.groupby("subject")[cols]
    out[cols] = ((out[cols] - g.transform("mean")) / (g.transform("std") + 1e-6)).astype(np.float32)
    return out


def prepare(raw: pd.DataFrame, cols: list[str], subject_norm: bool) -> pd.DataFrame:
    """Bảng epoch có nhãn, chuẩn hóa theo người nếu ``subject_norm`` (thống kê tính trên MỌI
    epoch của người đó, kể cả epoch không có nhãn — giống nhau ở sklearn, PyTorch và Spark)."""
    return labeled(subject_normalize(raw, cols) if subject_norm else raw)


def group_folds(groups: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Các fold GroupKFold theo người. Dùng chung cho sklearn, PyTorch và Spark nên mọi mô hình
    được đánh giá trên cùng các nhóm người kiểm tra."""
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def labeled(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["label"].notna()].copy()
    d["label"] = d["label"].astype(int)
    return d.reset_index(drop=True)


def subsample_folds(folds: list, y, groups, n_subjects: int, seed: int, n_classes: int) -> list:
    """Giữ tập kiểm tra, chỉ lấy ``n_subjects`` người huấn luyện mỗi fold (chọn lại nếu thiếu lớp)."""
    rng = np.random.default_rng(seed)
    out = []
    for tr, te in folds:
        subs = np.unique(groups[tr])
        for _ in range(1000):
            keep = tr[np.isin(groups[tr], rng.choice(subs, n_subjects, replace=False))]
            if len(np.unique(y[keep])) == n_classes:
                break
        else:
            raise ValueError(f"Không chọn được {n_subjects} người có đủ {n_classes} lớp")
        out.append((keep, te))
    return out
