"""Đọc bảng giai đoạn ngủ (sourcedata/sub-XX-sleep-stage.tsv) và chuẩn hóa nhãn.

Định dạng không đồng nhất giữa các người: sub-01 có thêm cột ``subject``; nhãn có các giá trị
ngoài chuẩn như ``(uncertain)``, ``Unscorable``. Những epoch đó bị loại (nhãn = NaN).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

VALID = {"W", "1", "2", "3"}


def read_stage_table(path: str | Path) -> pd.DataFrame:
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        parts = [p for p in re.split(r"\t+", line.strip()) if p != ""]
        if len(parts) < 2:
            continue
        # 3 cột cuối: session, epoch_start_time_sec, stage (stage có thể trống)
        if len(parts) >= 3 and re.fullmatch(r"\d+(\.\d+)?", parts[-2]):
            session, start, stage = parts[-3], parts[-2], parts[-1]
        elif re.fullmatch(r"\d+(\.\d+)?", parts[-1]):
            session, start, stage = parts[-2], parts[-1], ""
        else:
            continue
        m = re.search(r"task-([a-z]+)_run-(\d+)", session, re.I)
        if not m:
            continue
        stage = stage.strip()
        rows.append({"task": m[1].lower(), "run": int(m[2]), "start_sec": float(start),
                     "stage_raw": stage, "stage": stage if stage in VALID else None})
    df = pd.DataFrame(rows)
    df["epoch"] = (df["start_sec"] // 30).astype(int)
    return df


def encode(df: pd.DataFrame, mapping: dict[str, int]) -> pd.Series:
    return df["stage"].map(lambda s: mapping.get(s, np.nan) if isinstance(s, str) else np.nan)
