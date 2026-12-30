"""Kiểm tra chất lượng dữ liệu Silver/Gold theo hợp đồng ``configs/data_contract.yaml``.

    python -m bsd.quality --config configs/bigdata.yaml     # dữ liệu trên HDFS (hoặc data_snapshot/ nếu BSD_FS=local)
    python -m bsd.quality --config configs/full32.yaml      # dữ liệu trên đĩa

Hai mức: LỖI (sai cột, sai kiểu, trùng, thiếu, giá trị không thể có) làm lệnh kết thúc với mã 1 nên ``make`` dừng,
dữ liệu sai không đi tiếp vào Cassandra hay bước huấn luyện; CẢNH BÁO (bất thường nhưng có thể đúng) chỉ được ghi lại.
Chỉ đọc, không sửa dữ liệu. Báo cáo: <results>/data_quality.json.

``check_gold_run`` cũng được bsd.pipeline.process gọi trước khi ghi Gold, nên run sai không bao giờ vào Gold.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bsd.config import Config
from bsd.preprocessing.labels import VALID

log = logging.getLogger("bsd.quality")
CONTRACT = Path(__file__).resolve().parent.parent / "configs" / "data_contract.yaml"
ERROR, WARNING = "LỖI", "CẢNH BÁO"
RUN_KEYS = ["subject", "task", "run"]


@dataclass(frozen=True)
class Issue:
    level: str
    check: str
    where: str
    message: str


def load_contract(path: str | Path = CONTRACT) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == ERROR]


def _short(items, n: int = 5) -> str:
    items = [str(i) for i in items]
    return ", ".join(items[:n]) + (f", … ({len(items)})" if len(items) > n else "")


@lru_cache(maxsize=512)
def _match(pattern: str, columns: tuple[str, ...]) -> list[str]:
    """Các cột khớp mẫu; nhớ kết quả vì mọi run có cùng danh sách cột."""
    return [c for c in columns if re.fullmatch(pattern, c)]


def _type_ok(dtype, kind: str) -> bool:
    if kind == "int":
        return pd.api.types.is_integer_dtype(dtype)
    if kind == "float":
        return pd.api.types.is_float_dtype(dtype)
    return pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype)


# ---------------- Gold ----------------
def check_columns(df: pd.DataFrame, where: str, cfg_raw: dict, contract: dict) -> list[Issue]:
    """Đủ cột, không cột lạ, đúng kiểu, đúng số cột mỗi nhóm đặc trưng."""
    gold, out = contract["gold"], []
    dup = df.columns[df.columns.duplicated()].unique()
    if len(dup):
        return [Issue(ERROR, "cột", where, f"cột trùng tên: {_short(dup)}")]
    missing = [c for c in gold["keys"] if c not in df.columns]
    if missing:
        out.append(Issue(ERROR, "cột", where, f"thiếu cột khóa: {_short(missing)}"))
    bad = [f"{c} ({df[c].dtype})" for c, kind in gold["keys"].items() if c in df and not _type_ok(df[c].dtype, kind)]
    feats = [c for c in df.columns if c not in gold["keys"] and c != "subject"]
    bad += [f"{c} ({t})" for c, t in df[feats].dtypes.items() if t != np.float32]
    if bad:
        out.append(Issue(ERROR, "kiểu dữ liệu", where, f"sai kiểu: {_short(bad)}"))

    f = cfg_raw["fmri"]
    r, k = f["n_rois"], f["yeo_networks"]
    n = {"rois": r, "networks": k, "network_pairs": k * (k - 1) // 2,
         "roi_pairs": r * (r - 1) // 2 if f.get("full_connectivity") else 0,
         "channels": len(_match(r"eeg_[^_]+_logpow", tuple(feats)))}
    if n["channels"] == 0:
        out.append(Issue(ERROR, "cột", where, "không có kênh EEG nào"))
    known: set[str] = set()
    for spec in gold["features"]:
        cols = _match(spec["pattern"], tuple(feats))
        known.update(cols)
        want = n.get(spec["count"], spec["count"]) * spec.get("times", 1)
        if len(cols) != want:
            out.append(Issue(ERROR, "cột", where, f"nhóm {spec['name']} có {len(cols)} cột, cần {want}"))
    strange = [c for c in feats if c not in known]
    if strange:
        out.append(Issue(ERROR, "cột", where, f"cột lạ: {_short(strange)}"))
    return out


def check_values(df: pd.DataFrame, where: str, contract: dict) -> list[Issue]:
    """Giá trị thiếu/vô hạn và khoảng giá trị. fMRI chỉ được thiếu cả hàng (xem ``check_alignment``)."""
    out = []
    eeg = [c for c in df if c.startswith("eeg_")]
    fmri = [c for c in df if c.startswith("fmri_")]
    feats = tuple(eeg + fmri)
    x = df[list(feats)].to_numpy(dtype=np.float64)
    col = {c: i for i, c in enumerate(feats)}
    inf = np.array(feats)[np.isinf(x).any(axis=0)]
    if len(inf):
        out.append(Issue(ERROR, "giá trị thiếu", where, f"có giá trị vô hạn: {_short(inf)}"))
    nan = df[eeg].columns[df[eeg].isna().any()]
    if len(nan):
        out.append(Issue(ERROR, "giá trị thiếu", where, f"EEG có NaN: {_short(nan)}"))
    m = df[fmri].isna()
    partial = m.any(axis=1) & ~m.all(axis=1)
    if partial.any():
        out.append(Issue(ERROR, "giá trị thiếu", where, f"{int(partial.sum())} epoch chỉ thiếu một phần cột fMRI"))
    for spec in contract["gold"]["features"]:
        cols = _match(spec["pattern"], feats)
        if not cols:
            continue
        a = x[:, [col[c] for c in cols]]
        a = np.where(np.isfinite(a), a, np.nan)
        for key, level, tol in (("range", ERROR, 1e-4), ("typical", WARNING, 0.0)):
            lo, hi = (float("inf") * s if v is None else v for v, s in zip(spec.get(key, [None, None]), (-1, 1)))
            over = (a < lo - tol) | (a > hi + tol)
            if over.any():
                worst = a[over][np.argmax(np.abs(a[over]))]
                out.append(Issue(level, "khoảng giá trị", where,
                                 f"{int(over.sum())} giá trị của {spec['name']} ngoài [{lo:g}, {hi:g}], "
                                 f"vd. {worst:.4g} ở cột {np.array(cols)[over.any(axis=0)][0]}"))
                break                               # đã là LỖI thì không cảnh báo thêm cho cùng nhóm
    # 5 dải tần chia hết 0,5–30 Hz nên tổng tỷ lệ công suất của mỗi kênh phải bằng 1
    for ch in sorted({c[4:-len("_rel_delta")] for c in eeg if c.endswith("_rel_delta")}):
        s = x[:, [col[c] for c in eeg if c.startswith(f"eeg_{ch}_rel_")]].sum(axis=1)
        if (abs(s - 1) > 1e-3).any():                   # NaN so sánh luôn False: đã báo ở phần giá trị thiếu
            out.append(Issue(ERROR, "khoảng giá trị", where, f"tổng tỷ lệ công suất các dải của kênh {ch} khác 1"))
    return out


def check_labels(df: pd.DataFrame, where: str, mapping: dict[str, int]) -> list[Issue]:
    """Nhãn số phải đúng bằng ánh xạ từ nhãn gốc; nhãn gốc không chấm được thì nhãn số phải trống."""
    want = df["stage_raw"].map(lambda s: mapping.get(s, np.nan) if isinstance(s, str) and s in VALID else np.nan)
    got = df["label"].astype(float)
    bad = ~((got == want) | (got.isna() & want.isna()))
    if bad.any():
        i = bad.idxmax()
        return [Issue(ERROR, "nhãn", where, f"{int(bad.sum())} epoch có label không khớp stage_raw, "
                                            f"vd. stage_raw={df.stage_raw[i]!r} nhưng label={got[i]:g}")]
    return []


def check_epochs(df: pd.DataFrame, where: str, contract: dict, qc: dict | None) -> list[Issue]:
    """Epoch không trùng, liên tục từ 0, không nhiều hơn độ dài run."""
    out = []
    ep = df["epoch"].to_numpy()
    if len(ep) == 0:
        return [Issue(ERROR, "epoch", where, "không có epoch nào")]
    n_dup = len(ep) - len(np.unique(ep))
    if n_dup:
        out.append(Issue(ERROR, "trùng", where, f"{n_dup} epoch bị trùng"))
    elif not np.array_equal(np.sort(ep), np.arange(len(ep))):
        out.append(Issue(ERROR, "epoch", where, "số thứ tự epoch không liên tục từ 0"))
    limit = contract["gold"]["max_epochs"].get(str(df["task"].iloc[0]))
    if limit and len(ep) > limit:
        out.append(Issue(WARNING, "epoch", where, f"{len(ep)} epoch, nhiều hơn {limit}"))
    elif limit and len(ep) < limit:
        why = "file EEG gốc bị cắt cụt" if (qc or {}).get("eeg_truncated") else "không rõ lý do"
        out.append(Issue(WARNING, "epoch", where, f"chỉ có {len(ep)}/{limit} epoch ({why})"))
    return out


def check_alignment(df: pd.DataFrame, where: str, qc: dict | None) -> list[Issue]:
    """fMRI phải trống khi và chỉ khi QC ghi run đó lệch thời gian với EEG (2 run ngủ của sub-18)."""
    empty = df[[c for c in df if c.startswith("fmri_")]].isna().all(axis=1)
    aligned = (qc or {}).get("fmri_aligned")
    if aligned is False:
        if not empty.all():
            return [Issue(ERROR, "căn thời gian", where, "fMRI lệch thời gian với EEG nhưng đặc trưng fMRI chưa đặt NaN")]
        return [Issue(WARNING, "căn thời gian", where, "fMRI lệch thời gian với EEG, đã đặt NaN đúng quy định")]
    if empty.any():
        note = "dù QC ghi khớp thời gian" if aligned else "và không có file QC để đối chiếu"
        level = ERROR if aligned and empty.all() else WARNING
        return [Issue(level, "căn thời gian", where, f"{int(empty.sum())}/{len(df)} epoch trống fMRI {note}")]
    return []


def check_gold_run(df: pd.DataFrame, where: str, cfg_raw: dict, contract: dict, qc: dict | None = None) -> list[Issue]:
    """Mọi kiểm tra trên bảng Gold của một run. Sai cột thì dừng ở đó vì các kiểm tra sau cần đủ cột."""
    out = check_columns(df, where, cfg_raw, contract)
    if errors(out):
        return out
    if len(df) == 0:
        return [Issue(ERROR, "epoch", where, "không có epoch nào")]
    m = re.fullmatch(r"sub-(\w+?)_task-([a-z]+)_run-(\d+)", where)
    if m and not ((df["task"] == m[2]) & (df["run"] == int(m[3]))).all():
        out.append(Issue(ERROR, "trùng", where, "cột task/run không khớp tên file"))
    return (out + check_epochs(df, where, contract, qc) + check_labels(df, where, cfg_raw["labels"]["mapping"])
            + check_values(df, where, contract) + check_alignment(df, where, qc))


def check_gold_table(runs: dict[str, pd.DataFrame], cfg_raw: dict, contract: dict) -> list[Issue]:
    """Kiểm tra giữa các run: đủ người, cùng danh sách cột, không trùng khóa hay trùng nội dung, tỷ lệ thiếu nhãn."""
    if not runs:
        return [Issue(ERROR, "đủ dữ liệu", "Gold", "không có file nào")]
    out = []
    want = cfg_raw["dataset"]["subjects"]
    if want != "all":
        have = {w[4:].split("_")[0] for w in runs}
        for text, subs in (("thiếu người", set(want) - have), ("có người ngoài cấu hình", have - set(want))):
            if subs:
                out.append(Issue(ERROR, "đủ dữ liệu", "Gold", f"{text}: {_short(sorted(subs), 40)}"))
    common = Counter(tuple(d.columns) for d in runs.values()).most_common(1)[0][0]
    odd = [w for w, d in runs.items() if tuple(d.columns) != common]
    if odd:
        out.append(Issue(ERROR, "cột", "Gold", f"danh sách/thứ tự cột khác các run còn lại: {_short(odd)}"))
        return out
    df = pd.concat([d.assign(subject=w[4:].split("_")[0]) for w, d in runs.items()], ignore_index=True)
    keys = RUN_KEYS + ["epoch"]
    if not set(keys) <= set(df.columns):
        return out
    dup = df[df.duplicated(keys)]
    if len(dup):
        out.append(Issue(ERROR, "trùng", "Gold", f"{len(dup)} hàng trùng khóa (subject, task, run, epoch)"))
    # Cùng một bản ghi EEG nằm dưới hai tên: số thực float32 trùng hết mọi cột thì không thể là ngẫu nhiên
    eeg = [c for c in df if c.startswith("eeg_")]
    same = df[df.duplicated(eeg, keep=False) & ~df.duplicated(keys, keep=False)]
    if eeg and len(same):
        names = (same.subject + "/" + same.task + "-" + same.run.astype(str)).unique()
        out.append(Issue(ERROR, "trùng", "Gold", f"{len(same)} epoch có đặc trưng EEG giống hệt nhau: {_short(names)}"))
    if "label" in df:
        frac, limit = float(df["label"].isna().mean()), contract["gold"]["max_unlabeled_fraction"]
        if frac > limit:
            out.append(Issue(WARNING, "nhãn", "Gold", f"{frac:.1%} epoch không có nhãn (ngưỡng {limit:.0%})"))
    return out


# ---------------- Silver ----------------
def check_silver_run(ts: pd.DataFrame, where: str, cfg_raw: dict, contract: dict, qc: dict | None) -> list[Issue]:
    """Chuỗi ROI: đủ vùng, đủ volume, không thiếu giá trị, đã chuẩn hóa z."""
    n_rois = cfg_raw["fmri"]["n_rois"]
    if list(ts.columns) != [f"roi{i:03d}" for i in range(n_rois)]:
        return [Issue(ERROR, "cột", where, f"chuỗi ROI phải có đúng {n_rois} cột roi000…, đang có {ts.shape[1]}")]
    a = ts.to_numpy(dtype=np.float64)
    if len(a) == 0 or not np.isfinite(a).all():
        return [Issue(ERROR, "giá trị thiếu", where, "chuỗi ROI trống hoặc có NaN/vô hạn")]
    out = []
    n = (qc or {}).get("n_volumes_fmri")
    if n is not None and n != len(a):
        out.append(Issue(ERROR, "đủ dữ liệu", where, f"chuỗi ROI có {len(a)} volume, QC ghi {n}"))
    s = contract["silver"]
    off = (abs(a.mean(0)) > s["zscore_tolerance"]) | (abs(a.std(0, ddof=1) - 1) > s["zscore_tolerance"])
    if off.any():
        out.append(Issue(ERROR, "khoảng giá trị", where, f"{int(off.sum())} vùng chưa chuẩn hóa z (hoặc tín hiệu phẳng)"))
    elif a.min() < s["typical"][0] or a.max() > s["typical"][1]:
        out.append(Issue(WARNING, "khoảng giá trị", where, f"chuỗi ROI có đỉnh bất thường: {np.abs(a).max():.1f} độ lệch chuẩn"))
    return out


# ---------------- Đọc dữ liệu (đĩa hoặc HDFS) và báo cáo ----------------
def _locations(cfg: Config) -> tuple[str, str]:
    """(Gold, Silver). Config có mục ``bigdata`` thì kiểm tra đúng bản mà Spark sẽ đọc (HDFS, trừ khi BSD_FS=local)."""
    if "bigdata" in cfg.raw:
        from bsd.bigdata.session import hdfs_uri
        return hdfs_uri(cfg, "gold", "features"), hdfs_uri(cfg, "silver")
    return str(cfg.path("gold") / "features"), str(cfg.path("silver"))


def _list(uri: str):
    from pyarrow import fs

    if "://" in uri:
        filesystem, path = fs.FileSystem.from_uri(uri)
    else:
        filesystem, path = fs.LocalFileSystem(), uri
    files = filesystem.get_file_info(fs.FileSelector(path, recursive=True, allow_not_found=True))
    return filesystem, sorted(f.path for f in files if f.is_file)


def audit(cfg: Config) -> dict:
    """Kiểm tra toàn bộ Silver/Gold của một config, ghi data_quality.json và trả về báo cáo."""
    import pyarrow.parquet as pq

    t0, contract = time.time(), load_contract()
    gold_uri, silver_uri = _locations(cfg)
    gfs, gfiles = _list(gold_uri)
    sfs, sfiles = _list(silver_uri)

    def name(path: str, suffix: str) -> str:
        return path.rsplit("/", 1)[-1][:-len(suffix)]

    def read(filesystem, path: str) -> pd.DataFrame:
        with filesystem.open_input_file(path) as f:          # đọc từng file: không suy ra cột từ tên thư mục
            return pq.ParquetFile(f).read().to_pandas()

    def read_qc(path: str) -> dict:
        with sfs.open_input_file(path) as f:
            return json.loads(f.read())

    gold_paths = [p for p in gfiles if p.endswith(".parquet")]
    roi_paths = {name(p, "_roi-timeseries.parquet"): p for p in sfiles if p.endswith("_roi-timeseries.parquet")}
    qc_paths = {name(p, "_qc.json"): p for p in sfiles if p.endswith("_qc.json")}
    issues: list[Issue] = []
    seen = Counter(name(p, ".parquet") for p in gold_paths)
    if dup := [w for w, n in seen.items() if n > 1]:
        issues.append(Issue(ERROR, "trùng", "Gold", f"cùng một run nằm ở nhiều thư mục: {_short(dup)}"))
    wrong = [p.rsplit("/", 1)[-1] for p in gold_paths
             if f"/subject={name(p, '.parquet')[4:].split('_')[0]}/" not in p]
    if wrong:
        issues.append(Issue(ERROR, "trùng", "Gold", f"file nằm sai thư mục subject=: {_short(wrong)}"))

    with ThreadPoolExecutor(8) as ex:
        qcs = dict(zip(qc_paths, ex.map(read_qc, qc_paths.values())))
        runs = dict(zip((name(p, ".parquet") for p in gold_paths), ex.map(lambda p: read(gfs, p), gold_paths)))
        for where, df in runs.items():
            issues += check_gold_run(df, where, cfg.raw, contract, qcs.get(where))
        issues += check_gold_table(runs, cfg.raw, contract)
        for where, ts in zip(roi_paths, ex.map(lambda p: read(sfs, p), roi_paths.values())):
            issues += check_silver_run(ts, where, cfg.raw, contract, qcs.get(where))

    if not roi_paths:
        issues.append(Issue(WARNING, "đủ dữ liệu", "Silver", "không có chuỗi ROI nào (bước make graph cần dữ liệu này)"))
    else:
        for text, extra in (("có Gold nhưng thiếu Silver", set(runs) - set(roi_paths)),
                            ("có Silver nhưng thiếu Gold", set(roi_paths) - set(runs))):
            if extra:
                issues.append(Issue(WARNING, "đủ dữ liệu", "Silver", f"{text}: {_short(sorted(extra))}"))
    n_err = len(errors(issues))
    shown = [u.replace(f"{cfg.root}/", "") for u in (gold_uri, silver_uri)]       # không ghi đường dẫn riêng của máy
    report = {"passed": n_err == 0, "gold": shown[0], "silver": shown[1], "gold_runs": len(runs),
              "gold_epochs": int(sum(len(d) for d in runs.values())), "silver_runs": len(roi_paths),
              "errors": n_err, "warnings": len(issues) - n_err, "seconds": round(time.time() - t0, 1),
              "issues": [asdict(i) for i in issues]}
    (cfg.path("results") / "data_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra chất lượng dữ liệu Silver/Gold")
    ap.add_argument("--config", default="configs/full32.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    r = audit(Config.load(a.config))
    for i in r["issues"]:
        log.log(logging.ERROR if i["level"] == ERROR else logging.WARNING, "[%s] %s | %s: %s",
                i["level"], i["check"], i["where"], i["message"])
    log.info("%s: %d run Gold (%d epoch), %d run Silver, %d lỗi, %d cảnh báo, %.1f s",
             "ĐẠT" if r["passed"] else "KHÔNG ĐẠT, dừng tại đây", r["gold_runs"], r["gold_epochs"], r["silver_runs"],
             r["errors"], r["warnings"], r["seconds"])
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
