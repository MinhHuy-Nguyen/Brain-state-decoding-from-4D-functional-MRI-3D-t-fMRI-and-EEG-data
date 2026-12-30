"""Crawler dữ liệu chuẩn BIDS trên OpenNeuro -> danh mục (catalog) trong Apache Cassandra.

    python -m bsd.ingest.bids_crawler --config configs/bigdata.yaml [--datasets ds003768 ds000201]

Các bước:
  1. Liệt kê toàn bộ đối tượng của bộ dữ liệu trên S3 công khai (ListObjectsV2, phân trang).
  2. Tách thực thể BIDS từ tên file: sub, ses, task, run, datatype (anat/func/eeg/dwi...), suffix, extension.
  3. Đọc metadata: dataset_description.json, participants.tsv và sidecar JSON của từng run
     (RepetitionTime của fMRI, SamplingFrequency / EEGChannelCount của EEG) – tải song song nhiều luồng.
  4. Ghi vào Cassandra (bảng ``bids_files`` và ``bids_runs``) bằng truy vấn chuẩn bị sẵn và ghi đồng thời,
     đồng thời lưu bản CSV/JSON trong results/bigdata/ để đưa vào báo cáo.

Crawler này là bước "thu thập dữ liệu chuẩn BIDS" trong hệ sinh thái của đề tài; pipeline xử lý
(bsd.pipeline.run) chỉ cần đọc lại danh mục thay vì liệt kê lại S3.
"""
from __future__ import annotations

import argparse
import http.client
import json
import logging
import re
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from bsd.config import Config
from bsd.ingest.s3 import _get, list_objects

log = logging.getLogger("bsd.crawler")

_ENT = re.compile(r"(?:^|_)(sub|ses|task|run|acq|echo|rec|dir)-([A-Za-z0-9]+)", re.I)
_DATATYPES = {"anat", "func", "dwi", "fmap", "eeg", "meg", "ieeg", "beh", "perf", "pet"}


def parse_bids_path(rel: str) -> dict:
    """Tách thực thể BIDS từ đường dẫn tương đối trong bộ dữ liệu.

    >>> parse_bids_path("sub-01/func/sub-01_task-sleep_run-2_bold.nii.gz")["run"]
    2
    """
    parts = rel.split("/")
    name = parts[-1]
    ext = ""
    for e in (".nii.gz", ".tsv.gz", ".json", ".tsv", ".nii", ".vhdr", ".vmrk", ".eeg", ".edf", ".set", ".fdt", ".bval", ".bvec"):
        if name.lower().endswith(e):
            ext = e
            break
    stem = name[: len(name) - len(ext)] if ext else name.rsplit(".", 1)[0]
    ents = {k.lower(): v for k, v in _ENT.findall(stem.replace(" ", ""))}
    suffix = stem.rsplit("_", 1)[-1] if "_" in stem else stem
    datatype = next((p for p in parts[:-1] if p in _DATATYPES), "sourcedata" if parts[0] == "sourcedata" else "")
    subject = ents.get("sub")
    if subject is None:
        m = re.search(r"sub-?(\d+)", rel, re.I)
        subject = m.group(1) if m else ""
    run = ents.get("run")
    return {"path": rel, "subject": subject.zfill(2) if subject.isdigit() else subject,
            "task": (ents.get("task") or "").lower(), "run": int(run) if run and run.isdigit() else None,
            "datatype": datatype, "suffix": suffix, "extension": ext}


def check_online(base: str, ds: str) -> None:
    """Hỏi thử S3 một yêu cầu nhỏ, chờ tối đa khoảng 30 giây. Ném OSError nếu không liên lạc được.

    Kiểm tra cả nội dung trả về: wifi bắt đăng nhập có thể trả trang HTML với mã 200 thay cho danh sách S3."""
    xml = _get(f"{base}?list-type=2&max-keys=1&prefix={urllib.parse.quote(ds + '/')}", retries=2, timeout=15)
    if b"<ListBucketResult" not in xml:
        raise ConnectionError("máy chủ trả về nội dung không phải danh sách S3 (wifi cần đăng nhập?)")


def crawl_or_skip(base: str, ds: str) -> dict | None:
    """Như crawl(), nhưng trả về None nếu mất mạng, để các bước sau của `make bigdata-all` vẫn chạy."""
    try:
        check_online(base, ds)
        return crawl(base, ds)
    except (OSError, http.client.HTTPException) as e:      # URLError, timeout, mất kết nối giữa chừng
        log.warning("BỎ QUA crawler BIDS: không liên lạc được %s (%s). Các bước sau không cần bước này; danh mục đã lưu "
                    "trong kết quả được giữ nguyên. Có mạng thì chạy lại bằng `make crawl`.", base, e)
        return None


def crawl(base: str, ds: str, n_threads: int = 16) -> dict:
    t0 = time.time()
    objs = list_objects(base, f"{ds}/")
    files = []
    for key, size in objs:
        rel = key[len(ds) + 1:]
        if not rel or rel.startswith(".datalad") or rel.endswith("/"):
            continue
        f = parse_bids_path(rel)
        f["size_bytes"] = size
        files.append(f)
    t_list = time.time() - t0

    def fetch_json(rel: str) -> dict:
        try:
            return json.loads(_get(f"{base}/{urllib.parse.quote(ds + '/' + rel)}").decode("utf-8", "replace"))
        except Exception as e:  # noqa: BLE001
            log.warning("Không đọc được %s: %s", rel, e)
            return {}

    # Gom file theo run (sub, task, run)
    runs: dict[tuple, dict] = {}
    for f in files:
        if not f["task"] or f["run"] is None or not f["subject"]:
            continue
        r = runs.setdefault((f["subject"], f["task"], f["run"]), {"subject": f["subject"], "task": f["task"], "run": f["run"]})
        if f["datatype"] == "func" and f["extension"] == ".nii.gz":
            r["fmri_path"], r["fmri_bytes"] = f["path"], f["size_bytes"]
        elif f["datatype"] == "func" and f["extension"] == ".json":
            r["_bold_json"] = f["path"]
        elif f["datatype"] == "eeg" and f["extension"] in (".eeg", ".edf", ".set"):
            r["eeg_path"], r["eeg_bytes"] = f["path"], f["size_bytes"]
        elif f["datatype"] == "eeg" and f["extension"] == ".json":
            r["_eeg_json"] = f["path"]
        elif f["datatype"] == "sourcedata" and f["extension"] == ".nii.gz" and "processed" in f["path"]:
            r["fmri_processed_path"], r["fmri_processed_bytes"] = f["path"], f["size_bytes"]

    sidecars = sorted({r[k] for r in runs.values() for k in ("_bold_json", "_eeg_json") if k in r})
    t1 = time.time()
    with ThreadPoolExecutor(n_threads) as ex:
        meta = dict(zip(sidecars, ex.map(fetch_json, sidecars)))
    # Sidecar cấp gốc (thừa kế BIDS): task-<x>_bold.json / task-<x>_eeg.json
    top = {f["path"]: fetch_json(f["path"]) for f in files if "/" not in f["path"] and f["extension"] == ".json"}
    for r in runs.values():
        inherit_b = top.get(f"task-{r['task']}_bold.json", {})
        inherit_e = top.get(f"task-{r['task']}_eeg.json", {})
        b = {**inherit_b, **meta.get(r.pop("_bold_json", ""), {})}
        e = {**inherit_e, **meta.get(r.pop("_eeg_json", ""), {})}
        r["repetition_time"] = b.get("RepetitionTime")
        r["task_name"] = b.get("TaskName") or e.get("TaskName")
        r["eeg_sampling_frequency"] = e.get("SamplingFrequency")
        r["eeg_channel_count"] = e.get("EEGChannelCount")
    t_meta = time.time() - t1

    desc = top.get("dataset_description.json", {})
    participants = ""
    if any(f["path"] == "participants.tsv" for f in files):
        participants = _get(f"{base}/{ds}/participants.tsv").decode("utf-8", "replace")
    summary = {
        "dataset": ds, "name": desc.get("Name"), "bids_version": desc.get("BIDSVersion"), "license": desc.get("License"),
        "n_files": len(files), "total_gb": round(sum(f["size_bytes"] for f in files) / 1e9, 2),
        "n_subjects": len({f["subject"] for f in files if f["subject"]}),
        "n_runs": len(runs), "n_participants_rows": max(0, len(participants.strip().splitlines()) - 1),
        "by_datatype_gb": {k: round(v / 1e9, 2) for k, v in sorted(_sum_by(files, "datatype").items())},
        "by_extension_count": dict(Counter(f["extension"] for f in files).most_common(10)),
        "has_dwi": any(f["datatype"] == "dwi" for f in files),
        "list_seconds": round(t_list, 1), "sidecar_seconds": round(t_meta, 1), "n_sidecars": len(sidecars),
    }
    return {"summary": summary, "files": files, "runs": list(runs.values())}


def _sum_by(files: list[dict], key: str) -> dict:
    out: dict[str, int] = {}
    for f in files:
        out[f[key] or "(gốc)"] = out.get(f[key] or "(gốc)", 0) + f["size_bytes"]
    return out


def save_cassandra(cfg: Config, ds: str, res: dict) -> float:
    from cassandra.concurrent import execute_concurrent_with_args

    from bsd.bigdata.cassandra_store import cql_session

    ks = cfg["bigdata"]["cassandra"]["keyspace"]
    s = cql_session(cfg)
    now = datetime.now(timezone.utc)
    t0 = time.time()
    ins_f = s.prepare(f"INSERT INTO {ks}.bids_files (dataset, subject, datatype, path, task, run, suffix, extension, size_bytes, crawled_at)"
                      " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    execute_concurrent_with_args(s, ins_f, [
        (ds, f["subject"] or "", f["datatype"] or "(gốc)", f["path"], f["task"], f["run"], f["suffix"], f["extension"],
         f["size_bytes"], now) for f in res["files"]], concurrency=64)
    cols = ["fmri_path", "fmri_processed_path", "eeg_path", "fmri_bytes", "fmri_processed_bytes", "eeg_bytes",
            "repetition_time", "eeg_sampling_frequency", "eeg_channel_count", "task_name"]
    ins_r = s.prepare(f"INSERT INTO {ks}.bids_runs (dataset, subject, task, run, {', '.join(cols)}) VALUES (?, ?, ?, ?, {', '.join('?' * len(cols))})")
    execute_concurrent_with_args(s, ins_r, [(ds, r["subject"], r["task"], r["run"], *[r.get(c) for c in cols])
                                            for r in res["runs"]], concurrency=64)
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bigdata.yaml")
    ap.add_argument("--datasets", nargs="*", help="mặc định: dataset.id trong config")
    ap.add_argument("--no-cassandra", action="store_true", help="chỉ crawl, không ghi Cassandra")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("py4j", "cassandra"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = Config.load(a.config)
    out = {}
    for ds in a.datasets or [cfg.dataset_id]:
        res = crawl_or_skip(cfg.s3_base, ds)
        if res is None:
            continue
        if not a.no_cassandra:
            res["summary"]["cassandra_write_seconds"] = round(save_cassandra(cfg, ds, res), 2)
        log.info("%s: %s", ds, res["summary"])
        out[ds] = res["summary"]
        import pandas as pd
        pd.DataFrame(res["runs"]).sort_values(["subject", "task", "run"]).to_csv(
            cfg.path("results") / f"bids_runs_{ds}.csv", index=False)
    if out:
        (cfg.path("results") / "bids_crawl.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
