"""Điều phối pipeline ETL bằng Dask distributed.

    python -m bsd.pipeline.run --config configs/pilot.yaml [--subjects 01 19] [--workers 4]

Luồng: (1) tải dữ liệu từng người từ S3 bằng luồng I/O, (2) gửi mỗi run thành một task Dask,
(3) khi mọi run của một người xong thì xóa dữ liệu thô (nếu keep_raw=false) để xử lý cuốn chiếu,
(4) ghi số liệu thời gian/dung lượng ra results/pipeline_metrics.parquet.

Đổi ``compute.scheduler`` thành địa chỉ ``tcp://...`` để chạy trên cụm nhiều máy (docker-compose).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from dask.distributed import Client, LocalCluster, as_completed

from bsd.config import Config
from bsd.ingest.s3 import build_manifest, download_subject, list_objects
from bsd.pipeline.process import process_run

log = logging.getLogger("bsd.pipeline")


def all_subjects(cfg: Config) -> list[str]:
    keys = list_objects(cfg.s3_base, f"{cfg.dataset_id}/sourcedata/")
    subs = sorted({k.split("/")[-1][4:6] for k, _ in keys if k.endswith("-sleep-stage.tsv")})
    return subs


def make_client(cfg: Config, n_workers: int | None) -> Client:
    c = cfg["compute"]
    if c["scheduler"] != "local":
        return Client(c["scheduler"])
    cluster = LocalCluster(n_workers=n_workers or c["n_workers"], threads_per_worker=c["threads_per_worker"],
                           memory_limit=c["memory_limit"], processes=True, dashboard_address=":8787")
    return Client(cluster)


def run(cfg: Config, subjects: list[str] | None = None, n_workers: int | None = None,
        skip_download: bool = False, resume: bool = False, max_buffered: int = 3) -> pd.DataFrame:
    d = cfg["dataset"]
    subjects = subjects or (all_subjects(cfg) if d["subjects"] == "all" else d["subjects"])
    bronze, silver, gold = cfg.path("bronze"), cfg.path("silver"), cfg.path("gold")
    atlas_dir = str(cfg.root / "data" / "atlas")
    # Tải atlas một lần ở tiến trình chính để các worker không tải trùng.
    from bsd.preprocessing.fmri import load_atlas
    load_atlas(cfg["fmri"]["n_rois"], cfg["fmri"]["yeo_networks"], atlas_dir)

    client = make_client(cfg, n_workers)
    log.info("Dask dashboard: %s | workers: %d", client.dashboard_link, len(client.scheduler_info()["workers"]))
    t0 = time.time()
    pending: dict[str, int] = defaultdict(int)
    metrics = []

    def ingest(s: str):
        m = build_manifest(cfg.s3_base, cfg.dataset_id, s, d["tasks"], d["fmri_source"], d.get("max_sleep_runs"))
        if resume:  # bỏ qua run đã có trong Gold (chạy lại sau sự cố)
            m.runs = [r for r in m.runs
                      if not (gold / "features" / f"subject={s}" / f"sub-{s}_{r.name}.parquet").exists()]
        if m.runs and not skip_download:
            download_subject(cfg.s3_base, m, bronze)
        return m

    def remove_raw(s: str) -> None:
        if cfg["paths"]["keep_raw"]:
            return
        for sub in (bronze / cfg.dataset_id / f"sub-{s}",
                    bronze / cfg.dataset_id / "sourcedata" / "fMRI_processed_file_1" / f"sub-{s}"):
            shutil.rmtree(sub, ignore_errors=True)
        log.info("sub-%s: đã xóa dữ liệu thô", s)

    def handle(fut) -> None:
        try:
            st = fut.result()
        except Exception as e:  # noqa: BLE001
            log.error("Task %s lỗi: %s", fut.key, e)
            st = {"subject": fut.key.split("-")[1], "status": f"error: {e}"}
        metrics.append(st)
        s = st["subject"]
        pending[s] -= 1
        log.info("xong %s (%s) %.0fs", fut.key, st.get("status"), st.get("t_total", 0))
        if pending[s] == 0:
            remove_raw(s)

    # Tải tuần tự từng người (I/O) trong khi các worker Dask xử lý người trước đó (CPU).
    # Áp lực ngược (backpressure): chỉ tải người tiếp theo khi số người còn dữ liệu thô
    # trên đĩa < max_buffered, tránh đầy đĩa khi tải nhanh hơn xử lý.
    ac = as_completed()
    for s in subjects:
        while sum(v > 0 for v in pending.values()) >= max_buffered:
            handle(next(ac))
        m = ingest(s)
        if not m.runs:
            log.info("sub-%s: không còn run cần xử lý", s)
            remove_raw(s)
            continue
        for r in m.runs:
            files = {"labels": bronze / m.labels_key, "vhdr": bronze / r.eeg[".vhdr"],
                     "eeg": bronze / r.eeg[".eeg"], "vmrk": bronze / r.eeg[".vmrk"], "fmri": bronze / r.fmri}
            files = {k: str(v) for k, v in files.items()}
            fut = client.submit(process_run, m.subject, r.task, r.run, files, cfg.raw,
                                str(silver), str(gold), atlas_dir, key=f"run-{m.subject}-{r.name}",
                                retries=1)
            ac.add(fut)
            pending[m.subject] += 1
        log.info("sub-%s: đã gửi %d task", m.subject, len(m.runs))
    for fut in ac:
        handle(fut)

    wall = time.time() - t0
    n_workers_used = len(client.scheduler_info()["workers"])
    client.close()
    df = pd.DataFrame(metrics)
    df["wall_time_total"] = wall
    df["n_workers"] = n_workers_used
    out = cfg.path("results") / "pipeline_metrics.parquet"
    if out.exists():
        df = pd.concat([pd.read_parquet(out), df], ignore_index=True)
    df.to_parquet(out, index=False)
    log.info("Hoàn tất %d run trong %.0f s với %d worker", len(metrics), wall, n_workers_used)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-keep-raw", action="store_true", help="xóa dữ liệu thô sau khi xử lý từng người")
    ap.add_argument("--resume", action="store_true", help="bỏ qua run đã có trong Gold")
    ap.add_argument("--max-buffered", type=int, default=3, help="số người tối đa có dữ liệu thô trên đĩa")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = Config.load(a.config)
    if a.no_keep_raw:
        cfg.raw["paths"]["keep_raw"] = False
    run(cfg, a.subjects, a.workers, a.skip_download, a.resume, a.max_buffered)


if __name__ == "__main__":
    main()
