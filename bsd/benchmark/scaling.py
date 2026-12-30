"""Đo khả năng mở rộng của pipeline (strong scaling) theo số worker Dask.

    python -m bsd.benchmark.scaling --config configs/pilot.yaml --workers 1 2 3 4

Giữ cố định khối lượng công việc (mọi run đã tải trong bronze), tăng số worker và đo thời gian.
Speedup S(n) = T(1)/T(n); hiệu suất E(n) = S(n)/n. Kết quả ghi ra results/scaling.csv.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
from dask.distributed import Client, LocalCluster, wait

from bsd.config import Config
from bsd.pipeline.run import all_subjects
from bsd.ingest.s3 import build_manifest
from bsd.pipeline.process import process_run
from bsd.preprocessing.fmri import load_atlas

log = logging.getLogger("bsd.scaling")


def run(cfg: Config, workers: list[int], memory_limit: str, max_runs: int | None = None) -> pd.DataFrame:
    d = cfg["dataset"]
    bronze, silver, gold = cfg.path("bronze"), cfg.path("silver"), cfg.path("gold")
    atlas_dir = str(cfg.root / "data" / "atlas")
    load_atlas(cfg["fmri"]["n_rois"], cfg["fmri"]["yeo_networks"], atlas_dir)
    jobs = []
    for s in (all_subjects(cfg) if d["subjects"] == "all" else d["subjects"]):
        m = build_manifest(cfg.s3_base, cfg.dataset_id, s, d["tasks"], d["fmri_source"], d.get("max_sleep_runs"))
        for r in m.runs:
            files = {"labels": bronze / m.labels_key, "vhdr": bronze / r.eeg[".vhdr"],
                     "eeg": bronze / r.eeg[".eeg"], "vmrk": bronze / r.eeg[".vmrk"], "fmri": bronze / r.fmri}
            if all(p.exists() for p in files.values()):
                jobs.append((m.subject, r.task, r.run, {k: str(v) for k, v in files.items()}))
    jobs = jobs[:max_runs] if max_runs else jobs
    gb = sum(Path(j[3]["eeg"]).stat().st_size + Path(j[3]["fmri"]).stat().st_size for j in jobs) / 1e9
    log.info("Benchmark trên %d run, %.1f GB dữ liệu thô", len(jobs), gb)

    rows = []
    for n in workers:
        with LocalCluster(n_workers=n, threads_per_worker=1, memory_limit=memory_limit,
                          processes=True, dashboard_address=None) as cl, Client(cl) as c:
            t = time.time()
            futs = [c.submit(process_run, *j, cfg.raw, str(silver), str(gold), atlas_dir,
                             key=f"bench{n}-{j[0]}-{j[1]}-{j[2]}", pure=False) for j in jobs]
            wait(futs)
            stats = [f.result() for f in futs]
            wall = time.time() - t
        cpu = sum(s.get("t_total", 0) for s in stats)
        rows.append({"n_workers": n, "n_runs": len(jobs), "raw_gb": gb, "wall_seconds": wall,
                     "sum_task_seconds": cpu, "throughput_gb_per_min": gb / wall * 60})
        log.info("%d worker: %.0f s (%.2f GB/phút)", n, wall, rows[-1]["throughput_gb_per_min"])
    df = pd.DataFrame(rows)
    df["speedup"] = df.wall_seconds.iloc[0] / df.wall_seconds * df.n_workers.iloc[0]
    df["efficiency"] = df.speedup / df.n_workers
    df.to_csv(cfg.path("results") / "scaling.csv", index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--memory-limit", default="4.5GB")
    ap.add_argument("--max-runs", type=int, help="giới hạn số run để benchmark nhanh hơn")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    print(run(Config.load(a.config), a.workers, a.memory_limit, a.max_runs).to_string())


if __name__ == "__main__":
    main()
