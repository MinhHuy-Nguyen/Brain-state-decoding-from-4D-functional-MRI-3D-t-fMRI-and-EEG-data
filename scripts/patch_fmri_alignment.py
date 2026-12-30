"""Áp kiểm tra căn thời gian fMRI (bsd.pipeline.process) cho dữ liệu Silver/Gold đã xử lý trước khi
có kiểm tra này, KHÔNG cần tải lại dữ liệu thô.

    python scripts/patch_fmri_alignment.py --config configs/full32.yaml

Với mỗi run trong Silver: tải file .vmrk (~33 KB) từ S3 của OpenNeuro, đếm số marker R128 (số volume
thật của lần quét), so với số volume của chuỗi ROI fMRI. Nếu khác nhau thì đặt mọi cột fmri_* của run
đó trong Gold thành NaN và ghi kết quả kiểm tra vào file QC. Chạy lại nhiều lần không sao.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bsd.config import Config  # noqa: E402
from bsd.ingest.s3 import build_manifest, download_key  # noqa: E402
from bsd.preprocessing.eeg import count_vmrk_volumes  # noqa: E402

log = logging.getLogger("patch_fmri_alignment")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full32.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = Config.load(a.config)
    d = cfg["dataset"]
    silver, gold = cfg.path("silver"), cfg.path("gold")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sdir in sorted(silver.glob("sub-*")):
            s = sdir.name[4:]
            m = build_manifest(cfg.s3_base, cfg.dataset_id, s, d["tasks"], d["fmri_source"], None)
            vmrk_keys = {r.name: r.eeg.get(".vmrk") for r in m.runs}
            for roi in sorted(sdir.glob("*_roi-timeseries.parquet")):
                name = roi.name.replace("_roi-timeseries.parquet", "")        # sub-XX_task-T_run-N
                run_name = name.split("_", 1)[1]
                n_fmri = pq.ParquetFile(roi).metadata.num_rows
                vmrk = download_key(cfg.s3_base, vmrk_keys[run_name], Path(tmp))
                n_scan = count_vmrk_volumes(vmrk)
                qc_path = sdir / f"{name}_qc.json"
                qc = json.loads(qc_path.read_text())
                aligned = n_fmri == n_scan
                qc.update(n_volumes_scan=n_scan, n_volumes_fmri=n_fmri, fmri_aligned=aligned,
                          eeg_truncated=bool(qc.get("n_volumes", n_scan) < n_scan))
                qc_path.write_text(json.dumps(qc, indent=1))
                gpath = gold / "features" / f"subject={s}" / f"{name}.parquet"
                if not aligned and gpath.exists():
                    g = pd.read_parquet(gpath)
                    fcols = [c for c in g.columns if c.startswith("fmri_")]
                    g[fcols] = np.nan
                    g[fcols] = g[fcols].astype("float32")
                    g.to_parquet(gpath, index=False)
                rows.append({"run": name, "n_volumes_scan": n_scan, "n_volumes_fmri": n_fmri,
                             "n_volumes_in_eeg": qc.get("n_volumes"), "fmri_aligned": aligned})
                if not aligned or qc["eeg_truncated"]:
                    log.warning("%s: R128 trong .vmrk=%d, trong dữ liệu EEG=%s, volume fMRI=%d%s", name, n_scan,
                                qc.get("n_volumes"), n_fmri, "" if aligned else " -> fMRI đặt NaN")
    df = pd.DataFrame(rows)
    df.to_csv(cfg.path("results") / "alignment_check.csv", index=False)
    log.info("%d run, %d run fMRI lệch thời gian", len(df), int((~df.fmri_aligned).sum()))


if __name__ == "__main__":
    main()
