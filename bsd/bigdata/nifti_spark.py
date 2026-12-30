"""PySpark + Apache Arrow + NiBabel: trích chuỗi thời gian theo vùng não từ ảnh fMRI 4D (NIfTI) trên HDFS.

    python -m bsd.bigdata.nifti_spark --config configs/bigdata.yaml [--mode arrow|binary] [--parallel 2]

Đây là phiên bản Spark của nhánh fMRI trong pipeline Dask (bsd.pipeline.process):

  HDFS /brain/nifti/*.nii.gz ──(binaryFile: chỉ lấy path, length)──► DataFrame danh sách file
        │ repartition(n_file)  → mỗi task Spark nhận 1 file
        ▼
  mapInPandas(roi_udf)   (trao đổi dữ liệu JVM ↔ Python bằng Arrow record batch)
        ├─ mode "arrow" : worker Python tự đọc file từ HDFS bằng pyarrow.fs.HadoopFileSystem (libhdfs)
        └─ mode "binary": Spark đọc nội dung file (cột ``content``) rồi chuyển sang Python qua Arrow
        ▼
  NiBabel giải mã NIfTI 4D (91×109×91×429) → nilearn NiftiLabelsMasker (atlas Schaefer 200 vùng,
  detrend, lọc 0,01–0,1 Hz, z-score) → 429 × 200 số thực
        ▼
  DataFrame dài (subject, task, run, volume, roi: array<float>) → Parquet trên HDFS (/brain/silver_spark)

Mỗi file ~0,7–1 GB nén, ~1,6 GB khi giải nén, ra 0,3 MB: giảm ~5.000 lần ngay tại worker nên dữ liệu
đi qua mạng/shuffle rất nhỏ. Kết quả được so với chuỗi ROI của pipeline Dask (data_snapshot/silver) để
kiểm chứng hai cách xử lý cho cùng đầu ra.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time

import numpy as np

from bsd.config import Config
from bsd.bigdata.session import get_spark, hdfs_uri, parse_conf

log = logging.getLogger("bsd.nifti_spark")
_NAME = re.compile(r"sub-(\d+)\s*_task-([a-z]+)_run-(\d+)", re.I)

OUT_SCHEMA = ("subject string, task string, run int, volume int, roi array<float>, "
              "n_volumes int, read_seconds double, process_seconds double, file_bytes long, worker string")


def _hdfs_fs(uri: str):
    """Kết nối HDFS từ worker Python bằng Arrow (cần CLASSPATH = `hadoop classpath --glob` và libhdfs)."""
    from pyarrow import fs as pafs

    m = re.match(r"hdfs://([^:/]+):(\d+)", uri)
    return pafs.HadoopFileSystem(m.group(1), int(m.group(2)))


def make_udf(atlas_file: str, tr: float, high_pass: float, low_pass: float, mode: str):
    def roi_udf(batches):
        import gzip
        import socket

        import nibabel as nib
        import pandas as pd
        from nilearn.maskers import NiftiLabelsMasker
        from pyspark import SparkFiles

        labels_img = SparkFiles.get(os.path.basename(atlas_file))
        for pdf in batches:
            for _, row in pdf.iterrows():
                t0 = time.time()
                path = row["path"]
                if mode == "binary":
                    raw = bytes(row["content"])
                elif path.startswith("hdfs://"):
                    hdfs = _hdfs_fs(path)
                    with hdfs.open_input_stream(re.sub(r"^hdfs://[^/]+", "", path)) as f:
                        raw = f.read()
                else:
                    with open(path.replace("file:", ""), "rb") as f:
                        raw = f.read()
                img = nib.Nifti1Image.from_bytes(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
                del raw
                t1 = time.time()
                masker = NiftiLabelsMasker(labels_img=labels_img, standardize="zscore_sample", detrend=True,
                                           high_pass=high_pass, low_pass=low_pass, t_r=tr,
                                           resampling_target="labels", verbose=0)
                ts = masker.fit_transform(img).astype(np.float32)
                del img
                m = _NAME.search(os.path.basename(path))
                n = ts.shape[0]
                yield pd.DataFrame({
                    "subject": m.group(1).zfill(2), "task": m.group(2).lower(), "run": int(m.group(3)),
                    "volume": np.arange(n, dtype=np.int32), "roi": list(ts),
                    "n_volumes": n, "read_seconds": t1 - t0, "process_seconds": time.time() - t1,
                    "file_bytes": int(row["length"]), "worker": f"{socket.gethostname()}:{os.getpid()}"})
    return roi_udf


def count_nifti(spark, src: str) -> int:
    """Số file .nii.gz trong thư mục ``src`` (0 nếu thư mục không tồn tại)."""
    p = spark._jvm.org.apache.hadoop.fs.Path(src + "/*.nii.gz")
    found = p.getFileSystem(spark._jsc.hadoopConfiguration()).globStatus(p)
    return 0 if found is None else len(found)


def run(cfg: Config, mode: str = "arrow", parallel: int = 2, extra_conf: dict | None = None,
        compare: bool = True) -> dict | None:
    """Trả về None (và không ghi kết quả) nếu chưa có file NIfTI nào: bước này là tùy chọn."""
    from pyspark.sql import functions as F

    from bsd.preprocessing.fmri import load_atlas

    fc = cfg["fmri"]
    atlas = load_atlas(fc["n_rois"], fc["yeo_networks"], str(cfg.root / "data" / "atlas"))
    # 1 file NIfTI (~1 GB) / Arrow record batch; KHÔNG đặt giá trị này toàn cục (làm chậm toPandas, xem tuning)
    conf = {"spark.sql.execution.arrow.maxRecordsPerBatch": "1", **(extra_conf or {})}
    spark = get_spark(cfg, f"nifti-roi-{mode}", conf, master=f"local[{parallel}]")
    spark.sparkContext.addFile(atlas.maps)          # phân phối file atlas tới mọi executor
    src = hdfs_uri(cfg, "nifti")
    if count_nifti(spark, src) == 0:
        log.warning("BỎ QUA bước NIfTI: không có file .nii.gz trong %s. Muốn chạy bước này: `make nifti-download` "
                    "(tải 3,4 GB) rồi `make hdfs-put`.", src)
        spark.stop()
        return None
    t0 = time.time()
    files = spark.read.format("binaryFile").option("pathGlobFilter", "*.nii.gz").load(src)
    files = files.select("path", "length", *(["content"] if mode == "binary" else []))
    n_files = files.count()
    files = files.repartition(n_files)                # 1 file / task
    roi = files.mapInPandas(make_udf(atlas.maps, fc["tr"], fc["high_pass"], fc["low_pass"], mode), OUT_SCHEMA)
    out_path = hdfs_uri(cfg, "silver_spark", "roi_timeseries")
    (roi.write.mode("overwrite").partitionBy("subject").parquet(out_path))
    wall = time.time() - t0

    res_df = spark.read.parquet(out_path)
    res_df = res_df.withColumn("subject", F.lpad(F.col("subject").cast("string"), 2, "0"))
    per_file = (res_df.groupBy("subject", "task", "run").agg(
        F.first("n_volumes").alias("n_volumes"), F.first("file_bytes").alias("file_bytes"),
        F.first("read_seconds").alias("read_seconds"), F.first("process_seconds").alias("process_seconds"),
        F.first("worker").alias("worker"), F.size(F.first("roi")).alias("n_rois"))
        .orderBy("subject", "task", "run").toPandas())
    out = {"mode": mode, "parallel_tasks": parallel, "n_files": int(n_files),
           "input_gb": round(float(per_file["file_bytes"].sum()) / 1e9, 2), "wall_seconds": round(wall, 1),
           "output_path": out_path, "per_file": per_file.round(2).to_dict("records")}

    if compare:   # So với chuỗi ROI của pipeline Dask (cùng atlas, cùng tham số lọc)
        pdf = res_df.toPandas()
        cmp = []
        for (s, t, r), g in pdf.groupby(["subject", "task", "run"]):
            p = cfg.path("silver") / f"sub-{s}" / f"sub-{s}_task-{t}_run-{r}_roi-timeseries.parquet"
            if not p.exists():
                continue
            import pandas as pd
            ref = pd.read_parquet(p).to_numpy(np.float32)
            mine = np.stack(g.sort_values("volume")["roi"].to_numpy()).astype(np.float32)
            if ref.shape != mine.shape:
                cmp.append({"run": f"sub-{s} {t} {r}", "shape_spark": mine.shape, "shape_dask": ref.shape})
                continue
            cmp.append({"run": f"sub-{s} {t} {r}", "max_abs_diff": float(np.abs(ref - mine).max()),
                        "corr": float(np.corrcoef(ref.ravel(), mine.ravel())[0, 1])})
        out["compare_with_dask"] = cmp
    log.info("%s", json.dumps(out, indent=1, ensure_ascii=False, default=str))
    tag = "" if compare else f"_p{parallel}"
    (cfg.path("results") / f"nifti_spark_{mode}{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    spark.stop()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bigdata.yaml")
    ap.add_argument("--mode", choices=["arrow", "binary"], default="arrow")
    ap.add_argument("--parallel", type=int, default=2, help="số task song song (mỗi task cần ~4 GB RAM)")
    ap.add_argument("--conf", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("py4j", "cassandra"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run(Config.load(a.config), a.mode, a.parallel, parse_conf(a.conf))


if __name__ == "__main__":
    main()
