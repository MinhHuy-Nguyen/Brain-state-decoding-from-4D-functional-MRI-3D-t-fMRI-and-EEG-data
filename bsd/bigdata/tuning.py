"""Đo ảnh hưởng của các tham số cấu hình Spark / Spark Cassandra Connector / Structured Streaming.

    python -m bsd.bigdata.tuning --config configs/bigdata.yaml [--only cassandra_write arrow ...]

Thí nghiệm (mỗi cấu hình chạy ``--repeat`` lần, lấy trung vị):
  cassandra_write  ghi ~1 triệu cạnh đồ thị vào Cassandra, đổi
                   spark.cassandra.output.concurrent.writes (1/2/4/8/16) và batch.grouping.key / batch.size.rows
  cassandra_read   quét toàn bảng epoch_features, đổi spark.cassandra.input.split.sizeInMB (1/4/16/64)
  arrow            toPandas() bảng Gold 3.855 × 815 không Arrow / có Arrow với maxRecordsPerBatch 1, 100, 10000
  shuffle          groupBy trên Gold, đổi spark.sql.shuffle.partitions (4/8/32/200)
  nifti            trích ROI từ 4 file NIfTI (3,4 GB) với 1 và 2 task song song
  stream_trigger   độ trễ Structured Streaming với trigger 1 s / 2 s / 5 s (1 người, ~130 epoch)
Kết quả: results/bigdata/tuning.csv
"""
from __future__ import annotations

import argparse
import copy
import logging
import time

import pandas as pd

from bsd.config import Config
from bsd.bigdata.session import get_spark, hdfs_uri

log = logging.getLogger("bsd.tuning")
ROWS: list[dict] = []


def _rec(exp: str, param: str, value, seconds: float, **kw) -> None:
    r = {"experiment": exp, "param": param, "value": str(value), "seconds": round(seconds, 3), **kw}
    ROWS.append(r)
    log.info("%s", r)


def _median_time(fn, repeat: int) -> tuple[float, object]:
    ts, out = [], None
    for _ in range(repeat):
        t = time.time()
        out = fn()
        ts.append(time.time() - t)
    return sorted(ts)[len(ts) // 2], out


def cassandra_write(spark, cfg: Config, repeat: int) -> None:
    from pyspark.sql import functions as F

    from bsd.bigdata.cassandra_store import cql_session

    ks = cfg["bigdata"]["cassandra"]["keyspace"]
    s = cql_session(cfg)
    s.execute(f"CREATE TABLE IF NOT EXISTS {ks}.fc_edges_bench (subject text, task text, run int, epoch int, "
              f"src int, dst int, weight float, PRIMARY KEY ((subject, task, run, epoch), src, dst))")
    fc = spark.read.parquet(hdfs_uri(cfg, "graph", "epoch_fc"))
    edges = (fc.filter(F.col("subject") <= "10")
             .select("subject", "task", "run", "epoch", F.explode(F.arrays_zip("top_src", "top_dst", "top_w")).alias("e"))
             .select("subject", "task", "run", "epoch", F.col("e.top_src").alias("src"), F.col("e.top_dst").alias("dst"),
                     F.col("e.top_w").alias("weight")).repartition(4).cache())
    n = edges.count()
    grid = [{"spark.cassandra.output.concurrent.writes": c} for c in (1, 2, 4, 8, 16)]
    grid += [{"spark.cassandra.output.concurrent.writes": 8, "spark.cassandra.output.batch.grouping.key": "none"},
             {"spark.cassandra.output.concurrent.writes": 8, "spark.cassandra.output.batch.size.rows": "1"},
             {"spark.cassandra.output.concurrent.writes": 8, "spark.cassandra.output.consistency.level": "ALL"}]
    for opts in grid:
        def w():
            s.execute(f"TRUNCATE {ks}.fc_edges_bench", timeout=120)
            t = time.time()
            (edges.write.format("org.apache.spark.sql.cassandra").options(keyspace=ks, table="fc_edges_bench")
             .options(**{k: str(v) for k, v in opts.items()}).mode("append").save())
            return time.time() - t
        times = sorted(w() for _ in range(repeat))
        sec = times[len(times) // 2]
        _rec("cassandra_write", ", ".join(f"{k.split('.')[-1]}={v}" for k, v in opts.items()), "", sec,
             rows=n, rows_per_second=round(n / sec))
    s.execute(f"DROP TABLE IF EXISTS {ks}.fc_edges_bench", timeout=120)
    edges.unpersist()


def cassandra_read(spark, cfg: Config, repeat: int) -> None:
    for mb in (1, 4, 16, 64):
        def r():
            df = (spark.read.format("org.apache.spark.sql.cassandra")
                  .options(keyspace=cfg["bigdata"]["cassandra"]["keyspace"], table="epoch_features")
                  .option("spark.cassandra.input.split.sizeInMB", str(mb)).load())
            return df.rdd.getNumPartitions(), df.select("subject", "label").groupBy("label").count().collect()
        sec, (parts, _) = _median_time(r, repeat)
        _rec("cassandra_read", "input.split.sizeInMB", mb, sec, spark_partitions=parts)


def arrow(spark, cfg: Config, repeat: int) -> None:
    gold = spark.read.parquet(hdfs_uri(cfg, "gold", "features")).cache()
    gold.count()
    for on, batch in (("false", None), ("true", 1), ("true", 100), ("true", 10000)):
        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", on)
        if batch:
            spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", str(batch))
        sec, pdf = _median_time(lambda: gold.toPandas(), repeat)
        _rec("arrow", "arrow.pyspark.enabled / maxRecordsPerBatch", f"{on} / {batch or '-'}", sec,
             shape=f"{pdf.shape[0]}x{pdf.shape[1]}")
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
    gold.unpersist()


def shuffle(spark, cfg: Config, repeat: int) -> None:
    from pyspark.sql import functions as F

    gold = spark.read.parquet(hdfs_uri(cfg, "gold", "features"))
    feats = [c for c in gold.columns if c.startswith("eeg_")][:100]
    gold = gold.cache()
    gold.count()
    for p in (4, 8, 32, 200):
        spark.conf.set("spark.sql.shuffle.partitions", str(p))
        spark.conf.set("spark.sql.adaptive.enabled", "false")     # tắt AQE để thấy rõ ảnh hưởng
        sec, _ = _median_time(lambda: gold.groupBy("subject", "task", "run", "label")
                              .agg(*[F.avg(c) for c in feats]).collect(), repeat)
        _rec("shuffle", "sql.shuffle.partitions (AQE off)", p, sec)
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.set("spark.sql.shuffle.partitions", str(cfg["bigdata"]["spark"]["conf"]["spark.sql.shuffle.partitions"]))
    gold.unpersist()


def nifti(cfg: Config) -> None:
    from bsd.bigdata import nifti_spark

    for par in (1, 2):
        out = nifti_spark.run(cfg, "arrow", par, compare=False)
        if out is None:          # chưa tải NIfTI: giữ số đo cũ trong tuning.csv
            return
        _rec("nifti", "parallel tasks", par, out["wall_seconds"], input_gb=out["input_gb"])


def stream_trigger(cfg: Config) -> None:
    from bsd.bigdata import streaming

    for trig in (1, 2, 5):
        c = copy.deepcopy(cfg)
        c.raw["bigdata"]["stream"].update({"trigger_seconds": trig, "holdout_subjects": ["33"]})
        out = streaming.run(c, reuse_model=True, tag=f"_trigger{trig}")
        _rec("stream_trigger", "trigger seconds", trig, out["wall_seconds"], latency_p50_ms=out["latency_ms_p50"],
             latency_p95_ms=out["latency_ms_p95"], microbatches=out["n_microbatches"],
             mean_batch_rows=out["mean_batch_rows"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bigdata.yaml")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=["cassandra_write", "cassandra_read", "arrow", "shuffle",
                                                  "nifti", "stream_trigger"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("py4j", "cassandra"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = Config.load(a.config)
    out_csv = cfg.path("results") / "tuning.csv"
    old = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    batch = [e for e in ("cassandra_write", "cassandra_read", "arrow", "shuffle") if e in a.only]
    if batch:
        spark = get_spark(cfg, "tuning")
        for e in batch:
            globals()[e](spark, cfg, a.repeat)
        spark.stop()
    if "nifti" in a.only:
        nifti(cfg)
    if "stream_trigger" in a.only:
        stream_trigger(cfg)
    if not ROWS:
        log.info("Không có số đo mới, giữ nguyên %s", out_csv)
        return
    new = pd.DataFrame(ROWS)
    if not old.empty:
        old = old[~old["experiment"].isin(new["experiment"].unique())]
    pd.concat([old, new]).to_csv(out_csv, index=False)
    log.info("Đã ghi %s", out_csv)


if __name__ == "__main__":
    main()
