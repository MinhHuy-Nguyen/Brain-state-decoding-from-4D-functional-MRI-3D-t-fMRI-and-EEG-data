"""Tầng lưu trữ NoSQL Apache Cassandra: tạo lược đồ, nạp Gold từ HDFS bằng Spark, truy vấn mẫu.

    python -m bsd.bigdata.cassandra_store --config configs/bigdata.yaml init    # tạo keyspace/bảng
    python -m bsd.bigdata.cassandra_store --config configs/bigdata.yaml load    # Gold (HDFS) -> Cassandra
    python -m bsd.bigdata.cassandra_store --config configs/bigdata.yaml query   # truy vấn minh họa

Bước ``load`` là một job Spark: đọc Parquet Gold trên HDFS (phân vùng theo người), gom đặc trưng
thành hai cột ``list<float>`` (EEG, fMRI) rồi ghi song song vào Cassandra qua Spark Cassandra
Connector; mỗi partition Spark mở kết nối riêng và ghi theo lô (batch) nhóm theo partition key.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from bsd.config import Config
from bsd.bigdata.session import cassandra_table, get_spark, hdfs_uri, parse_conf, write_cassandra

log = logging.getLogger("bsd.cassandra")
SCHEMA = Path(__file__).with_name("schema.cql")


def cql_session(cfg: Config, keyspace: str | None = None):
    """Phiên CQL bằng DataStax Python driver (dùng cho DDL và truy vấn điểm có độ trễ thấp)."""
    from cassandra.cluster import Cluster

    from bsd.bigdata.session import bigdata_cfg

    cas = bigdata_cfg(cfg)["cassandra"]
    cluster = Cluster([str(cas["host"])], port=int(cas["port"]), protocol_version=5)
    return cluster.connect(keyspace)


def schema_statements(cfg: Config) -> list[str]:
    cas = cfg["bigdata"]["cassandra"]
    text = SCHEMA.read_text(encoding="utf-8").replace("{RF}", str(cas.get("replication_factor", 1)))
    text = text.replace("brain.", f"{cas['keyspace']}.").replace("EXISTS brain", f"EXISTS {cas['keyspace']}")
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def init(cfg: Config, drop: bool = False) -> None:
    s = cql_session(cfg)
    ks = cfg["bigdata"]["cassandra"]["keyspace"]
    if drop:
        s.execute(f"DROP KEYSPACE IF EXISTS {ks}", timeout=120)
    for st in schema_statements(cfg):
        s.execute(st, timeout=120)
    tables = [r.table_name for r in s.execute(
        "SELECT table_name FROM system_schema.tables WHERE keyspace_name=%s", [ks])]
    log.info("Keyspace %s: %d bảng %s", ks, len(tables), sorted(tables))


def load_gold(cfg: Config, extra_conf: dict[str, str] | None = None) -> dict:
    from pyspark.sql import functions as F

    spark = get_spark(cfg, "gold-to-cassandra", extra_conf)
    t0 = time.time()
    df = spark.read.parquet(hdfs_uri(cfg, "gold", "features"))
    df = df.withColumn("subject", F.lpad(F.col("subject").cast("string"), 2, "0"))
    eeg = sorted([c for c in df.columns if c.startswith("eeg_")], key=df.columns.index)
    fmri = sorted([c for c in df.columns if c.startswith("fmri_")], key=df.columns.index)
    epochs = df.select(
        "subject", "task", F.col("run").cast("int").alias("run"), F.col("epoch").cast("int").alias("epoch"),
        F.col("stage_raw").cast("string").alias("stage_raw"), F.col("label").cast("int").alias("label"),
        # CQL không cho phần tử null trong collection -> giá trị thiếu ghi thành NaN
        F.array(*[F.coalesce(F.col(c).cast("float"), F.lit(float("nan")).cast("float")) for c in eeg]).alias("eeg"),
        F.array(*[F.coalesce(F.col(c).cast("float"), F.lit(float("nan")).cast("float")) for c in fmri]).alias("fmri"),
    ).cache()
    n = epochs.count()
    t_read = time.time() - t0

    t1 = time.time()
    write_cassandra(epochs, cfg, "epoch_features")
    t_feat = time.time() - t1
    t2 = time.time()
    write_cassandra(epochs.filter(F.col("label").isNotNull()).select(
        "label", "subject", "task", "run", "epoch", "eeg"), cfg, "epochs_by_stage")
    t_stage = time.time() - t2
    cat = spark.createDataFrame([("eeg", i, c) for i, c in enumerate(eeg)] + [("fmri", i, c) for i, c in enumerate(fmri)],
                                "modality string, position int, name string")
    write_cassandra(cat, cfg, "feature_catalog")
    out = {"epochs": n, "eeg_features": len(eeg), "fmri_features": len(fmri),
           "spark_partitions": epochs.rdd.getNumPartitions(),
           "read_hdfs_seconds": round(t_read, 2), "write_epoch_features_seconds": round(t_feat, 2),
           "write_epochs_by_stage_seconds": round(t_stage, 2),
           "rows_per_second_epoch_features": round(n / t_feat, 1)}
    log.info("Nạp Cassandra: %s", out)
    res = cfg.path("results")
    (res / "cassandra_load.json").write_text(json.dumps(out, indent=1))
    spark.stop()
    return out


def query_demo(cfg: Config) -> dict:
    """Các truy vấn minh họa: CQL trực tiếp (driver) và Spark SQL trên bảng Cassandra."""
    from pyspark.sql import functions as F

    ks = cfg["bigdata"]["cassandra"]["keyspace"]
    s = cql_session(cfg, ks)
    out: dict = {}
    t = time.time()
    rows = list(s.execute("SELECT task, run, epoch, stage_raw, label FROM epoch_features "
                          "WHERE subject='04' AND task='sleep' AND run=1"))
    out["Q3 1 run của sub-04 (CQL, partition key)"] = {"rows": len(rows), "ms": round(1000 * (time.time() - t), 1),
                                                       "hypnogram": "".join(str(r.label) if r.label is not None else "." for r in rows)}
    t = time.time()
    rows = list(s.execute("SELECT epoch FROM epochs_by_stage WHERE label=1 AND subject='04'"))
    out["Q4 epoch N1 của sub-04 (CQL)"] = {"rows": len(rows), "ms": round(1000 * (time.time() - t), 1)}
    names = [r.name for r in s.execute("SELECT name FROM feature_catalog WHERE modality='eeg'")]
    out["feature_catalog eeg"] = len(names)

    spark = get_spark(cfg, "cassandra-query")
    ef = cassandra_table(spark, cfg, "epoch_features")
    t = time.time()
    # Predicate pushdown: điều kiện trên partition key được đẩy xuống Cassandra
    one = ef.filter((F.col("subject") == "04") & (F.col("task") == "sleep"))
    plan = one._jdf.queryExecution().executedPlan().toString()
    pushed = [ln.strip() for ln in plan.splitlines() if "Cassandra Filters" in ln]
    out["Spark pushdown"] = {"rows": one.count(), "pushed": pushed,
                             "ms": round(1000 * (time.time() - t), 1)}
    t = time.time()
    dist = (ef.filter(F.col("label").isNotNull()).groupBy("subject").pivot("label", [0, 1, 2]).count()
            .orderBy("subject").toPandas())
    out["Spark toàn bảng: phân bố nhãn theo người"] = {"subjects": len(dist), "ms": round(1000 * (time.time() - t), 1)}
    # Giải nén list<float> thành cột có tên để phân tích (ví dụ tỷ lệ delta trung bình theo giai đoạn)
    idx = names.index("eeg_C3_rel_delta") if "eeg_C3_rel_delta" in names else 0
    by_stage = (ef.filter(F.col("label").isNotNull())
                .groupBy("label").agg(F.avg(F.col("eeg")[idx]).alias(names[idx]), F.count("*").alias("n"))
                .orderBy("label").toPandas())
    out["Spark: trung bình " + names[idx] + " theo giai đoạn"] = by_stage.round(4).to_dict("records")
    spark.stop()
    for k, v in out.items():
        log.info("%s: %s", k, v)
    (cfg.path("results") / "cassandra_queries.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "load", "query"])
    ap.add_argument("--config", default="configs/bigdata.yaml")
    ap.add_argument("--drop", action="store_true", help="init: xóa keyspace cũ trước")
    ap.add_argument("--conf", nargs="*", help="tham số Spark, ví dụ spark.cassandra.output.concurrent.writes=16")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("py4j", "cassandra"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = Config.load(a.config)
    if a.command == "init":
        init(cfg, a.drop)
    elif a.command == "load":
        load_gold(cfg, parse_conf(a.conf))
    else:
        query_demo(cfg)


if __name__ == "__main__":
    main()
