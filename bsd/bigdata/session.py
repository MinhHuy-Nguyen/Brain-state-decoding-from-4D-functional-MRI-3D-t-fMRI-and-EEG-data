"""Khởi tạo SparkSession cho phần hệ sinh thái dữ liệu lớn (HDFS + Cassandra + GraphFrames).

Mọi tham số Spark/Cassandra lấy từ ``bigdata.spark`` trong config (configs/bigdata.yaml) nên
có thể đổi khi chạy mà không sửa mã, ví dụ:

    python -m bsd.bigdata.cassandra_store --config configs/bigdata.yaml \
        --conf spark.cassandra.output.concurrent.writes=16

Yêu cầu phiên bản: Spark 3.5.x (Scala 2.12) vì Spark Cassandra Connector 3.5.1 chưa hỗ trợ
Spark 4; Java 17; Python 3.10-3.12 (xem requirements-bigdata.txt).
"""
from __future__ import annotations

import os
import sys

from bsd.config import Config


def bigdata_cfg(cfg: Config) -> dict:
    """Mục ``bigdata`` của config, cho phép ghi đè bằng biến môi trường (dùng trong docker-compose):
    BSD_HDFS=hdfs://namenode:9000, BSD_CASSANDRA_HOST=cassandra, BSD_SPARK_MASTER=spark://...,
    BSD_DRIVER_MEMORY=2500m (máy ít RAM)"""
    bd = cfg["bigdata"]
    bd["hdfs"] = os.environ.get("BSD_HDFS", bd["hdfs"])
    bd["cassandra"]["host"] = os.environ.get("BSD_CASSANDRA_HOST", bd["cassandra"]["host"])
    bd["spark"]["master"] = os.environ.get("BSD_SPARK_MASTER", bd["spark"]["master"])
    if os.environ.get("BSD_DRIVER_MEMORY"):
        bd["spark"].setdefault("conf", {})["spark.driver.memory"] = os.environ["BSD_DRIVER_MEMORY"]
    return bd


def hdfs_uri(cfg: Config, *parts: str) -> str:
    """Đường dẫn trên HDFS, ví dụ hdfs_uri(cfg, "gold", "features") -> hdfs://localhost:9000/brain/gold/features.

    Đặt biến môi trường ``BSD_FS=local`` để chạy không cần HDFS: gold/silver đọc thẳng data_snapshot/,
    các thư mục khác (nifti, models, stream...) nằm dưới ``BSD_LOCAL_FS`` (mặc định data/local_fs)."""
    bd = bigdata_cfg(cfg)
    if os.environ.get("BSD_FS") == "local":
        base = {"gold": cfg.path("gold"), "silver": cfg.path("silver")}.get(parts[0])
        if base is not None:
            return "/".join([str(base), *parts[1:]])
        return "/".join([os.environ.get("BSD_LOCAL_FS", str(cfg.root / "data" / "local_fs")), *parts])
    return "/".join([bd["hdfs"].rstrip("/") + bd["hdfs_root"], *parts])


def get_spark(cfg: Config, app: str, extra_conf: dict[str, str] | None = None, master: str | None = None):
    from pyspark.sql import SparkSession

    bd = bigdata_cfg(cfg)
    sp, cas = bd["spark"], bd["cassandra"]
    # Python của driver và executor phải cùng phiên bản (PySpark kiểm tra)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    b = (SparkSession.builder.appName(app).master(master or sp["master"])
         .config("spark.jars.packages", ",".join(sp["packages"]))
         .config("spark.sql.extensions", "com.datastax.spark.connector.CassandraSparkExtensions")
         .config("spark.cassandra.connection.host", str(cas["host"]))
         .config("spark.cassandra.connection.port", str(cas["port"]))
         .config("spark.sql.catalog.cass", "com.datastax.spark.connector.datasource.CassandraCatalog")
         .config("spark.sql.catalog.cass.spark.cassandra.connection.host", str(cas["host"]))
         .config("spark.ui.showConsoleProgress", "false"))
    for k, v in {**sp.get("conf", {}), **(extra_conf or {})}.items():
        b = b.config(k, str(v))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def parse_conf(items: list[str] | None) -> dict[str, str]:
    """``["a=1", "b=2"]`` -> ``{"a": "1", "b": "2"}`` (tham số --conf trên dòng lệnh)."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip()
    return out


def cassandra_table(spark, cfg: Config, table: str):
    return (spark.read.format("org.apache.spark.sql.cassandra")
            .options(keyspace=cfg["bigdata"]["cassandra"]["keyspace"], table=table).load())


def write_cassandra(df, cfg: Config, table: str, mode: str = "append") -> None:
    (df.write.format("org.apache.spark.sql.cassandra")
     .options(keyspace=cfg["bigdata"]["cassandra"]["keyspace"], table=table)
     .mode(mode).save())
