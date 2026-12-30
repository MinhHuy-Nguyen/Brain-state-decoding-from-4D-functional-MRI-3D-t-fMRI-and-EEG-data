"""Spark Structured Streaming: dự đoán giai đoạn ngủ "thời gian thực" khi epoch EEG mới được ghi.

    python -m bsd.bigdata.streaming --config configs/bigdata.yaml

Mô phỏng: một máy EEG trong phòng thí nghiệm giấc ngủ cứ 30 s tạo ra một epoch. Bộ phát (producer) phát lại
các epoch của những người KHÔNG dùng để huấn luyện (``bigdata.stream.holdout_subjects``) với tốc độ
``epochs_per_second`` (tăng tốc so với thực tế), mỗi lô là một file JSON nhỏ thả vào thư mục landing
trên HDFS — mẫu "landing zone" phổ biến; thay nguồn file bằng Kafka chỉ cần đổi ``readStream.format``.

  [producer] ──JSON──► HDFS /brain/stream/incoming ──readStream──► array_to_vector ─► RandomForest (MLlib,
                                                                   đã huấn luyện, lưu trên HDFS)
                                                                         │
                     ┌───────────────────────────────────────────────────┴─────────────────┐
     foreachBatch → Cassandra brain.predictions (mỗi epoch)      cửa sổ 5 phút theo event time + watermark
                                                                 → Cassandra brain.stage_windows

Đo: độ trễ đầu-cuối từ lúc epoch được "ghi" đến khi dự đoán đã nằm trong Cassandra, thông lượng, thời gian mỗi micro-batch, macro-F1
của dự đoán trực tuyến so với nhãn chuyên gia.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np

from bsd.config import Config
from bsd.bigdata.session import get_spark, hdfs_uri, parse_conf, write_cassandra

log = logging.getLogger("bsd.stream")


def train_model(spark, cfg: Config, holdout: list[str], reuse: bool = False):
    """Huấn luyện RandomForest (MLlib) trên EEG của những người không thuộc holdout, lưu lên HDFS.
    ``reuse=True``: nạp lại mô hình đã lưu (dùng khi đo tham số streaming nhiều lần)."""
    from pyspark.ml.classification import RandomForestClassificationModel, RandomForestClassifier
    from pyspark.ml.functions import array_to_vector
    from pyspark.sql import functions as F

    df = spark.read.parquet(hdfs_uri(cfg, "gold", "features"))
    df = df.withColumn("subject", F.lpad(F.col("subject").cast("string"), 2, "0"))
    eeg = [c for c in df.columns if c.startswith("eeg_")]
    path = hdfs_uri(cfg, "models", "rf_eeg")
    if reuse:
        try:
            return RandomForestClassificationModel.load(path), eeg
        except Exception:  # noqa: BLE001
            log.info("Chưa có mô hình ở %s, huấn luyện mới", path)
    tr = (df.filter(~F.col("subject").isin(holdout) & F.col("label").isNotNull())
          .select(F.col("label").cast("double").alias("label"),
                  array_to_vector(F.array(*[F.col(c).cast("double") for c in eeg])).alias("features")))
    k = len(cfg["labels"]["names"])
    counts = {int(r["label"]): r["count"] for r in tr.groupBy("label").count().collect()}
    n = sum(counts.values())
    w = F.lit(1.0)
    for c, cnt in counts.items():
        w = F.when(F.col("label") == float(c), F.lit(n / (k * cnt))).otherwise(w)
    t0 = time.time()
    model = RandomForestClassifier(numTrees=200, maxDepth=8, seed=42, weightCol="w").fit(tr.withColumn("w", w))
    model.write().overwrite().save(path)
    log.info("Huấn luyện RF trên %d epoch (%d người) trong %.1f s -> %s", n,
             df.filter(~F.col("subject").isin(holdout)).select("subject").distinct().count(), time.time() - t0, path)
    return model, eeg


class Producer(threading.Thread):
    """Phát lại epoch của người holdout thành các file JSON (ghi tạm rồi đổi tên để Spark không đọc file dở)."""

    def __init__(self, rows: list[dict], out_dir: str, eps: float, batch: int = 1):
        super().__init__(daemon=True)
        self.rows, self.out_dir, self.eps, self.batch = rows, out_dir, eps, batch
        self.fs = None
        if out_dir.startswith("hdfs://"):
            from pyarrow import fs as pafs
            m = re.match(r"hdfs://([^:/]+):(\d+)(/.*)", out_dir)
            self.fs, self.out_dir = pafs.HadoopFileSystem(m.group(1), int(m.group(2))), m.group(3)
            self.fs.create_dir(self.out_dir)
            self.fs.create_dir(self.out_dir + "_tmp")
        else:
            os.makedirs(out_dir, exist_ok=True)
            os.makedirs(out_dir + "_tmp", exist_ok=True)
        self.sent = 0

    def _write(self, name: str, text: str) -> None:
        tmp, dst = f"{self.out_dir}_tmp/{name}", f"{self.out_dir}/{name}"
        if self.fs is not None:
            with self.fs.open_output_stream(tmp) as f:
                f.write(text.encode())
            self.fs.move(tmp, dst)
        else:
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, dst)

    def run(self) -> None:
        for i in range(0, len(self.rows), self.batch):
            t0 = time.time()
            now = datetime.now(timezone.utc)
            chunk = self.rows[i:i + self.batch]
            for r in chunk:
                r["ingest_time"] = now.isoformat()
            self._write(f"epochs-{i:06d}-{uuid.uuid4().hex[:6]}.json", "\n".join(json.dumps(r) for r in chunk))
            self.sent += len(chunk)
            time.sleep(max(0.0, len(chunk) / self.eps - (time.time() - t0)))


def run(cfg: Config, extra_conf: dict | None = None, to_cassandra: bool = True, reuse_model: bool = False,
        tag: str = "") -> dict:
    from pyspark.ml.functions import array_to_vector, vector_to_array
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    sc = cfg["bigdata"]["stream"]
    holdout = [str(s).zfill(2) for s in sc["holdout_subjects"]]
    names = cfg["labels"]["names"]
    spark = get_spark(cfg, "sleep-stage-streaming", extra_conf)
    model, eeg_cols = train_model(spark, cfg, holdout, reuse_model)

    # Dữ liệu sẽ được "ghi" theo thời gian thực: các run ngủ của người holdout, theo thứ tự thời gian
    gold = spark.read.parquet(hdfs_uri(cfg, "gold", "features"))
    gold = gold.withColumn("subject", F.lpad(F.col("subject").cast("string"), 2, "0"))
    pdf = (gold.filter(F.col("subject").isin(holdout))
           .select("subject", "task", "run", "epoch", "label", *eeg_cols).toPandas()
           .sort_values(["task", "run", "epoch", "subject"]))
    start = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)      # giờ bắt đầu ghi giả định
    rows = []
    for r in pdf.itertuples(index=False):
        d = r._asdict()
        offset = {"rest": 0, "sleep": 1}.get(d["task"], 0) * 3 * 3600 + (d["run"] - 1) * 960 + d["epoch"] * 30
        rows.append({"subject": d["subject"], "run_key": f"{d['task']}-{d['run']}", "epoch": int(d["epoch"]),
                     "event_time": (start + timedelta(seconds=offset)).isoformat(),
                     "true_label": None if d["label"] != d["label"] else int(d["label"]),
                     "eeg": [float(d[c]) for c in eeg_cols]})
    log.info("Sẽ phát %d epoch của %s", len(rows), holdout)

    incoming = hdfs_uri(cfg, "stream", "incoming")
    ckpt = hdfs_uri(cfg, "stream", f"checkpoint-{int(time.time())}")
    schema = T.StructType([
        T.StructField("subject", T.StringType()), T.StructField("run_key", T.StringType()),
        T.StructField("epoch", T.IntegerType()), T.StructField("event_time", T.TimestampType()),
        T.StructField("ingest_time", T.TimestampType()), T.StructField("true_label", T.IntegerType()),
        T.StructField("eeg", T.ArrayType(T.DoubleType()))])
    producer = Producer(rows, incoming, float(sc["epochs_per_second"]))
    # xóa dữ liệu của lần chạy trước
    _clean(spark, incoming)

    stream = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 200).json(incoming)
              .withColumn("features", array_to_vector("eeg")))
    pred = (model.transform(stream)
            .withColumn("p", vector_to_array("probability"))
            .select("subject", "run_key", "epoch", "event_time", "ingest_time", "true_label",
                    F.col("prediction").cast("int").alias("predicted"),
                    F.col("p")[0].alias("p_wake"), F.col("p")[1].alias("p_n1"), F.col("p")[2].alias("p_n2n3")))
    name_map = F.create_map(*[x for i, n in enumerate(names) for x in (F.lit(i), F.lit(n))])

    batches: list[dict] = []
    collected: list = []

    def sink_predictions(bdf, bid):
        t0 = time.time()
        out = (bdf.withColumn("predicted_name", name_map[F.col("predicted")])
               # Thời gian chờ tới khi micro-batch bắt đầu: phải tính TRƯỚC khi ghi nên chưa gồm thời gian chạy
               # mô hình và ghi Cassandra. Độ trễ đầu-cuối được tính bên dưới, sau khi ghi xong.
               .withColumn("latency_ms", ((F.unix_micros(F.current_timestamp()) - F.unix_micros("ingest_time")) / 1000).cast("long"))
               .cache())
        n = out.count()
        if n:
            if to_cassandra:
                write_cassandra(out.drop("ingest_time"), cfg, "predictions")
            done_ms = time.time() * 1000
            pdf = out.select("subject", "run_key", "epoch", "true_label", "predicted", F.col("latency_ms").alias("wait_ms"),
                             (F.unix_micros("ingest_time") / 1000).alias("ingest_ms")).toPandas()
            pdf["latency_ms"] = (done_ms - pdf.pop("ingest_ms")).round().astype("int64")
            collected.append(pdf)
        batches.append({"batch": bid, "rows": n, "sink_seconds": time.time() - t0})
        out.unpersist()

    def sink_windows(bdf, bid):
        if to_cassandra and not bdf.isEmpty():
            write_cassandra(bdf, cfg, "stage_windows")

    trig = f"{sc['trigger_seconds']} seconds"
    q1 = (pred.writeStream.foreachBatch(sink_predictions).option("checkpointLocation", ckpt + "/pred")
          .trigger(processingTime=trig).queryName("predictions").start())
    win = (pred.withWatermark("event_time", "10 minutes")
           .groupBy("subject", F.window("event_time", "5 minutes"))
           .agg(F.sum((F.col("predicted") == 0).cast("long")).alias("n_wake"),
                F.sum((F.col("predicted") == 1).cast("long")).alias("n_n1"),
                F.sum((F.col("predicted") == 2).cast("long")).alias("n_n2n3"))
           .select("subject", F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                   "n_wake", "n_n1", "n_n2n3"))
    q2 = (win.writeStream.outputMode("update").foreachBatch(sink_windows)
          .option("checkpointLocation", ckpt + "/win").trigger(processingTime=trig).queryName("windows").start())

    t0 = time.time()
    producer.start()
    producer.join()
    time.sleep(2 * sc["trigger_seconds"])
    q1.processAllAvailable()
    q2.processAllAvailable()
    wall = time.time() - t0
    progress = [p for p in q1.recentProgress if p.get("numInputRows", 0) > 0]
    q1.stop()
    q2.stop()

    import pandas as pd
    from sklearn.metrics import cohen_kappa_score, f1_score

    allp = pd.concat(collected) if collected else pd.DataFrame()
    lab = allp.dropna(subset=["true_label"])
    yt, yp = lab["true_label"].astype(int), lab["predicted"].astype(int)
    out = {
        "holdout_subjects": holdout, "epochs_sent": producer.sent, "predictions": int(len(allp)),
        "replay_epochs_per_second": sc["epochs_per_second"], "trigger": trig, "wall_seconds": round(wall, 1),
        "throughput_epochs_per_second": round(len(allp) / wall, 2),
        "latency_ms_p50": float(np.percentile(allp["latency_ms"], 50)), "latency_ms_p95": float(np.percentile(allp["latency_ms"], 95)),
        "latency_ms_max": float(allp["latency_ms"].max()),
        "wait_ms_p50": float(np.percentile(allp["wait_ms"], 50)),     # chỉ phần chờ tới khi micro-batch bắt đầu
        "n_microbatches": len([b for b in batches if b["rows"]]),
        "mean_batch_rows": round(float(np.mean([b["rows"] for b in batches if b["rows"]])), 1),
        "mean_batch_duration_ms": round(float(np.mean([p["durationMs"]["triggerExecution"] for p in progress])), 0) if progress else None,
        "online_macro_f1": float(f1_score(yt, yp, average="macro")), "online_kappa": float(cohen_kappa_score(yt, yp)),
        "n_labeled": int(len(lab)),
    }
    if to_cassandra:
        from bsd.bigdata.cassandra_store import cql_session
        ks = cfg["bigdata"]["cassandra"]["keyspace"]
        s = cql_session(cfg)
        r = list(s.execute(f"SELECT epoch, predicted_name, p_wake, p_n1, p_n2n3, true_label, latency_ms FROM {ks}.predictions "
                           f"WHERE subject='{holdout[0]}' AND run_key='sleep-1' LIMIT 5"))
        out["cassandra_latest_5"] = [dict(x._asdict()) for x in r]
        w = list(s.execute(f"SELECT window_start, n_wake, n_n1, n_n2n3 FROM {ks}.stage_windows WHERE subject='{holdout[0]}' LIMIT 6"))
        out["cassandra_windows"] = [{k: str(v) for k, v in x._asdict().items()} for x in w]
    log.info("%s", json.dumps(out, indent=1, ensure_ascii=False, default=str))
    res = cfg.path("results")
    (res / f"streaming{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    allp.to_csv(res / f"streaming_predictions{tag}.csv", index=False)
    spark.stop()
    return out


def _clean(spark, path: str) -> None:
    jvm = spark._jvm
    p = jvm.org.apache.hadoop.fs.Path(path)
    fs = p.getFileSystem(spark._jsc.hadoopConfiguration())
    if fs.exists(p):
        fs.delete(p, True)
    fs.mkdirs(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bigdata.yaml")
    ap.add_argument("--no-cassandra", action="store_true")
    ap.add_argument("--conf", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("py4j", "cassandra"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run(Config.load(a.config), parse_conf(a.conf), not a.no_cassandra)


if __name__ == "__main__":
    main()
