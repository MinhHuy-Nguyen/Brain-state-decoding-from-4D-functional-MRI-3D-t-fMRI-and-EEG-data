"""Huấn luyện phân tán bằng Spark MLlib trên bảng đặc trưng Gold (Parquet phân vùng theo người).

    python -m bsd.models.spark_mllib --config configs/full32.yaml [--master local[4]]

Minh họa cùng một bảng Parquet được đọc trực tiếp bởi Spark (không cần chuyển đổi). Để kết quả
so sánh được với sklearn/PyTorch:
  - dùng ĐÚNG các fold GroupKFold của bsd.models.train (bsd.models.data.group_folds);
  - cân bằng lớp bằng ``weightCol`` (trọng số n / (k * n_c) tính trên tập huấn luyện của fold);
  - báo macro-F1 và kappa (tính trên dự đoán out-of-fold), ngoài weighted-F1/accuracy của MLlib.
``model.subject_norm: true`` thì chuẩn hóa z theo người bằng Window function (tính phân tán).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

from bsd.config import Config
from bsd.models.data import group_folds

log = logging.getLogger("bsd.spark")


def run(cfg: Config, master: str = "local[*]", algos_sel: list[str] | None = None) -> dict:
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F
    from sklearn.metrics import cohen_kappa_score, f1_score

    k_cls = len(cfg["labels"]["names"])
    subject_norm = bool(cfg["model"].get("subject_norm", False))
    spark = (SparkSession.builder.master(master).appName("brain-state-decoding")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.time()
    df = spark.read.parquet(str(cfg.path("gold") / "features"))
    # phân vùng "subject=01" được Spark suy ra kiểu số -> khôi phục mã 2 chữ số như pandas
    df = df.withColumn("subject", F.lpad(F.col("subject").cast("string"), 2, "0"))
    feats = [c for c in df.columns if c.startswith(("eeg_", "fmri_"))]

    if subject_norm:
        # Chuẩn hóa z theo từng người bằng Window, trên MỌI epoch (giống bsd.models.data.prepare)
        w = Window.partitionBy("subject")
        df = df.select("subject", "label", *[
            ((F.col(c) - F.avg(c).over(w)) / (F.stddev(c).over(w) + F.lit(1e-6))).alias(c) for c in feats])
    df = df.filter(F.col("label").isNotNull()).withColumn("label", F.col("label").cast("double"))
    # NaN/null (fMRI của 2 run sub-18) -> 0, khác sklearn (điền trung bình tập huấn luyện). Cây quyết định không cần chuẩn hóa; LogReg dùng standardization=True.
    df = df.select("subject", "label", *feats).na.fill(0.0).cache()
    n = df.count()

    # Cùng fold với sklearn: GroupKFold chỉ phụ thuộc số epoch mỗi người.
    sub_pd = df.select("subject").toPandas()["subject"].to_numpy()
    n_splits = min(cfg["model"]["cv_folds"], len(np.unique(sub_pd)))
    folds = [sorted(np.unique(sub_pd[te]).tolist()) for _, te in group_folds(sub_pd, n_splits)]
    log.info("Spark: %d epoch, %d người, %d đặc trưng, %d partition, chuẩn hóa theo người: %s", n,
             len(np.unique(sub_pd)), len(feats), df.rdd.getNumPartitions(), subject_norm)

    assembler = VectorAssembler(inputCols=feats, outputCol="features")
    algos = {
        "RandomForest": RandomForestClassifier(numTrees=200, maxDepth=8, seed=42, weightCol="w"),
        "LogReg": LogisticRegression(maxIter=200, regParam=0.1, elasticNetParam=0.0, weightCol="w"),
    }
    algos = {k: v for k, v in algos.items() if not algos_sel or k in algos_sel}
    f1w = MulticlassClassificationEvaluator(metricName="f1")
    acc = MulticlassClassificationEvaluator(metricName="accuracy")
    out = {"subject_norm": subject_norm, "folds": "GroupKFold (giống bsd.models.train)"}
    for name, algo in algos.items():
        t1 = time.time()
        preds = None
        for test_subs in folds:
            train = df.filter(~F.col("subject").isin(test_subs))
            counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
            n_tr = sum(counts.values())
            wexpr = F.lit(1.0)
            for c, cnt in counts.items():
                wexpr = F.when(F.col("label") == float(c), F.lit(n_tr / (k_cls * cnt))).otherwise(wexpr)
            model = Pipeline(stages=[assembler, algo]).fit(train.withColumn("w", wexpr))
            p = model.transform(df.filter(F.col("subject").isin(test_subs))).select("subject", "label", "prediction")
            preds = p if preds is None else preds.unionByName(p)
        pdf = preds.toPandas()
        yt, yp = pdf["label"].astype(int).to_numpy(), pdf["prediction"].astype(int).to_numpy()
        out[name] = {"macro_f1": float(f1_score(yt, yp, average="macro", labels=list(range(k_cls)), zero_division=0)),
                     "kappa": float(cohen_kappa_score(yt, yp)),
                     "weighted_f1": f1w.evaluate(preds), "accuracy": acc.evaluate(preds),
                     "seconds": time.time() - t1}
        log.info("Spark %s: %s", name, out[name])
        (cfg.path("results") / "spark_mllib_metrics.json").write_text(json.dumps(out, indent=1))
    out["wall_seconds"] = time.time() - t0
    out["master"] = master
    (cfg.path("results") / "spark_mllib_metrics.json").write_text(json.dumps(out, indent=1))
    spark.stop()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--algos", nargs="*", help="RandomForest LogReg (mặc định: cả hai)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Config.load(a.config), a.master, a.algos)


if __name__ == "__main__":
    main()
