"""Đồ thị kết nối chức năng động của não (dynamic functional connectivity) với Spark + GraphFrames.

    python -m bsd.bigdata.fc_graph --config configs/bigdata.yaml [--no-cassandra]

Đề tài gợi ý "xây dựng đồ thị kết nối chức năng động của não". Bộ ds003768 không có DTI nên không có
ma trận kết nối cấu trúc; ở đây đỉnh = 200 vùng Schaefer, cạnh = tương quan Pearson giữa chuỗi BOLD
của hai vùng trong một epoch 30 s.

Các bước (toàn bộ chạy phân tán trên Spark):
  1. Đọc chuỗi ROI (Silver, HDFS) của 151 run, gán mỗi volume vào epoch (bù trễ HRF 6 s), ghép nhãn từ Gold.
     Bỏ các epoch mà Gold đánh dấu thiếu fMRI (NaN): 2 run của sub-18 có số volume lệch so với EEG nên không
     biết volume nào thuộc epoch nào (results/alignment_check.csv).
  2. applyInPandas theo (subject, task, run, epoch): ma trận tương quan 200×200 → Fisher z
     → (a) 19.900 cạnh dưới dạng vector, (b) 5% cạnh mạnh nhất → bảng ``fc_edges`` trong Cassandra.
  3. Trung bình ma trận z theo giai đoạn ngủ bằng ``Summarizer`` (MLlib) → đồ thị đại diện cho Thức / N1 / N2-N3.
  4. GraphFrames trên từng đồ thị: bậc, PageRank, Label Propagation (cộng đồng), đếm tam giác,
     thành phần liên thông, tìm motif tam giác. Kết quả → ``graph_node_metrics`` (Cassandra) + results/bigdata.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

from bsd.config import Config
from bsd.bigdata.session import get_spark, hdfs_uri, parse_conf, write_cassandra

log = logging.getLogger("bsd.graph")


def _fc_udf(n_rois: int, density: float, networks: list[str] | None = None):
    iu = np.triu_indices(n_rois, k=1)
    k_top = int(round(density * len(iu[0])))
    net = np.array(networks) if networks is not None else np.zeros(n_rois)

    def fc(pdf):
        import pandas as pd

        pdf = pdf.sort_values("volume")
        x = np.stack(pdf["roi"].to_numpy()).astype(np.float64)       # (v, 200)
        key = pdf.iloc[0]
        if x.shape[0] < 5 or not np.isfinite(x).all():
            return pd.DataFrame(columns=["subject", "task", "run", "epoch", "label", "n_volumes", "z", "top_src",
                                         "top_dst", "top_w", "within_ratio", "mean_r"])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.nan_to_num(np.corrcoef(x.T))
        z = np.arctanh(np.clip(r[iu], -0.999, 0.999)).astype(np.float32)
        top = np.argpartition(-np.abs(z), k_top)[:k_top]
        return pd.DataFrame({"subject": [key["subject"]], "task": [key["task"]], "run": [int(key["run"])],
                             "epoch": [int(key["epoch"])], "label": [key["label"]], "n_volumes": [x.shape[0]],
                             "z": [z.tolist()], "top_src": [iu[0][top].astype(np.int32).tolist()],
                             "top_dst": [iu[1][top].astype(np.int32).tolist()],
                             "top_w": [np.tanh(z[top]).astype(np.float32).tolist()],
                             # chỉ số đồ thị của từng epoch: tỷ lệ cạnh mạnh nằm trong cùng mạng Yeo, r trung bình
                             "within_ratio": [float(np.mean(net[iu[0][top]] == net[iu[1][top]]))],
                             "mean_r": [float(r[iu].mean())]})
    return fc


def run(cfg: Config, extra_conf: dict | None = None, to_cassandra: bool = True) -> dict:
    from graphframes import GraphFrame
    from pyspark import StorageLevel
    from pyspark.ml.linalg import DenseVector, VectorUDT
    from pyspark.ml.stat import Summarizer
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    from bsd.preprocessing.fmri import load_atlas

    fc_cfg, gcfg = cfg["fmri"], cfg["bigdata"]["graph"]
    names = cfg["labels"]["names"]
    atlas = load_atlas(fc_cfg["n_rois"], fc_cfg["yeo_networks"], str(cfg.root / "data" / "atlas"))
    n_rois = len(atlas.labels)
    spark = get_spark(cfg, "fc-graph", extra_conf)
    spark.sparkContext.setCheckpointDir(hdfs_uri(cfg, "checkpoints"))
    t0 = time.time()

    # 1. Chuỗi ROI: mỗi file 1 run, mỗi hàng 1 volume (thứ tự hàng trong file = thứ tự thời gian)
    roi_cols = [f"roi{i:03d}" for i in range(n_rois)]
    raw = (spark.read.parquet(hdfs_uri(cfg, "silver", "*", "*_roi-timeseries.parquet"))
           .withColumn("file", F.input_file_name()).withColumn("_id", F.monotonically_increasing_id()))
    ts = (raw.withColumn("volume", F.row_number().over(Window.partitionBy("file").orderBy("_id")) - 1)
          .withColumn("subject", F.regexp_extract("file", r"sub-(\d+)_task", 1))
          .withColumn("task", F.regexp_extract("file", r"task-([a-z]+)_run", 1))
          .withColumn("run", F.regexp_extract("file", r"run-(\d+)_roi", 1).cast("int"))
          .withColumn("roi", F.array(*[F.col(c) for c in roi_cols]))
          .select("subject", "task", "run", "volume", "roi"))
    tr, shift, ep = fc_cfg["tr"], fc_cfg["hrf_shift_sec"], cfg["labels"]["epoch_sec"]
    ts = ts.withColumn("epoch", F.floor((F.col("volume") * tr - shift) / ep).cast("int")).filter(F.col("epoch") >= 0)
    gold = spark.read.parquet(hdfs_uri(cfg, "gold", "features"))
    fmri_cols = [c for c in gold.columns if c.startswith("fmri_")]
    has_fmri = F.greatest(*[F.when(F.col(c).isNotNull() & ~F.isnan(c), 1).otherwise(0) for c in fmri_cols]) == 1
    gold = (gold.filter(has_fmri)
            .select(F.lpad(F.col("subject").cast("string"), 2, "0").alias("subject"), "task",
                    F.col("run").cast("int").alias("run"), F.col("epoch").cast("int").alias("epoch"),
                    F.col("label").cast("int").alias("label")))
    ts = ts.join(gold, ["subject", "task", "run", "epoch"], "inner")   # bỏ volume ngoài các epoch có trong Gold

    # 2. FC theo epoch
    out_schema = T.StructType([
        T.StructField("subject", T.StringType()), T.StructField("task", T.StringType()),
        T.StructField("run", T.IntegerType()), T.StructField("epoch", T.IntegerType()),
        T.StructField("label", T.IntegerType()), T.StructField("n_volumes", T.IntegerType()),
        T.StructField("z", T.ArrayType(T.FloatType())), T.StructField("top_src", T.ArrayType(T.IntegerType())),
        T.StructField("top_dst", T.ArrayType(T.IntegerType())), T.StructField("top_w", T.ArrayType(T.FloatType())),
        T.StructField("within_ratio", T.DoubleType()), T.StructField("mean_r", T.DoubleType())])
    fc = (ts.groupBy("subject", "task", "run", "epoch")
          .applyInPandas(_fc_udf(n_rois, gcfg["density"], atlas.networks), out_schema))
    fc_path = hdfs_uri(cfg, "graph", "epoch_fc")
    fc.write.mode("overwrite").parquet(fc_path)
    fc = spark.read.parquet(fc_path).cache()
    n_epochs = fc.count()
    t_fc = time.time() - t0
    log.info("FC: %d epoch trong %.1f s", n_epochs, t_fc)

    edges_all = (fc.select("subject", "task", "run", "epoch",
                           F.explode(F.arrays_zip("top_src", "top_dst", "top_w")).alias("e"))
                 .select("subject", "task", "run", "epoch", F.col("e.top_src").alias("src"),
                         F.col("e.top_dst").alias("dst"), F.col("e.top_w").alias("weight")))
    n_edges = edges_all.count()
    t_cas = None
    if to_cassandra:
        t1 = time.time()
        write_cassandra(edges_all, cfg, "fc_edges")
        t_cas = time.time() - t1
        log.info("Ghi %d cạnh vào Cassandra trong %.1f s (%.0f hàng/s)", n_edges, t_cas, n_edges / t_cas)

    # 3. Ma trận z trung bình theo giai đoạn (Summarizer phân tán)
    to_vec = F.udf(lambda a: DenseVector(a), VectorUDT())
    mean_z = (fc.filter(F.col("label").isNotNull()).withColumn("v", to_vec("z"))
              .groupBy("label").agg(Summarizer.mean(F.col("v")).alias("mz"), F.count("*").alias("n"))
              .orderBy("label").collect())

    # 4. GraphFrames trên đồ thị đại diện của từng giai đoạn
    iu = np.triu_indices(n_rois, k=1)
    k_top = int(round(gcfg["density"] * len(iu[0])))
    verts = spark.createDataFrame([(i, atlas.labels[i], atlas.networks[i]) for i in range(n_rois)],
                                  "id int, roi_name string, network string")
    net_of = np.array(atlas.networks)
    summary, node_rows = {}, []
    for row in mean_z:
        stage = names[int(row["label"])]
        mz = row["mz"].toArray()
        top = np.argsort(-mz)[:k_top]      # cạnh dương mạnh nhất (tương quan trung bình lớn)
        src, dst = iu[0][top], iu[1][top]
        e_rows = [(int(a), int(b), float(np.tanh(mz[t]))) for a, b, t in zip(src, dst, top)]
        # đồ thị vô hướng: thêm cả 2 chiều cho PageRank / Label Propagation
        e = spark.createDataFrame(e_rows + [(b, a, w) for a, b, w in e_rows], "src int, dst int, weight double")
        g = GraphFrame(verts, e)
        deg = g.inDegrees.withColumnRenamed("inDegree", "degree")
        pr = g.pageRank(resetProbability=0.15, maxIter=20).vertices.select("id", "pagerank")
        lp = g.labelPropagation(maxIter=10).select("id", F.col("label").alias("community"))
        g_und = GraphFrame(verts, spark.createDataFrame(e_rows, "src int, dst int, weight double"))
        tri = g_und.triangleCount(storage_level=StorageLevel.MEMORY_AND_DISK).select("id", F.col("count").alias("triangles"))
        cc = g.connectedComponents().select("id", "component")
        nodes = (verts.join(deg, "id", "left").join(pr, "id").join(lp, "id").join(tri, "id").join(cc, "id")
                 .fillna({"degree": 0}).orderBy("id").toPandas())
        # motif: tam giác (a)-(b)-(c) mà 3 đỉnh thuộc 3 mạng Yeo khác nhau
        motifs = g_und.find("(a)-[e1]->(b); (b)-[e2]->(c); (a)-[e3]->(c)")
        n_tri = motifs.count()
        n_tri_mixed = motifs.filter((F.col("a.network") != F.col("b.network")) & (F.col("b.network") != F.col("c.network"))
                                    & (F.col("a.network") != F.col("c.network"))).count()
        within = float(np.mean(net_of[src] == net_of[dst]))
        from sklearn.metrics import adjusted_rand_score
        comm = nodes["community"].to_numpy()
        big = nodes.groupby("community").size()
        summary[stage] = {
            "n_epochs": int(row["n"]), "n_edges": len(e_rows), "mean_r_of_kept_edges": float(np.tanh(mz[top]).mean()),
            "mean_r_all_edges": float(np.tanh(mz).mean()),
            "within_network_edge_ratio": within,
            "n_communities": int(len(big)), "n_communities_size_ge5": int((big >= 5).sum()),
            "ari_communities_vs_yeo7": float(adjusted_rand_score(net_of, comm)),
            "n_components": int(nodes["component"].nunique()), "isolated_nodes": int((nodes["degree"] == 0).sum()),
            "triangles": int(n_tri), "triangles_3_networks": int(n_tri_mixed),
            "degree_by_network": nodes.groupby("network")["degree"].mean().round(2).to_dict(),
            "top5_pagerank": nodes.nlargest(5, "pagerank")[["roi_name", "pagerank"]].round(4).values.tolist(),
        }
        nodes["stage"] = stage
        node_rows.append(nodes)
        log.info("%s: %s", stage, summary[stage])

    import pandas as pd
    from scipy.stats import wilcoxon

    # Kiểm định theo người: trung bình chỉ số của từng epoch trong mỗi (người, giai đoạn), so sánh cặp
    # (Wilcoxon) giữa các giai đoạn trên những người có cả hai giai đoạn. Đồ thị "đại diện" ở trên gộp mọi
    # người nên chỉ mô tả; kiểm định này cho biết khác biệt có lặp lại ở từng người không.
    per = (fc.filter(F.col("label").isNotNull()).groupBy("subject", "label")
           .agg(F.avg("within_ratio").alias("within_ratio"), F.avg("mean_r").alias("mean_r")).toPandas())
    tests = {}
    for m in ("within_ratio", "mean_r"):
        wide = per.pivot(index="subject", columns="label", values=m)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if a not in wide or b not in wide:
                continue
            x = wide[[a, b]].dropna()
            tests[f"{m}: {names[a]} vs {names[b]}"] = {
                "n_subjects": int(len(x)), "mean_a": round(float(x[a].mean()), 4), "mean_b": round(float(x[b].mean()), 4),
                "n_a_greater": int((x[a] > x[b]).sum()), "wilcoxon_p": round(float(wilcoxon(x[a], x[b]).pvalue), 4)}
    log.info("Kiểm định theo người: %s", tests)
    nodes_all = pd.concat(node_rows)
    if to_cassandra:
        write_cassandra(spark.createDataFrame(nodes_all.rename(columns={"id": "roi"})[[
            "stage", "roi", "roi_name", "network", "degree", "pagerank", "community", "triangles"]].astype(
            {"degree": "int32", "community": "int64", "triangles": "int64"})), cfg, "graph_node_metrics")
    res = cfg.path("results")
    nodes_all.to_csv(res / "graph_node_metrics.csv", index=False)
    np.savez_compressed(res / "graph_mean_fc.npz", **{names[int(r["label"])].replace("/", "-"): r["mz"].toArray().astype(np.float32)
                                                      for r in mean_z}, networks=net_of)
    out = {"n_epochs": n_epochs, "n_edges_dynamic": int(n_edges), "density": gcfg["density"],
           "fc_seconds": round(t_fc, 1), "cassandra_write_seconds": round(t_cas, 1) if t_cas else None,
           "cassandra_rows_per_second": round(n_edges / t_cas) if t_cas else None,
           "wall_seconds": round(time.time() - t0, 1), "stages": summary, "per_subject_tests": tests}
    (res / "graph_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    spark.stop()
    return out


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
