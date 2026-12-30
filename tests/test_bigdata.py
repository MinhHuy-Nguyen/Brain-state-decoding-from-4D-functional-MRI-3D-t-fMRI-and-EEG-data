"""Kiểm thử phần hệ sinh thái dữ liệu lớn không cần HDFS/Cassandra/Spark đang chạy."""
import urllib.error

import numpy as np
import pandas as pd

from bsd.config import Config
from bsd.ingest import bids_crawler
from bsd.ingest.bids_crawler import parse_bids_path


def test_parse_bids_messy_names():
    f = parse_bids_path("sourcedata/fMRI_processed_file_1/sub-02/sub-02 _task-rest_run-1_processed.nii.gz")
    assert (f["subject"], f["task"], f["run"], f["extension"], f["datatype"]) == ("02", "rest", 1, ".nii.gz", "sourcedata")
    g = parse_bids_path("sub-01/eeg/sub-01_task-sleep_run-3_eeg.vhdr")
    assert (g["datatype"], g["suffix"], g["run"]) == ("eeg", "eeg", 3)
    assert parse_bids_path("dataset_description.json")["subject"] == ""


def test_crawler_skips_when_offline(monkeypatch, tmp_path):
    """Mất mạng, hoặc wifi trả trang đăng nhập: crawler kết thúc bình thường và không đụng tới danh mục đã lưu."""
    saved = tmp_path / "bids_crawl.json"
    saved.write_text("cũ", encoding="utf-8")
    monkeypatch.setattr(Config, "path", lambda self, k: tmp_path)
    monkeypatch.setattr("sys.argv", ["bids_crawler"])

    def no_network(*a, **k):
        raise urllib.error.URLError("mất mạng")

    for fake_get in (no_network, lambda *a, **k: b"<html>login</html>"):
        monkeypatch.setattr(bids_crawler, "_get", fake_get)
        bids_crawler.main()
        assert saved.read_text(encoding="utf-8") == "cũ" and len(list(tmp_path.iterdir())) == 1


def test_schema_statements_keyspace_and_rf(tmp_path):
    from bsd.bigdata.cassandra_store import schema_statements

    cfg = Config.load("configs/bigdata.yaml")
    cfg.raw["bigdata"]["cassandra"].update({"keyspace": "brain_test", "replication_factor": 3})
    st = schema_statements(cfg)
    assert st[0].startswith("CREATE KEYSPACE IF NOT EXISTS brain_test") and "'replication_factor': 3" in st[0]
    assert sum(s.startswith("CREATE TABLE") for s in st) == 9
    assert all("brain." not in s for s in st)


def test_hdfs_uri_and_env_override(monkeypatch):
    from bsd.bigdata.session import hdfs_uri

    cfg = Config.load("configs/bigdata.yaml")
    monkeypatch.delenv("BSD_FS", raising=False)
    monkeypatch.setenv("BSD_HDFS", "hdfs://namenode:9000")
    assert hdfs_uri(cfg, "gold", "features") == "hdfs://namenode:9000/brain/gold/features"
    monkeypatch.setenv("BSD_FS", "local")
    assert hdfs_uri(cfg, "gold", "features").endswith("data_snapshot/gold/features")


def test_fc_udf_topk_and_fisher():
    from bsd.bigdata.fc_graph import _fc_udf

    rng = np.random.default_rng(0)
    n_rois, v = 20, 14
    x = rng.normal(size=(v, n_rois)).astype(np.float32)
    x[:, 1] = x[:, 0] + 0.01 * rng.normal(size=v)          # cạnh 0-1 gần như tương quan hoàn hảo
    pdf = pd.DataFrame({"subject": "01", "task": "sleep", "run": 1, "epoch": 3, "label": 1,
                        "volume": np.arange(v)[::-1], "roi": list(x[::-1])})
    out = _fc_udf(n_rois, density=0.05, networks=["A"] * 10 + ["B"] * 10)(pdf).iloc[0]
    assert len(out["z"]) == n_rois * (n_rois - 1) // 2
    assert len(out["top_src"]) == round(0.05 * len(out["z"]))
    assert (0, 1) in set(zip(out["top_src"], out["top_dst"]))
    assert max(abs(w) for w in out["top_w"]) <= 1
    assert 0 <= out["within_ratio"] <= 1
