"""Kiểm thử bước kiểm tra chất lượng dữ liệu: dữ liệu đúng phải qua, từng kiểu dữ liệu sai phải bị chặn."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bsd.config import Config
from bsd.features import eeg_features, fmri_features
from bsd.pipeline import process
from bsd.preprocessing.fmri import epoch_volume_index
from bsd.quality import (check_gold_run, check_gold_table, check_silver_run, errors, load_contract, main)

CONTRACT = load_contract()
RUN = "sub-01_task-rest_run-1"
STAGES = ["W", "1", "2", "3", "W (uncertain)"] * 4


def make_cfg() -> dict:
    raw = Config.load("configs/full32.yaml").raw
    raw["dataset"]["subjects"] = ["01"]
    raw["fmri"].update(n_rois=20, yeo_networks=2)
    return raw


def make_ts(seed=0) -> np.ndarray:
    ts = np.random.default_rng(seed).normal(size=(286, 20)).astype(np.float32)
    return (ts - ts.mean(0)) / ts.std(0, ddof=1)


def make_gold(cfg: dict, seed=0) -> pd.DataFrame:
    """Bảng Gold nhỏ tạo bằng chính các hàm đặc trưng của pipeline."""
    x = np.random.default_rng(seed).normal(0, 20, size=(20, 2, 3000)).astype(np.float32)
    e, en = eeg_features.epoch_features(x, 100, ["C3", "O1"])
    f, fn = fmri_features.epoch_features(make_ts(seed), epoch_volume_index(286, 2.1, 30, 20, 6), ["A"] * 10 + ["B"] * 10)
    keys = pd.DataFrame({"task": "rest", "run": 1, "epoch": np.arange(20), "stage_raw": STAGES,
                         "label": [cfg["labels"]["mapping"].get(s, np.nan) for s in STAGES]})
    return pd.concat([keys, pd.DataFrame(np.hstack([e, f]), columns=en + fn)], axis=1)


@pytest.fixture
def cfg():
    return make_cfg()


def test_valid_run_passes(cfg):
    df = make_gold(cfg)
    assert check_gold_run(df, RUN, cfg, CONTRACT, {"fmri_aligned": True}) == []
    assert errors(check_gold_table({RUN: df}, cfg, CONTRACT)) == []


def _set(col, value, row=3):
    def f(df):
        df.loc[row, col] = value
        return df
    return f


@pytest.mark.parametrize("break_it, check", [
    (lambda d: d.drop(columns="eeg_C3_rel_alpha"), "cột"),
    (lambda d: d.drop(columns="label"), "cột"),
    (lambda d: d.assign(eeg_C3_la=np.float32(1)), "cột"),
    (lambda d: d.astype({"eeg_C3_logpow": "float64"}), "kiểu dữ liệu"),
    (lambda d: pd.concat([d, d.iloc[[5]]], ignore_index=True), "trùng"),
    (lambda d: d.assign(run=2), "trùng"),                                     # nội dung không khớp tên file
    (lambda d: d.drop(index=5).reset_index(drop=True), "epoch"),
    (lambda d: d.iloc[:0], "epoch"),
    (_set("label", 2.0, row=0), "nhãn"),                                      # stage_raw = W nhưng label = 2
    (_set("label", 0.0, row=4), "nhãn"),                                      # "W (uncertain)" phải không có nhãn
    (_set("eeg_C3_logpow", np.nan), "giá trị thiếu"),
    (_set("eeg_C3_logpow", np.inf), "giá trị thiếu"),
    (_set("fmri_global_mean", np.nan), "giá trị thiếu"),
    (_set("eeg_O1_spec_entropy", 1.5), "khoảng giá trị"),
    (_set("fmri_fc_A_B", -9.0), "khoảng giá trị"),
    (_set("eeg_C3_rel_delta", 0.0), "khoảng giá trị"),                        # tổng các dải khác 1
])
def test_bad_gold_is_blocked(cfg, break_it, check):
    bad = errors(check_gold_run(break_it(make_gold(cfg)), RUN, cfg, CONTRACT, {"fmri_aligned": True}))
    assert check in {i.check for i in bad}


def test_misaligned_fmri_must_be_nan(cfg):
    df = make_gold(cfg)
    qc = {"fmri_aligned": False}
    assert errors(check_gold_run(df, RUN, cfg, CONTRACT, qc))                 # lệch thời gian mà vẫn có số liệu
    df[[c for c in df if c.startswith("fmri_")]] = np.float32("nan")
    known = check_gold_run(df, RUN, cfg, CONTRACT, qc)
    assert known and not errors(known)                                        # như sub-18: chỉ cảnh báo
    assert errors(check_gold_run(df, RUN, cfg, CONTRACT, {"fmri_aligned": True}))


def test_table_level_checks(cfg):
    a = make_gold(cfg)
    copy = a.assign(run=2)                                                    # cùng bản ghi dưới tên khác
    assert "trùng" in {i.check for i in errors(check_gold_table({RUN: a, RUN[:-1] + "2": copy}, cfg, CONTRACT))}
    other = make_gold(cfg, seed=1).assign(run=2)
    assert not errors(check_gold_table({RUN: a, RUN[:-1] + "2": other}, cfg, CONTRACT))
    cfg["dataset"]["subjects"] = ["01", "02"]
    assert "đủ dữ liệu" in {i.check for i in errors(check_gold_table({RUN: a}, cfg, CONTRACT))}
    assert errors(check_gold_table({}, cfg, CONTRACT))


def test_silver_checks(cfg):
    ts = pd.DataFrame(make_ts(), columns=[f"roi{i:03d}" for i in range(20)])
    assert check_silver_run(ts, RUN, cfg, CONTRACT, {"n_volumes_fmri": 286}) == []
    assert errors(check_silver_run(ts, RUN, cfg, CONTRACT, {"n_volumes_fmri": 429}))
    assert errors(check_silver_run(ts * 2, RUN, cfg, CONTRACT, None))
    assert errors(check_silver_run(ts.drop(columns="roi003"), RUN, cfg, CONTRACT, None))
    assert errors(check_silver_run(ts.assign(roi003=np.nan), RUN, cfg, CONTRACT, None))


def _run_process(monkeypatch, tmp_path, cfg, epochs):
    """Chạy process_run thật, chỉ thay phần đọc EEG thô/NIfTI bằng dữ liệu giả."""
    labels = tmp_path / "labels.tsv"
    labels.write_text("session\tepoch_start_time_sec\t30-sec_epoch_sleep_stage\n"
                      + "".join(f"task-rest_run-1\t{30 * i}\t{s}\n" for i, s in enumerate(STAGES)), encoding="utf-8")
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"0")
    clean = SimpleNamespace(epochs=lambda sec, n: epochs, ch_names=["C3", "O1"], sfreq=100, n_volumes=286, qc={})
    monkeypatch.setattr(process.eeg_pre, "preprocess_run", lambda *a: clean)
    monkeypatch.setattr(process.fmri_pre, "load_atlas", lambda *a: SimpleNamespace(networks=["A"] * 10 + ["B"] * 10))
    monkeypatch.setattr(process.fmri_pre, "extract_roi_timeseries", lambda *a: make_ts())
    files = {"labels": labels, "vhdr": raw, "eeg": raw, "fmri": raw}
    return process.process_run("01", "rest", 1, files, cfg, str(tmp_path / "silver"), str(tmp_path / "gold"), "")


def test_pipeline_writes_good_run_and_blocks_bad_run(monkeypatch, tmp_path, cfg):
    x = np.random.default_rng(0).normal(0, 20, size=(20, 2, 3000)).astype(np.float32)
    gold = tmp_path / "gold" / "features" / "subject=01" / f"{RUN}.parquet"
    x_bad = x.copy()
    x_bad[3, 0, 100] = np.nan
    assert _run_process(monkeypatch, tmp_path, cfg, x_bad)["status"].startswith("quality_failed")
    assert not gold.exists()
    st = _run_process(monkeypatch, tmp_path, cfg, x)
    assert st["status"] == "ok" and gold.exists()


def test_cli_exit_code(monkeypatch, tmp_path, cfg):
    """Lệnh `make check-data` phải trả mã 0 khi dữ liệu đúng và mã 1 khi sai, để make dừng lại."""
    cfg["paths"] = {k: str(tmp_path / k) for k in ("gold", "silver", "results")}
    monkeypatch.setattr(Config, "load", classmethod(lambda cls, p: Config(cfg, tmp_path)))
    monkeypatch.setattr("sys.argv", ["quality"])
    assert main() == 1                                                        # chưa có dữ liệu
    d = tmp_path / "gold" / "features" / "subject=01"
    d.mkdir(parents=True)
    df = make_gold(cfg)
    df.to_parquet(d / f"{RUN}.parquet", index=False)
    assert main() == 0
    df.assign(eeg_C3_logpow=np.float32("nan")).to_parquet(d / f"{RUN}.parquet", index=False)
    assert main() == 1
    report = json.loads((tmp_path / "results" / "data_quality.json").read_text(encoding="utf-8"))
    assert report["passed"] is False and report["errors"] >= 1
