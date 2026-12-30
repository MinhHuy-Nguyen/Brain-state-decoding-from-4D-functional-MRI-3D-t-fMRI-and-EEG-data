"""Kiểm thử các bước dễ sai nhất: khử nhiễu AAS, căn thời gian epoch, đọc nhãn, đặc trưng."""
import numpy as np

from bsd.features import eeg_features, fmri_features
import pandas as pd

from bsd.models.data import group_folds, prepare
from bsd.preprocessing.eeg import count_vmrk_volumes, moving_template, remove_gradient_aas
from bsd.preprocessing.fmri import epoch_volume_index
from bsd.preprocessing.labels import encode, read_stage_table


def test_moving_template_constant():
    seg = np.ones((10, 2, 5))
    assert np.allclose(moving_template(seg, 3), 1)


def test_aas_removes_periodic_artifact():
    rng = np.random.default_rng(0)
    period, n_vol = 200, 60
    artifact = 1000 * np.sin(np.linspace(0, 20 * np.pi, period))
    brain = rng.normal(0, 5, (2, period * n_vol)).astype(np.float32)
    data = brain + np.tile(artifact, n_vol)[None].astype(np.float32)
    onsets = np.arange(n_vol) * period
    clean, qc = remove_gradient_aas(data.copy(), onsets, window=21)
    assert qc["gradient_rms_after"] < 0.02 * qc["gradient_rms_before"]
    assert np.corrcoef(clean[0], brain[0])[0, 1] > 0.9


def test_epoch_volume_index_hrf_shift():
    idx = epoch_volume_index(n_volumes=429, tr=2.1, epoch_sec=30, n_epochs=30, hrf_shift_sec=6)
    assert idx[0][0] == 3                       # 6 s / 2.1 s -> volume đầu tiên là 3 (t = 6.3 s)
    assert all(13 <= len(i) <= 15 for i in idx[:-1])
    flat = np.concatenate(idx)
    assert len(flat) == len(set(flat))          # không chồng lấn giữa các epoch


def test_read_stage_table_variants(tmp_path):
    a = tmp_path / "a.tsv"
    a.write_text("subject\tsession\tepoch_start_time_sec\t30-sec_epoch_sleep_stage\n"
                 "1\ttask-rest_run-1\t0\tW\n1\ttask-rest_run-1\t30\t2\n")
    b = tmp_path / "b.tsv"
    b.write_text("session\tepoch_start_time_sec\t30-sec_epoch_sleep_stage\r\n"
                 "task-sleep_run-2\t0\t(uncertain)\r\ntask-sleep_run-2\t30\t3\r\ntask-sleep_run-2\t60\t\r\n")
    da, db = read_stage_table(a), read_stage_table(b)
    assert list(da.stage) == ["W", "2"] and list(da.epoch) == [0, 1]
    assert db.stage.isna().tolist() == [True, False, True] and db.stage.iloc[1] == "3" and (db.task == "sleep").all() and (db.run == 2).all()
    y = encode(db, {"W": 0, "1": 1, "2": 2, "3": 2})
    assert np.isnan(y.iloc[0]) and y.iloc[1] == 2


def test_eeg_features_alpha_peak():
    sf, t = 100, np.arange(3000) / 100
    x = np.sin(2 * np.pi * 10 * t)[None, None, :] + 0.01 * np.random.default_rng(0).normal(size=(1, 1, 3000))
    f, names = eeg_features.epoch_features(x.astype(np.float32), sf, ["Oz"])
    assert f.shape == (1, len(names))
    assert f[0, names.index("eeg_Oz_rel_alpha")] > 0.9


def test_fmri_features_shape():
    ts = np.random.default_rng(0).normal(size=(429, 20)).astype(np.float32)
    nets = ["A"] * 10 + ["B"] * 10
    idx = epoch_volume_index(429, 2.1, 30, 30, 6)
    f, names = fmri_features.epoch_features(ts, idx, nets)
    assert f.shape == (30, len(names)) and "fmri_fc_A_B" in names


def test_count_vmrk_volumes(tmp_path):
    v = tmp_path / "x.vmrk"
    v.write_text("Brain Vision Data Exchange Marker File, Version 1.0\n[Marker Infos]\n"
                 "Mk1=New Segment,,1,1,0,20190408144337863308\nMk2=SyncStatus,Sync On,101,1,0\n"
                 "Mk3=Response,R128,71334,1,0\nMk4=Response,R128,81834,1,0\nMk5=Response,R 12,90000,1,0\n")
    assert count_vmrk_volumes(v) == 2


def test_prepare_subject_norm_toggle():
    raw = pd.DataFrame({"subject": ["01"] * 4 + ["02"] * 4, "label": [0, 1, np.nan, 2, 0, 0, 1, 2],
                        "eeg_a": [1.0, 2, 3, 4, 10, 20, 30, 40]})
    off, on = prepare(raw, ["eeg_a"], False), prepare(raw, ["eeg_a"], True)
    assert len(off) == len(on) == 7                                  # epoch không nhãn bị bỏ
    assert np.allclose(off.eeg_a, [1, 2, 4, 10, 20, 30, 40])         # tắt: giữ nguyên giá trị
    assert abs(on[on.subject == "02"].eeg_a.mean()) < 1e-5           # bật: z-score trong từng người
    assert on.eeg_a.iloc[0] < 0                                      # thống kê tính cả epoch không nhãn


def test_group_folds_disjoint_subjects():
    groups = np.repeat([f"{i:02d}" for i in range(10)], [5, 3, 8, 2, 6, 4, 7, 1, 9, 5])
    folds = group_folds(groups, 5)
    seen = []
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
        seen += list(set(groups[te]))
    assert sorted(seen) == sorted(set(groups))


def test_subsample_folds_keeps_test_subjects():
    from bsd.models.data import subsample_folds

    g = np.repeat([f"{i:02d}" for i in range(16)], 6)
    y = np.tile([0, 1, 2], 32)
    folds = group_folds(g, 4)
    for (tr0, te0), (tr, te) in zip(folds, subsample_folds(folds, y, g, 5, seed=0, n_classes=3)):
        assert np.array_equal(te, te0) and set(tr) <= set(tr0)
        assert len(np.unique(g[tr])) == 5 and not set(g[tr]) & set(g[te])
