"""Xử lý một run (đơn vị công việc nhỏ nhất của pipeline phân tán).

Một run = 1 file EEG + 1 file fMRI 4D + phần nhãn tương ứng. Các run độc lập nhau nên
Dask/Spark có thể chạy song song hoàn toàn (embarrassingly parallel).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bsd.features import eeg_features, fmri_features
from bsd.preprocessing import eeg as eeg_pre
from bsd.preprocessing import fmri as fmri_pre
from bsd.preprocessing.labels import encode, read_stage_table
from bsd.quality import check_gold_run, errors, load_contract


def process_run(subject: str, task: str, run: int, files: dict, cfg_raw: dict,
                silver: str, gold: str, atlas_dir: str) -> dict:
    """Chạy toàn bộ chuỗi tiền xử lý + trích đặc trưng cho một run. Trả về thống kê thời gian."""
    t0 = time.time()
    name = f"sub-{subject}_task-{task}_run-{run}"
    ecfg, fcfg, lcfg = cfg_raw["eeg"], cfg_raw["fmri"], cfg_raw["labels"]
    stats = {"subject": subject, "task": task, "run": run, "pid": os.getpid()}

    labels = read_stage_table(files["labels"])
    labels = labels[(labels.task == task) & (labels.run == run)].sort_values("epoch")
    n_epochs = int(labels.epoch.max()) + 1 if len(labels) else 0
    if n_epochs == 0:
        return {**stats, "status": "no_labels"}

    # ---- EEG ----
    t = time.time()
    clean = eeg_pre.preprocess_run(files["vhdr"], ecfg["l_freq"], ecfg["h_freq"],
                                   ecfg["target_sfreq"], ecfg["bcg_correction"])
    ep = clean.epochs(lcfg["epoch_sec"], n_epochs)
    eeg_ch = [c for c in clean.ch_names]
    xe, eeg_names = eeg_features.epoch_features(ep, clean.sfreq, eeg_ch)
    stats["t_eeg"] = time.time() - t

    # ---- fMRI ----
    t = time.time()
    atlas = fmri_pre.load_atlas(fcfg["n_rois"], fcfg["yeo_networks"], atlas_dir)
    ts = fmri_pre.extract_roi_timeseries(files["fmri"], atlas, fcfg["tr"],
                                         fcfg["high_pass"], fcfg["low_pass"])
    vidx = fmri_pre.epoch_volume_index(ts.shape[0], fcfg["tr"], lcfg["epoch_sec"], n_epochs,
                                       fcfg["hrf_shift_sec"])
    xf, fmri_names = fmri_features.epoch_features(ts, vidx, atlas.networks, fcfg["full_connectivity"])
    # Kiểm tra căn thời gian: volume i của fMRI được giả định thu tại i·TR tính từ R128 đầu tiên.
    # Nếu file fMRI (bản đã tiền xử lý) có số volume khác số R128 của lần quét (vd. sub-18 sleep
    # run-1: 274 so với 429 — nhóm tác giả đã bỏ bớt volume) thì không biết volume nào bị bỏ,
    # nên đặc trưng fMRI của run đó bị đặt NaN (mô hình coi là thiếu) thay vì dùng sai thời điểm.
    vmrk = Path(files.get("vmrk") or Path(files["vhdr"]).with_suffix(".vmrk"))
    n_scan = eeg_pre.count_vmrk_volumes(vmrk) if vmrk.exists() else clean.n_volumes
    clean.qc.update(n_volumes_scan=int(n_scan), n_volumes_fmri=int(ts.shape[0]),
                    fmri_aligned=bool(ts.shape[0] == n_scan),
                    eeg_truncated=bool(clean.n_volumes < n_scan))
    if ts.shape[0] != n_scan:
        xf[:] = np.nan
    stats["t_fmri"] = time.time() - t

    # ---- Silver: dữ liệu trung gian (cho học sâu & kiểm tra) ----
    sdir = Path(silver) / f"sub-{subject}"
    sdir.mkdir(parents=True, exist_ok=True)
    np.save(sdir / f"{name}_eeg-epochs.npy", ep.astype(np.float16))
    pd.DataFrame(ts, columns=[f"roi{i:03d}" for i in range(ts.shape[1])]).to_parquet(
        sdir / f"{name}_roi-timeseries.parquet", index=False)
    (sdir / f"{name}_qc.json").write_text(json.dumps(clean.qc, indent=1))

    # ---- Gold: bảng đặc trưng, mỗi hàng 1 epoch ----
    n = min(len(xe), len(xf))
    lab = labels.set_index("epoch").reindex(range(n))
    df = pd.DataFrame({
        "subject": subject, "task": task, "run": run, "epoch": np.arange(n),
        "stage_raw": lab["stage_raw"].astype("string").values,
        # luôn float64 + string để mọi file Parquet có cùng schema (Spark đòi hỏi điều này)
        "label": encode(lab.reset_index(), lcfg["mapping"]).astype("float64").values,
    })
    feats = pd.DataFrame(np.concatenate([xe[:n], xf[:n]], axis=1), columns=eeg_names + fmri_names)
    df = pd.concat([df, feats], axis=1)
    clean.qc.update(n_label_epochs=int(n_epochs), n_eeg_epochs=int(len(xe)), n_gold_epochs=int(n))
    (sdir / f"{name}_qc.json").write_text(json.dumps(clean.qc, indent=1))
    # Cổng chất lượng: run vi phạm hợp đồng dữ liệu (configs/data_contract.yaml) không được ghi vào Gold.
    # Trả về trạng thái thay vì ném lỗi vì xử lý lại cùng dữ liệu sẽ sai y như cũ (Dask đặt retries=1).
    gold_df = df.drop(columns=["subject"])
    bad = errors(check_gold_run(gold_df, name, cfg_raw, load_contract(), clean.qc))
    if bad:
        return {**stats, "status": "quality_failed: " + "; ".join(f"{i.check}: {i.message}" for i in bad)}
    gdir = Path(gold) / "features" / f"subject={subject}"
    gdir.mkdir(parents=True, exist_ok=True)
    gold_df.to_parquet(gdir / f"{name}.parquet", index=False)

    stats.update(status="ok", n_epochs=n, n_labeled=int(df.label.notna().sum()),
                 n_features=feats.shape[1], t_total=time.time() - t0,
                 bytes_in=sum(Path(files[k]).stat().st_size for k in ("eeg", "fmri")),
                 bytes_out=sum(p.stat().st_size for p in sdir.glob(f"{name}*")) +
                 (gdir / f"{name}.parquet").stat().st_size, **clean.qc)
    return stats
