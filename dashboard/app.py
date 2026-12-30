"""Dashboard Streamlit: kết quả giải mã trạng thái não.

    streamlit run dashboard/app.py -- --config configs/pilot.yaml
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bsd.config import Config  # noqa: E402
from bigdata_tabs import graph_tab, pick_results, streaming_tab  # noqa: E402

cfg_path = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else ROOT / "configs/pilot.yaml"
cfg = Config.load(cfg_path, root=ROOT)
RES = cfg.path("results")
NAMES = cfg["labels"]["names"]

st.set_page_config(page_title="Giải mã trạng thái não: fMRI + EEG", layout="wide")
st.title("Giải mã trạng thái não bộ từ fMRI 4D và EEG")
st.caption(f"Dữ liệu OpenNeuro {cfg.dataset_id} · lớp: {', '.join(NAMES)}")

BD = pick_results(RES)
tab1, tab2, tab3, tab_graph, tab_stream, tab4 = st.tabs(
    ["So sánh mô hình", "Hypnogram theo người", "Vùng não quan trọng", "Đồ thị não", "Streaming", "Hệ thống & mở rộng"])

with tab1:
    mc = RES / "model_comparison.csv"
    if mc.exists():
        df = pd.read_csv(mc)
        m = json.loads((RES / "metrics.json").read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Epoch có nhãn", m["n_epochs"])
        c2.metric("Số người", m["n_subjects"])
        c3.metric("Macro-F1 tốt nhất", f"{m['best_scores']['macro_f1']:.3f}")
        c4.metric("Macro-F1 ngẫu nhiên (hoán vị)", f"{m['chance_macro_f1']:.3f}")
        st.write(f"Mô hình tốt nhất: **{m['best']}** · p hoán vị = {m['permutation_test']['p_value']:.3f}")
        st.bar_chart(df.pivot_table(index="model", columns="features", values="macro_f1"),
                     stack=False)   # cột cạnh nhau: cộng dồn macro-F1 không có nghĩa
        st.dataframe(df.round(3), use_container_width=True)
        cm = pd.DataFrame(m["confusion_matrix_best"], index=[f"thật: {n}" for n in NAMES],
                          columns=[f"dự đoán: {n}" for n in NAMES])
        st.subheader("Ma trận nhầm lẫn (mô hình tốt nhất)")
        st.dataframe(cm)
        for f, label in (("deep_metrics.json", "Học sâu (PyTorch)"), ("spark_mllib_metrics.json", "Spark MLlib")):
            if (RES / f).exists():
                st.subheader(label)
                st.json(json.loads((RES / f).read_text()))
    else:
        st.info("Chưa có kết quả. Chạy `python -m bsd.models.train` trước.")

with tab2:
    pp = RES / "predictions.parquet"
    if pp.exists():
        p = pd.read_parquet(pp)
        s = st.selectbox("Người", sorted(p.subject.unique()))
        ps = p[p.subject == s]
        runs = ps[["task", "run"]].drop_duplicates().sort_values(["task", "run"])
        r = st.selectbox("Run", [f"{t} run-{n}" for t, n in runs.itertuples(index=False)])
        t_sel, n_sel = r.split(" run-")
        q = ps[(ps.task == t_sel) & (ps.run == int(n_sel))].sort_values("epoch")
        # trục thời gian thật trong run: epoch e bắt đầu ở phút 0,5·e (epoch không có nhãn để trống)
        q = q.set_index(q.epoch * 0.5).reindex(np.arange(q.epoch.max() + 1) * 0.5)
        q.index.name = "phút"
        st.write("Giai đoạn ngủ theo thời gian trong run (0 = Thức, 1 = N1, 2 = N2/N3)")
        st.line_chart(q[["label", "pred"]].rename(columns={"label": "chuyên gia", "pred": "mô hình"}))
        st.write(f"Độ chính xác của run này: {(q.label == q.pred)[q.label.notna()].mean():.1%} · "
                 f"của người này: {(ps.label == ps.pred).mean():.1%}")
    else:
        st.info("Chưa có dự đoán.")

with tab3:
    fi = RES / "feature_importance.csv"
    if fi.exists():
        imp = pd.read_csv(fi)
        imp["phương thức"] = np.where(imp.feature.str.startswith("eeg_"), "EEG", "fMRI")
        st.write("Tỷ trọng độ quan trọng (gain LightGBM) theo phương thức")
        st.bar_chart(imp.groupby("phương thức").gain.sum())
        st.dataframe(imp.head(30), use_container_width=True)
        roi = imp[imp.feature.str.match(r"fmri_roi\d+_")].copy()
        if len(roi):
            roi["roi"] = roi.feature.str.extract(r"roi(\d+)_")[0].astype(int)
            agg = roi.groupby("roi").gain.sum()
            try:
                from nilearn import plotting
                from nilearn.image import new_img_like
                from bsd.preprocessing.fmri import load_atlas
                import nibabel as nib
                a = load_atlas(cfg["fmri"]["n_rois"], cfg["fmri"]["yeo_networks"], str(ROOT / "data/atlas"))
                lab = nib.load(a.maps)
                data = np.zeros(lab.shape)
                arr = np.asarray(lab.dataobj)
                for r, g in agg.items():
                    data[arr == r + 1] = g
                fig = plotting.plot_stat_map(new_img_like(lab, data / data.max()), display_mode="z",
                                             cut_coords=6, title="Độ quan trọng theo vùng (Schaefer 200)")
                st.pyplot(fig.frame_axes.figure)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Không vẽ được bản đồ não: {e}")
    else:
        st.info("Chưa có độ quan trọng đặc trưng.")

with tab_graph:
    graph_tab(BD, cfg, str(ROOT / "data/atlas"))

with tab_stream:
    streaming_tab(BD, NAMES)

with tab4:
    sc = RES / "scaling.csv"
    if sc.exists():
        s = pd.read_csv(sc)
        st.subheader("Strong scaling theo số worker Dask")
        st.line_chart(s.set_index("n_workers")[["speedup"]].assign(lý_tưởng=s.n_workers.values))
        st.dataframe(s.round(2), use_container_width=True)
    pm = RES / "pipeline_metrics.parquet"
    if pm.exists():
        m = pd.read_parquet(pm)
        m = m[m.status == "ok"]
        st.subheader("Thống kê pipeline")
        c1, c2, c3 = st.columns(3)
        # Log của lần chạy đầu bị mất khi pipeline dừng giữa chừng, nên bảng này có thể thiếu run. Tổng dung lượng
        # thô vì thế lấy từ danh mục BIDS cho đúng các run đã xử lý (alignment_check.csv có đủ mọi run).
        raw_gb, n_runs = m.bytes_in.sum() / 1e9, len(m)
        catalog, done = RES / "bigdata" / f"bids_runs_{cfg.dataset_id}.csv", RES / "alignment_check.csv"
        if catalog.exists() and done.exists():
            b = pd.read_csv(catalog, dtype={"subject": str})
            b["key"] = "sub-" + b.subject.str.zfill(2) + "_task-" + b.task + "_run-" + b.run.astype(str)
            b = b[b.key.isin(pd.read_csv(done).run)]
            if len(b) > n_runs:
                raw_gb, n_runs = (b.fmri_processed_bytes.sum() + b.eeg_bytes.sum()) / 1e9, len(b)
        c1.metric("Dữ liệu thô đã xử lý", f"{raw_gb:.1f} GB", help=f"{n_runs} run (EEG + fMRI đã tiền xử lý)")
        c2.metric("Số run đã xử lý", n_runs)
        c3.metric("Giảm dung lượng", f"{m.bytes_in.sum() / m.bytes_out.sum():.0f}×", help="tính trên các run có log")
        if len(m) < n_runs:
            st.caption(f"Bảng dưới chỉ có log chi tiết của {len(m)}/{n_runs} run: log của phần chạy trước lần dừng "
                       "giữa chừng không được lưu lại.")
        st.dataframe(m[["subject", "task", "run", "n_epochs", "t_eeg", "t_fmri", "t_total",
                        "gradient_rms_before", "gradient_rms_after", "heart_rate_bpm"]].round(1))
    al = RES / "alignment_check.csv"
    if al.exists():
        a = pd.read_csv(al)
        st.subheader("Kiểm tra căn thời gian EEG–fMRI")
        st.write(f"{int((~a.fmri_aligned).sum())}/{len(a)} run có số volume fMRI khác số R128 của lần quét "
                 "(fMRI của các run này bị đặt NaN).")
        st.dataframe(a[(~a.fmri_aligned) | (a.n_volumes_in_eeg < a.n_volumes_scan)])
