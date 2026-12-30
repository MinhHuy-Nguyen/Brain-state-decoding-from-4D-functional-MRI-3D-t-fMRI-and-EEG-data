"""Hai tab "Đồ thị não" và "Streaming" của dashboard, đọc kết quả có sẵn trong results/bigdata/.

Số liệu do bsd/bigdata/fc_graph.py và bsd/bigdata/streaming.py ghi ra; ở đây chỉ hiển thị, không tính lại bằng Spark.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

VI = {"Wake": "Thức", "N1": "N1", "N2/N3": "N2/N3"}
YEO = {"Vis": "Thị giác (Vis)", "SomMot": "Cảm giác – vận động (SomMot)", "DorsAttn": "Chú ý lưng (DorsAttn)",
       "SalVentAttn": "Nổi bật – chú ý bụng (SalVentAttn)", "Limbic": "Viền (Limbic)",
       "Cont": "Điều khiển (Cont)", "Default": "Mặc định (Default)"}
METRIC_VI = {"within_ratio": "Tỷ lệ cạnh trong cùng mạng", "mean_r": "r trung bình"}


def _colors() -> dict:
    """Ba màu phân biệt được với người mù màu, có bước riêng cho nền tối."""
    dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    if dark:
        return {"blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "gray": "#6b6b6b", "ink": "#efefef",
                "surface": "#0e1117"}
    return {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "gray": "#b0b0b0", "ink": "#191919",
            "surface": "#ffffff"}


def pick_results(res: Path) -> Path:
    """results/bigdata; nếu 1_CHAY_TOAN_BO.bat đã chạy thì cho chọn giữa lần chạy đó và bản gốc của báo cáo."""
    new, old = res / "bigdata", res / "bigdata_goc"
    if not old.exists():
        return new
    pick = st.radio("Số liệu Đồ thị não và Streaming", ["Lần chạy mới nhất trên máy này", "Bản gốc trong báo cáo"],
                    horizontal=True)
    return new if pick.startswith("Lần") else old


@st.cache_data(show_spinner="Đang tính vị trí các vùng não...")
def _roi_xy(atlas_dir: str, n_rois: int, yeo: int) -> np.ndarray:
    """Tâm (x, y, z) mm của từng vùng Schaefer trong không gian MNI."""
    import nibabel as nib
    from bsd.preprocessing.fmri import load_atlas

    img = nib.load(load_atlas(n_rois, yeo, atlas_dir).maps)
    lab = np.asarray(img.dataobj).astype(int)
    ijk = np.argwhere(lab > 0)
    v = lab[lab > 0]
    cnt = np.bincount(v, minlength=n_rois + 1)[1:]
    c = np.stack([np.bincount(v, weights=ijk[:, k], minlength=n_rois + 1)[1:] / cnt for k in range(3)], axis=1)
    return nib.affines.apply_affine(img.affine, c)


def graph_tab(bd: Path, cfg, atlas_dir: str) -> None:
    need = [bd / f for f in ("graph_summary.json", "graph_node_metrics.csv", "graph_mean_fc.npz")]
    if not all(p.exists() for p in need):
        st.info("Chưa có kết quả đồ thị. Chạy `make graph` hoặc 1_CHAY_TOAN_BO.bat trước.")
        return
    g = json.loads(need[0].read_text(encoding="utf-8"))
    nodes_all = pd.read_csv(need[1])
    col = _colors()
    stages = list(g["stages"])

    st.write("Mỗi đỉnh là một vùng vỏ não (atlas Schaefer 200), mỗi cạnh nối hai vùng có tín hiệu fMRI dao động cùng nhau. "
             "Đồ thị của từng epoch 30 giây được Spark tính rồi ghi vào Cassandra; hình dưới là đồ thị trung bình của "
             "mỗi giai đoạn, phân tích bằng GraphFrames.")
    c = st.columns(4)
    c[0].metric("Epoch đã dựng đồ thị", f"{g['n_epochs']:,}")
    c[1].metric("Cạnh của mọi epoch", f"{g['n_edges_dynamic'] / 1e6:.2f} triệu")
    rate = g.get("cassandra_rows_per_second")
    c[2].metric("Tốc độ ghi Cassandra", f"{rate / 1000:.0f} nghìn hàng/s" if rate else "không ghi")
    c[3].metric("Cạnh giữ lại", f"{g['density']:.0%}", help="Chỉ giữ các cạnh có tương quan mạnh nhất")

    st.subheader("Đồ thị não theo giai đoạn")
    a, b = st.columns([1, 2])
    stage = a.radio("Giai đoạn", stages, format_func=lambda s: VI.get(s, s), horizontal=True)
    net = b.selectbox("Làm nổi một mạng Yeo", ["(không)"] + sorted(nodes_all.network.unique()),
                      format_func=lambda n: YEO.get(n, n))
    s = g["stages"][stage]
    nodes = nodes_all[nodes_all.stage == stage].sort_values("id").reset_index(drop=True)
    n = len(nodes)
    # Dựng lại danh sách cạnh đúng như fc_graph.py: k cạnh có z trung bình lớn nhất trong tam giác trên
    with np.load(need[2]) as z:
        mz = z[stage.replace("/", "-")]
    iu = np.triu_indices(n, 1)
    top = np.argsort(-mz)[:s["n_edges"]]
    src, dst = iu[0][top], iu[1][top]

    left, right = st.columns([3, 2])
    with left:
        try:
            xyz = _roi_xy(atlas_dir, n, cfg["fmri"]["yeo_networks"])
        except Exception as e:  # noqa: BLE001
            xyz = None
            st.warning(f"Không vẽ được đồ thị vì không đọc được atlas: {e}")
        if xyz is not None:
            nw = nodes.network.to_numpy()
            nodes["x"], nodes["y"] = xyz[:, 0], xyz[:, 1]
            nodes["mạng"] = nodes.network.map(lambda v: YEO.get(v, v))
            hot_n = np.ones(n, bool) if net == "(không)" else nw == net
            nodes["nổi"] = hot_n
            hot_e = np.zeros(len(src), bool) if net == "(không)" else (nw[src] == net) & (nw[dst] == net)
            e = pd.DataFrame({"x": xyz[src, 0], "y": xyz[src, 1], "x2": xyz[dst, 0], "y2": xyz[dst, 1], "nổi": hot_e})
            # cùng tỷ lệ mm trên hai trục để hình não không bị méo
            X = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-80, 80]))
            Y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-115, 85]))
            edges = (alt.Chart(e.sort_values("nổi")).mark_rule(tooltip=None).encode(
                x=X, y=Y, x2="x2:Q", y2="y2:Q",
                color=alt.condition("datum['nổi']", alt.value(col["blue"]), alt.value(col["gray"])),
                opacity=alt.condition("datum['nổi']", alt.value(0.75), alt.value(0.5)),
                strokeWidth=alt.condition("datum['nổi']", alt.value(1.4), alt.value(0.7))))
            pts = (alt.Chart(nodes.sort_values("nổi")).mark_circle(opacity=1, stroke=col["surface"], strokeWidth=1).encode(
                x=X, y=Y,
                size=alt.Size("degree:Q", scale=alt.Scale(domain=[0, int(nodes_all.degree.max())], range=[25, 420]),
                              legend=None),
                color=alt.condition("datum['nổi']", alt.value(col["blue"]), alt.value(col["gray"])),
                tooltip=[alt.Tooltip("roi_name:N", title="vùng"), "mạng:N", alt.Tooltip("degree:Q", title="bậc"),
                         alt.Tooltip("pagerank:Q", format=".2f", title="PageRank"),
                         alt.Tooltip("triangles:Q", title="tam giác")]))
            st.altair_chart((edges + pts).properties(width=480, height=600).configure_view(strokeWidth=0),
                            use_container_width=False)
            st.caption("Nhìn từ trên xuống: phía trước ở trên, bán cầu trái ở bên trái. Đỉnh càng to thì càng nhiều cạnh. Rê chuột vào một đỉnh để xem tên vùng.")
    with right:
        st.metric("Số cạnh", s["n_edges"], help=f"Trung bình của {s['n_epochs']} epoch")
        st.metric("Cạnh nằm trong cùng một mạng Yeo", f"{s['within_network_edge_ratio']:.1%}")
        st.metric("Tam giác", f"{s['triangles']:,}", help=f"{s['triangles_3_networks']} tam giác nối 3 mạng khác nhau")
        st.write("**5 vùng trung tâm nhất (PageRank)**")
        t5 = nodes.nlargest(5, "pagerank")[["roi_name", "network", "degree", "pagerank"]]
        t5["roi_name"] = t5.roi_name.str.replace("7Networks_", "")
        st.dataframe(t5.rename(columns={"roi_name": "vùng", "network": "mạng", "degree": "bậc", "pagerank": "PageRank"})
                     .round(2), hide_index=True)

    st.subheader("So sánh ba giai đoạn")
    deg = pd.DataFrame([{"giai đoạn": VI.get(k, k), "mạng": m, "bậc trung bình": v}
                        for k in stages for m, v in g["stages"][k]["degree_by_network"].items()])
    order = [VI.get(k, k) for k in stages]
    st.write("Bậc trung bình của các vùng trong mỗi mạng Yeo")
    st.altair_chart(alt.Chart(deg).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("mạng:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("giai đoạn:N", sort=order, scale=alt.Scale(paddingInner=0.12)),
        y=alt.Y("bậc trung bình:Q"),
        color=alt.Color("giai đoạn:N", sort=order, scale=alt.Scale(domain=order, range=[col["blue"], col["aqua"], col["orange"]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["mạng", "giai đoạn", alt.Tooltip("bậc trung bình:Q", format=".2f")]).properties(height=280),
        use_container_width=True)
    st.dataframe(pd.DataFrame({VI.get(k, k): {
        "Epoch": v["n_epochs"], "r trung bình (mọi cặp vùng)": round(v["mean_r_all_edges"], 3),
        "Tỷ lệ cạnh trong cùng mạng": round(v["within_network_edge_ratio"], 3),
        "Cộng đồng có từ 5 vùng (LPA)": v["n_communities_size_ge5"],
        "Khớp cộng đồng với mạng Yeo (ARI)": round(v["ari_communities_vs_yeo7"], 3),
        "Tam giác nối 3 mạng": v["triangles_3_networks"]} for k, v in g["stages"].items()}))

    rows = []
    for k, v in g["per_subject_tests"].items():
        m, pair = k.split(": ")
        p, q = pair.split(" vs ")
        rows.append({"chỉ số": METRIC_VI.get(m, m), "so sánh": f"{VI.get(p, p)} và {VI.get(q, q)}", "số người": v["n_subjects"],
                     "TB giai đoạn 1": v["mean_a"], "TB giai đoạn 2": v["mean_b"], "p (Wilcoxon)": v["wilcoxon_p"]})
    t = pd.DataFrame(rows)
    st.write("**Khác biệt có lặp lại ở từng người không?** (kiểm định Wilcoxon theo cặp)")
    st.dataframe(t, hide_index=True)
    sig = t[t["p (Wilcoxon)"] < 0.05]
    if sig.empty:
        st.info(f"Không cặp nào đạt p < 0,05 (nhỏ nhất: {t['p (Wilcoxon)'].min():.3f}). Các khác biệt ở trên chỉ mô tả "
                "đồ thị trung bình, chưa đủ bằng chứng để kết luận cho từng người.")
    else:
        st.info(f"{len(sig)}/{len(t)} phép so sánh có p < 0,05 (chưa hiệu chỉnh cho nhiều phép so sánh).")


def streaming_tab(bd: Path, names: list[str]) -> None:
    fj, fp = bd / "streaming.json", bd / "streaming_predictions.csv"
    if not (fj.exists() and fp.exists()):
        st.info("Chưa có kết quả streaming. Chạy `make stream` hoặc 1_CHAY_TOAN_BO.bat trước.")
        return
    m = json.loads(fj.read_text(encoding="utf-8"))
    p = pd.read_csv(fp, dtype={"subject": str})
    p["subject"] = p.subject.str.zfill(2)
    col = _colors()
    vi = [VI.get(x, x) for x in names]

    st.write(f"Epoch EEG của {len(m['holdout_subjects'])} người không dùng để huấn luyện (sub-"
             f"{', sub-'.join(m['holdout_subjects'])}) được phát lại vào HDFS. Spark Structured Streaming đọc, dự đoán "
             "giai đoạn ngủ rồi ghi vào Cassandra.")
    c = st.columns(5)
    c[0].metric("Epoch đã dự đoán", f"{m['predictions']}/{m['epochs_sent']}")
    c[1].metric("Độ trễ trung vị", f"{m['latency_ms_p50'] / 1000:.1f} s", help="Từ lúc epoch được ghi đến khi dự đoán đã nằm trong Cassandra")
    c[2].metric("Độ trễ phân vị 95", f"{m['latency_ms_p95'] / 1000:.1f} s")
    c[3].metric("Thông lượng", f"{m['throughput_epochs_per_second']:.1f} epoch/s",
                help=f"Tốc độ phát đặt là {m['replay_epochs_per_second']} epoch/s; ngoài thực tế mỗi người chỉ có 1 epoch / 30 s")
    c[4].metric("Macro-F1 trực tuyến", f"{m['online_macro_f1']:.3f}", help=f"Cohen's kappa {m['online_kappa']:.3f}, {m['n_labeled']} epoch có nhãn")

    st.subheader("Dự đoán trực tuyến so với chuyên gia")
    a, b = st.columns(2)
    sub = a.selectbox("Người", sorted(p.subject.unique()), key="stream_sub")
    ps = p[p.subject == sub]
    keys = sorted(ps.run_key.unique(), key=lambda k: (not k.startswith("sleep"), k))
    run = b.selectbox("Run", keys, format_func=lambda k: k.replace("-", " run-"), key="stream_run")
    q = ps[ps.run_key == run].set_index("epoch").sort_index()
    q = q.reindex(range(int(q.index.max()) + 1))
    # Mỗi epoch dài 30 s: lặp lại điểm cuối để bậc thang phủ hết epoch cuối cùng
    lab = lambda v: vi[int(v)] if pd.notna(v) else None                                   # noqa: E731
    long = pd.concat([pd.DataFrame({"phút": np.arange(len(q) + 1) * 0.5, "nguồn": src,
                                    "mã": (lambda s: np.append(s, s[-1]))(q[k].to_numpy(float))})
                      for src, k in (("chuyên gia", "true_label"), ("dự đoán", "predicted"))])
    long["giai đoạn"] = long["mã"].map(lab)
    # tách nhẹ hai đường để không che nhau khi trùng
    long["y"] = -long["mã"] + long["nguồn"].map({"chuyên gia": 0.05, "dự đoán": -0.05})
    expr = " : ".join(f"datum.value == {-i} ? '{v}'" for i, v in enumerate(vi)) + " : ''"
    st.altair_chart(alt.Chart(long).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=alt.X("phút:Q", title="phút trong run", scale=alt.Scale(nice=False)),
        y=alt.Y("y:Q", title=None, scale=alt.Scale(domain=[-len(vi) + 0.7, 0.3]),
                axis=alt.Axis(values=[-i for i in range(len(vi))], labelExpr=expr)),
        color=alt.Color("nguồn:N", scale=alt.Scale(domain=["chuyên gia", "dự đoán"], range=[col["orange"], col["blue"]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["nguồn", "phút", "giai đoạn"]).properties(height=240), use_container_width=True)
    ok = q.true_label.notna() & q.predicted.notna()
    if ok.any():
        st.write(f"Khớp chuyên gia ở run này: {(q.true_label == q.predicted)[ok].mean():.1%} trên {int(ok.sum())} epoch có nhãn.")

    left, right = st.columns(2)
    with left:
        st.subheader("Phân bố độ trễ")
        d = pd.DataFrame({"giây": p.latency_ms / 1000})
        peak = int((d["giây"] // 0.5).value_counts().max())      # chừa chỗ phía trên cho nhãn trung vị
        h = alt.Chart(d).mark_bar(color=col["blue"], cornerRadiusEnd=3, binSpacing=2).encode(
            x=alt.X("giây:Q", bin=alt.Bin(step=0.5), title="độ trễ đầu-cuối (giây)"),
            y=alt.Y("count():Q", title="số epoch", scale=alt.Scale(domainMax=1.18 * peak)),
            tooltip=[alt.Tooltip("giây:Q", bin=alt.Bin(step=0.5), title="giây"), alt.Tooltip("count():Q", title="số epoch")])
        med = pd.DataFrame({"x": [m["latency_ms_p50"] / 1000], "t": [f"trung vị {m['latency_ms_p50'] / 1000:.1f} s"]})
        line = alt.Chart(med).mark_rule(color=col["ink"], strokeDash=[4, 3]).encode(x="x:Q")
        txt = alt.Chart(med).mark_text(align="left", dx=5, baseline="top", color=col["ink"]).encode(x="x:Q", y=alt.value(2), text="t")
        st.altair_chart((h + line + txt).properties(height=260), use_container_width=True)
    with right:
        st.subheader("Ảnh hưởng của trigger")
        tr = []
        for f in sorted(bd.glob("streaming_trigger*.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            for k, name in (("latency_ms_p50", "trung vị"), ("latency_ms_p95", "phân vị 95")):
                tr.append({"trigger": j["trigger"].replace("seconds", "s"), "mức": name, "độ trễ (giây)": j[k] / 1000})
        if tr:
            base = alt.Chart(pd.DataFrame(tr)).encode(
                x=alt.X("trigger:N", title="chu kỳ micro-batch", axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("mức:N", sort=["trung vị", "phân vị 95"]), y="độ trễ (giây):Q",
                tooltip=["trigger", "mức", alt.Tooltip("độ trễ (giây):Q", format=".2f")])
            st.altair_chart((base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("mức:N", sort=["trung vị", "phân vị 95"],
                                scale=alt.Scale(domain=["trung vị", "phân vị 95"], range=[col["blue"], col["aqua"]]),
                                legend=alt.Legend(orient="top", title=None)))
                + base.mark_text(dy=-7, color=col["ink"]).encode(text=alt.Text("độ trễ (giây):Q", format=".1f")))
                .properties(height=260), use_container_width=True)
            st.caption("Thí nghiệm riêng (`make tuning`) với 1 người, 130 epoch; không chạy lại trong 1_CHAY_TOAN_BO.bat.")
        else:
            st.info("Chưa có thí nghiệm trigger. Chạy `make tuning`.")

    if m.get("cassandra_latest_5"):
        st.subheader("Bản ghi đọc lại từ Cassandra")
        st.write(f"5 epoch cuối của sub-{m['holdout_subjects'][0]}, sleep run-1, bảng `predictions`")
        t = pd.DataFrame(m["cassandra_latest_5"])
        t["true_label"] = t.true_label.map(lab)
        t["predicted_name"] = t.predicted_name.map(lambda v: VI.get(v, v))
        st.dataframe(t.rename(columns={"predicted_name": "dự đoán", "p_wake": "p(Thức)", "p_n1": "p(N1)", "p_n2n3": "p(N2/N3)",
                                       "true_label": "chuyên gia", "latency_ms": "chờ xử lý (ms)"}).round(3), hide_index=True)
        st.caption("\"Chờ xử lý\" chỉ tính đến khi micro-batch bắt đầu, nên nhỏ hơn độ trễ đầu-cuối ở trên.")
