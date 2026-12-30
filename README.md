# Giải mã trạng thái não bộ từ fMRI 4D (3D+t) và EEG

Đồ án môn **Công nghệ phân tích dữ liệu lớn** (đề tài 17). Hệ thống tải dữ liệu EEG–fMRI ghi đồng thời từ
OpenNeuro, xử lý phân tán bằng Dask và PySpark, lưu theo mô hình data lake Bronze/Silver/Gold trên **HDFS**,
quản lý danh mục, đặc trưng, đồ thị và kết quả dự đoán trong **Apache Cassandra**, rồi phân loại trạng thái não
**Thức / N1 / N2-N3** cho từng epoch 30 giây (theo lô bằng MLlib/LightGBM/PyTorch và theo luồng bằng
**Spark Structured Streaming**), kèm phân tích **đồ thị kết nối chức năng** bằng **GraphFrames**.

Theo *Yêu cầu thuyết trình* của môn, hệ sinh thái của đề tài gồm: PySpark (tích hợp Arrow/NiBabel), Apache Cassandra,
HDFS và công cụ thu thập dữ liệu chuẩn BIDS. Phần này nằm ở `bsd/bigdata/`, `bsd/ingest/bids_crawler.py`,
`configs/bigdata.yaml`, `docker-compose.bigdata.yml` (xem mục **Hệ sinh thái dữ liệu lớn** bên dưới).

## Dữ liệu

[OpenNeuro ds003768](https://openneuro.org/datasets/ds003768) – *Simultaneous EEG and fMRI signals
during sleep from humans* (Gu et al., Penn State), giấy phép CC0.

| Thành phần | Chi tiết (đã kiểm tra trực tiếp trên S3) |
| --- | --- |
| Người tham gia | 33 |
| Tổng dung lượng | 312,9 GB, trong đó 217 GB là fMRI đã tiền xử lý (MNI 2 mm) ở `sourcedata/fMRI_processed_file_1`, 92,6 GB dữ liệu thô `sub-*` |
| EEG | BrainVision, 32 kênh (30 EEG + EOG + ECG), **5 kHz thô, còn nguyên nhiễu gradient MRI** (file JSON ghi 250 Hz là sai) |
| fMRI | 3T Siemens, TR 2,1 s, 429 volume/run 15 phút; bản processed 91×109×91×429 |
| Nhãn | `sourcedata/sub-XX-sleep-stage.tsv`, 1 nhãn / 30 s do chuyên gia chấm |
| Phân bố nhãn (33 người) | W 3.344 · N1 2.148 · N2 1.325 · **N3 chỉ 42** · không chấm được ~130 |

Vì N3 quá hiếm nên gộp N3 vào N2 → bài toán 3 lớp (`configs/*.yaml → labels.mapping`).

## Kiến trúc

```
OpenNeuro S3 ──(HTTPS, không cần tài khoản)──► Bronze: BIDS thô (data/bronze)
      │                                              │  1 task Dask / run
      ▼                                              ▼
 bsd.ingest.s3 (tải theo người,          bsd.pipeline.process.process_run
 song song 4 luồng, kiểm tra kích thước)   ├─ EEG: AAS gradient (R128) → hạ mẫu 250 Hz → AAS tim (ECG)
                                           │        → lọc 0,5–40 Hz → tham chiếu TB → 100 Hz → epoch 30 s
                                           └─ fMRI: atlas Schaefer 200 vùng → lọc 0,01–0,1 Hz → z-score
                                                     → dịch HRF 6 s → epoch 30 s
                                              │
                         Silver (data/silver): chuỗi ROI .parquet, epoch EEG .npy, QC .json
                         Gold   (data/gold/features/subject=XX/*.parquet): 1 hàng = 1 epoch, 809 đặc trưng (372 EEG + 437 fMRI)
                                              │
              ┌───────────────────────────────┼───────────────────────────────┐
   bsd.models.train (sklearn/LightGBM)  bsd.models.spark_mllib        bsd.models.deep (PyTorch)
   EEG / fMRI / kết hợp sớm & muộn       Spark đọc thẳng Parquet        CNN 1D EEG + MLP fMRI
              └───────────────────────────────┴──────────► results/ ──► dashboard/app.py (Streamlit)
```

Dữ liệu được **thu gọn rất mạnh** qua mỗi tầng: một run fMRI 1 GB (nén) → 1,6 GB trong RAM → chuỗi
ROI 429×200 ≈ 0,3 MB. Nhờ đó toàn bộ bảng đặc trưng 33 người chỉ vài chục MB và có thể huấn luyện
trên laptop, còn phần nặng (tiền xử lý) chạy song song trên cụm.

## Chạy nhanh trên Windows: chỉ cần nhấp đúp

Cài [Docker Desktop](https://www.docker.com/products/docker-desktop/) một lần, **giải nén** file zip, rồi vào thư mục
`brain-state-decoding` và nhấp đúp:

| File | Việc làm |
| --- | --- |
| `1_CHAY_TOAN_BO.bat` | Tự mở Docker, bật HDFS + Cassandra, đẩy dữ liệu lên HDFS rồi chạy `make bigdata-all` (nạp Cassandra, crawler, đồ thị, streaming) |
| `2_MO_DASHBOARD.bat` | Mở dashboard ở http://localhost:8501 từ số liệu có sẵn trong `results/`; không cần chạy file 1 trước. Có tab Đồ thị não và Streaming; sau khi chạy file 1 thì chọn được giữa lần chạy mới và bản gốc trong báo cáo |
| `3_DUNG.bat` | Tắt tất cả; giữ lại `results/` và dữ liệu Cassandra |

- Lần đầu cần mạng để tải ảnh Docker (nên trống khoảng 20 GB đĩa). Từ lần sau chạy được cả khi mất mạng:
  bước crawler BIDS cần mạng nên sẽ báo "BỎ QUA", các bước khác vẫn chạy.
- Máy nên có từ 16 GB RAM. Khi Docker được cấp dưới 13 GB (mặc định của Docker trên Windows là một nửa RAM máy),
  file 1 tự giảm bộ nhớ: Cassandra 1 GB, Spark driver 2,5 GB và 2 luồng; kết quả như nhau.
- File 1 ghi đè `results/bigdata/` bằng số đo trên máy của bạn. Bản gốc dùng trong báo cáo được chép một lần sang
  `results/bigdata_goc/` trước khi chạy.
- Nếu Windows hiện "Windows protected your PC", chọn **More info → Run anyway** (file `.bat` tải từ mạng chưa ký số).

Các lệnh ở những mục dưới vẫn dùng được như cũ.

## Cài đặt & chạy

```bash
pip install -r requirements.txt          # Python 3.10+; Spark cần Java 17+
# (phiên bản chính xác đã dùng cho RESULTS.md: requirements-lock.txt)
make test                                # kiểm thử đơn vị
make pipeline                            # tải + xử lý 3 người pilot (≈17 GB tải về, ~9 phút với 2 worker)
# Chạy tiếp sau sự cố: python -m bsd.pipeline.run --subjects ... --resume --no-keep-raw --max-buffered 3
make check-data                          # kiểm tra chất lượng Silver/Gold; dữ liệu sai thì dừng
make train                               # so sánh mô hình, kiểm định hoán vị
make learning-curve CONFIG=configs/full32.yaml   # macro-F1 theo số người huấn luyện
make spark                               # Spark MLlib, 8 fold theo người
make deep                                # PyTorch: eeg, fmri, fusion (25 epoch, đổi bằng EPOCHS=...)
make baseline                            # kiểm tra rò rỉ: mô hình chỉ biết loại run rest/sleep
make scaling                             # đo speedup 1/2/3 worker
make dashboard                           # http://localhost:8501
```

### Tái lập đúng kết quả trong RESULTS.md (không cần tải dữ liệu)

`RESULTS.md` được sinh từ `configs/full32.yaml` (32 người, bỏ sub-17, tối đa 3 run ngủ/người, GroupKFold 8 fold,
30 hoán vị, PyTorch 25 epoch, không chuẩn hóa theo người) và thí nghiệm loại bỏ `configs/full32_subjnorm.yaml`
(giống hệt nhưng chuẩn hóa z theo người). Hai config đọc thẳng dữ liệu đã xử lý trong `data_snapshot/`:

```bash
make reproduce        # = make check-data train baseline learning-curve spark deep CONFIG=configs/full32.yaml
                      #   + make train spark deep CONFIG=configs/full32_subjnorm.yaml  (-> results/subject_norm/)
```

- `train`, `baseline`, `spark`, `learning-curve` chỉ cần `data_snapshot/gold/` (~85 MB, **có trong zip**).
- Phần đồ thị (`make graph`) cần thêm chuỗi ROI `data_snapshot/silver/*/*_roi-timeseries.parquet` (~70 MB, **có trong zip**).
- `deep` cần thêm các epoch EEG thô `data_snapshot/silver/*/*.npy` (~680 MB), **không có trong zip** vì quá lớn; thiếu chúng
  thì chỉ `deep` không chạy được, các lệnh khác vẫn chạy.
- Kết quả ghi đè `results/`. Nếu chạy lại pipeline từ đầu sẽ phải tải ~168 GB từ S3.
- `data_snapshot/gold` đã được vá bằng `make patch-alignment CONFIG=configs/full32.yaml` (fMRI của 2 run sub-18 = NaN);
  không cần chạy lại.

Không có `make`: thay bằng `PYTHONPATH=. python -m bsd.pipeline.run --config configs/pilot.yaml`, v.v.

### Chạy đủ 33 người trên cụm

```bash
docker compose up -d --scale worker=4    # scheduler + 4 worker + dashboard
docker compose run --rm pipeline         # dùng configs/cluster.yaml (subjects: all, keep_raw: false)
```

Với `keep_raw: false`, dữ liệu thô của mỗi người bị xóa ngay khi mọi run của người đó xử lý xong,
nên đĩa chỉ cần chứa khoảng (số worker + 1) × 10 GB thay vì 313 GB. Dask dashboard ở cổng 8787.

**RAM**: đo được mỗi run EEG 5 kHz cần khoảng 3,5–4,6 GB đỉnh (tùy độ dài run), fMRI khoảng 3,3 GB → đặt `memory_limit` 5–6 GB/worker.

## Hệ sinh thái dữ liệu lớn: HDFS + Cassandra + PySpark

```
OpenNeuro S3 ─► crawler BIDS ─────────────────────────────► Cassandra: bids_files, bids_runs
     │                                                         ▲
     └► tải + Dask ─► HDFS /brain/{silver,gold}  ── Spark ─────┤  epoch_features, epochs_by_stage, feature_catalog
                      HDFS /brain/nifti  ─ PySpark + Arrow + NiBabel ─► HDFS /brain/silver_spark (chuỗi ROI)
                      HDFS /brain/silver ─ applyInPandas (FC) + GraphFrames ─► fc_edges, graph_node_metrics
                      HDFS /brain/stream ─ Structured Streaming + RF (MLlib) ─► predictions, stage_windows
```

| Thành phần | Phiên bản đã chạy | Vai trò |
| --- | --- | --- |
| HDFS | Hadoop 3.4.2 (Docker: `apache/hadoop:3.4.1`) | lưu NIfTI 4D, Silver/Gold Parquet, mô hình, thư mục landing của luồng |
| Apache Cassandra | 5.0.9 (Docker: `cassandra:5.0`) | HQT NoSQL: danh mục BIDS, đặc trưng epoch, cạnh đồ thị, kết quả thời gian thực |
| Apache Spark | 3.5.8 + Spark Cassandra Connector 3.5.1 + GraphFrames 0.12.3 | xử lý phân tán, MLlib, Streaming, Graph |
| Arrow / NiBabel | pyarrow < 18, nibabel 5 | trao đổi JVM ↔ Python, đọc HDFS từ worker, giải mã NIfTI |

**Vì sao Spark 3.5 chứ không 4.x?** Spark Cassandra Connector (bản mới nhất 3.5.1) chỉ hỗ trợ Spark 3.5, và PySpark 3.5
cần Python ≤ 3.12. Phần ML gốc (`make reproduce`) vẫn chạy được với `requirements-lock.txt`.

### Chạy bằng Docker (khuyến nghị, Windows/macOS/Linux)

```bash
docker compose -f docker-compose.bigdata.yml up -d namenode datanode cassandra   # HDFS UI: http://localhost:9870
docker compose -f docker-compose.bigdata.yml exec namenode bash /project/scripts/hdfs_put.sh   # data_snapshot -> HDFS
docker compose -f docker-compose.bigdata.yml run --rm -p 4040:4040 app make bigdata-all        # Spark UI: :4040
docker compose -f docker-compose.bigdata.yml exec cassandra cqlsh                               # truy vấn CQL
```

Bước NIfTI là **tùy chọn**: nếu chưa tải ảnh, `make bigdata-all` báo "BỎ QUA bước NIfTI" rồi chạy tiếp đồ thị và streaming.
Muốn chạy cả bước này: `make nifti-download` (tải 4 file, 3,4 GB) rồi `... exec namenode bash /project/scripts/hdfs_put.sh data/nifti`.
Script `hdfs_put.sh` tự chờ HDFS sẵn sàng và bỏ qua phần dữ liệu không có.
Docker cần 12–16 GB RAM (Cassandra 2 GB heap, Spark driver 6 GB, mỗi task NIfTI ~4 GB).

### Chạy không dùng Docker

```bash
# Python 3.10–3.12, Java 17; Hadoop và Cassandra đã cài và đang chạy (localhost:9000, localhost:9042)
pip install -r requirements-bigdata.txt
export ARROW_LIBHDFS_DIR=$HADOOP_HOME/lib/native CLASSPATH=$(hadoop classpath --glob)
make hdfs-put                          # đẩy data_snapshot (và data/nifti nếu đã tải) lên HDFS
make bigdata-all                       # kiểm tra dữ liệu → init schema → crawl → nạp Cassandra → truy vấn → NIfTI → đồ thị → streaming
make tuning                            # đo tham số (mỗi thí nghiệm một tiến trình)
BSD_FS=local make graph                # chạy thử không có HDFS: đọc thẳng data_snapshot/
```

Biến môi trường ghi đè config: `BSD_HDFS`, `BSD_CASSANDRA_HOST`, `BSD_SPARK_MASTER`, `BSD_DRIVER_MEMORY` (ví dụ `3g`), `BSD_FS=local`.
Mọi tham số Spark/Cassandra có thể đổi khi chạy: `python -m bsd.bigdata.cassandra_store load --conf spark.cassandra.output.concurrent.writes=16`.

### Lưu ý từ lần chạy thật

- Không đặt `spark.sql.execution.arrow.maxRecordsPerBatch=1` toàn cục: cần cho job NIfTI (1 file ~1 GB / batch) nhưng làm
  `toPandas()` chậm 30 lần. `nifti_spark.py` chỉ đặt riêng trong job đó.
- CQL không cho phần tử null trong `list<float>`: giá trị thiếu (fMRI 2 run sub-18) được ghi thành NaN.
- Partition Hive `subject=01` được Spark đọc thành số 1: luôn `lpad(subject, 2, '0')`.
- GraphFrames: bản Python (`graphframes-py`) phải khớp bản jar (0.12.3), nếu không sẽ lỗi chữ ký hàm.
- Docker Hub có thể trả 429 (giới hạn tải ẩn danh): đăng nhập `docker login` hoặc thử lại sau.

## Kiểm tra chất lượng dữ liệu và CI

`bsd/quality.py` kiểm tra Silver/Gold theo "hợp đồng dữ liệu" `configs/data_contract.yaml`:

| Nhóm | Nội dung kiểm tra |
| --- | --- |
| Cột, kiểu dữ liệu | đủ 5 cột khóa và 809 đặc trưng, không cột lạ, đúng kiểu, mọi run cùng thứ tự cột |
| Trùng | trùng khóa (người, loại run, run, epoch), cùng bản ghi nằm dưới hai tên, file sai thư mục hoặc sai tên |
| Khoảng giá trị | tỷ lệ công suất trong [0, 1] và cộng lại bằng 1, Fisher z trong ±3,8, chuỗi ROI đã chuẩn hóa z |
| Thiếu | NaN/vô hạn, thiếu người, thiếu epoch, số volume khác file QC |
| Nhãn | `label` khớp `stage_raw`; epoch không chấm được thì không có nhãn |
| Căn thời gian | đặc trưng fMRI trống khi và chỉ khi QC ghi run đó lệch thời gian |

- **LỖI** làm lệnh trả mã 1 nên `make` dừng; **CẢNH BÁO** chỉ được ghi lại. Báo cáo: `data_quality.json` trong thư mục kết quả.
- Kiểm tra chạy ở ba chỗ: trước khi ghi Gold (`bsd/pipeline/process.py`, run sai không được ghi), trước khi huấn luyện
  (`make check-data`, có trong `make reproduce`) và trước khi nạp Cassandra (`make bigdata-check`, đọc thẳng HDFS,
  bước đầu của `make bigdata-all`).
- Dữ liệu 32 người hiện tại: 151 run, 3.855 epoch, 0 lỗi, 5 cảnh báo đã biết (3 run ngủ của sub-16 ngắn vì file EEG
  gốc bị cắt cụt; 2 run ngủ của sub-18 lệch thời gian nên fMRI đặt NaN).

**CI** (`.github/workflows/ci.yml`): mỗi lần đẩy lên `main` hoặc mở pull request, GitHub tự kiểm lỗi mã (ruff), chạy
kiểm thử và kiểm tra dữ liệu trong repo trên hai môi trường: Python 3.12 + Spark 3.5 và Python 3.13.
CI không chạy HDFS, Cassandra, Spark hay huấn luyện lại mô hình.

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| `configs/pilot.yaml`, `configs/cluster.yaml` | Cấu hình pilot (3 người) và mẫu cho cụm (33 người, mọi run ngủ; **chưa chạy**) |
| `configs/full32.yaml` | Cấu hình đã sinh ra RESULTS.md (32 người, 1 máy 4 nhân, không chuẩn hóa theo người) |
| `configs/full32_subjnorm.yaml` | Thí nghiệm loại bỏ: giống full32 nhưng chuẩn hóa z theo người (kết quả ở `results/subject_norm/`) |
| `bsd/ingest/s3.py` | Liệt kê & tải từ S3 công khai, ghép file EEG/fMRI/nhãn theo run (xử lý tên file không đồng nhất) |
| `bsd/preprocessing/eeg.py` | Khử nhiễu gradient & tim bằng AAS, lọc, hạ mẫu, cắt epoch |
| `bsd/preprocessing/fmri.py` | Atlas Schaefer, trích chuỗi ROI, căn epoch có bù trễ HRF |
| `bsd/preprocessing/labels.py` | Đọc bảng giai đoạn ngủ (2 định dạng khác nhau), loại nhãn `(uncertain)`/`unscorable` |
| `bsd/features/` | Đặc trưng EEG (công suất dải, tỷ lệ, entropy, Hjorth) và fMRI (biên độ ROI, mạng Yeo, FC động) |
| `scripts/patch_fmri_alignment.py` | Kiểm tra số volume fMRI so với marker R128 cho Silver/Gold đã có (đặt NaN fMRI của run lệch) |
| `bsd/quality.py`, `configs/data_contract.yaml` | Kiểm tra chất lượng Silver/Gold theo hợp đồng dữ liệu |
| `.github/workflows/ci.yml` | CI trên GitHub: ruff, kiểm thử, kiểm tra dữ liệu |
| `bsd/pipeline/run.py` | Điều phối Dask: tải I/O song song với xử lý CPU, xử lý cuốn chiếu |
| `bsd/models/train.py` | LogReg / RandomForest / LightGBM × EEG / fMRI / kết hợp, GroupKFold theo người, kiểm định hoán vị, Wilcoxon + t hiệu chỉnh Nadeau–Bengio |
| `bsd/models/spark_mllib.py` | Spark MLlib: cùng fold GroupKFold, cân bằng lớp bằng `weightCol`, macro-F1; tùy chọn chuẩn hóa theo người bằng Window function |
| `bsd/models/learning_curve.py` | Macro-F1 theo số người huấn luyện, giữ nguyên 8 fold kiểm tra |
| `bsd/models/deep.py` | Mạng hai nhánh PyTorch |
| `bsd/models/task_baseline.py` | Baseline chỉ dùng loại run (kiểm tra rò rỉ) |
| `bsd/benchmark/scaling.py` | Strong scaling, speedup, hiệu suất |
| `dashboard/app.py`, `dashboard/bigdata_tabs.py` | Dashboard Streamlit; file thứ hai là tab Đồ thị não và Streaming (đọc `results/bigdata/`) |
| `bsd/ingest/bids_crawler.py` | Crawler BIDS: liệt kê S3, tách thực thể BIDS, đọc sidecar JSON → Cassandra |
| `bsd/bigdata/schema.cql` | Lược đồ Cassandra (9 bảng, thiết kế theo truy vấn) |
| `bsd/bigdata/session.py` | SparkSession có connector Cassandra + GraphFrames, đường dẫn HDFS, ghi đè bằng biến môi trường |
| `bsd/bigdata/cassandra_store.py` | Tạo schema, nạp Gold (HDFS) → Cassandra bằng Spark, truy vấn mẫu (CQL + Spark SQL pushdown) |
| `bsd/bigdata/nifti_spark.py` | PySpark + Arrow + NiBabel: NIfTI 4D trên HDFS → chuỗi ROI, so khớp với Dask |
| `bsd/bigdata/fc_graph.py` | Đồ thị kết nối chức năng động, GraphFrames (PageRank, LPA, tam giác, motif), kiểm định theo người |
| `bsd/bigdata/streaming.py` | Structured Streaming: phát lại epoch, dự đoán RF, cửa sổ 5 phút + watermark → Cassandra |
| `bsd/bigdata/tuning.py` | Đo ảnh hưởng tham số Spark / Cassandra connector / trigger |
| `docker-compose.bigdata.yml`, `docker/Dockerfile.bigdata` | HDFS + Cassandra + ứng dụng PySpark |
| `*.bat`, `scripts/windows/`, `docker/Dockerfile.dashboard` | Chạy bằng nhấp đúp trên Windows; ảnh Docker nhẹ cho dashboard |
| `tests/` | 37 kiểm thử: AAS, căn thời gian, đọc nhãn, đặc trưng, đếm R128, chuẩn hóa, fold, chọn bớt người huấn luyện; crawler BIDS (cả khi mất mạng), schema CQL, đường dẫn HDFS, FC/đồ thị; chất lượng dữ liệu (từng kiểu dữ liệu sai phải bị chặn) |

## Lựa chọn phương pháp cần nêu trong báo cáo

- **Đánh giá theo người** (GroupKFold): không epoch nào của người kiểm tra nằm trong tập huấn luyện;
  chia ngẫu nhiên theo epoch sẽ cho kết quả cao giả tạo.
- **Không chuẩn hóa theo người** (`model.subject_norm: false`). Phiên bản đầu chuẩn hóa z trong từng người; thí nghiệm
  loại bỏ cho thấy cách đó làm KÉM kết quả (LightGBM EEG 0,500 so với 0,582) vì tỷ lệ giai đoạn ngủ khác nhau rất
  nhiều giữa người (sub-08 toàn Thức, sub-03 không có epoch Thức nào), nên trừ trung bình của từng người xóa mất
  thông tin trạng thái. Không chuẩn hóa cũng là cách làm "inductive": không cần dữ liệu của người kiểm tra.
  Mức ngẫu nhiên thật (kiểm định hoán vị trong từng người) vì thế cao hơn 1/3, khoảng 0,42 (xem RESULTS.md).
- **Kiểm tra rò rỉ theo loại run**: mô hình chỉ biết run là rest hay sleep đạt macro-F1 0,30 (dưới mức ngẫu nhiên),
  nên mô hình chính không đạt kết quả nhờ đoán loại run.
- **Macro-F1 và Cohen's kappa** thay vì accuracy vì lớp mất cân bằng.
- **Mốc thời gian 0** của bảng nhãn = marker R128 đầu tiên (volume fMRI đầu tiên). Run ngủ: 30 epoch × 30 s khớp
  429 volume × 2,1 s = 901 s; run nghỉ: 20 epoch khớp 286 volume × 2,1 s = 601 s, củng cố giả định này.
- **Kiểm tra căn thời gian EEG–fMRI**: số volume của fMRI đã tiền xử lý phải bằng số marker R128 trong `.vmrk`.
  2 run của sub-18 không thỏa (274 và 424 so với 429 volume thật) nên đặc trưng fMRI của chúng bị đặt NaN
  (`results/alignment_check.csv`). 3 run ngủ của sub-16 có file `.eeg` bị cắt cụt trên OpenNeuro nên chỉ còn 16–20 epoch.
- **Dịch HRF 6 s**: tín hiệu BOLD trễ khoảng 4–6 s so với hoạt động thần kinh.
- Atlas Schaefer chỉ gồm vỏ não; muốn thêm đồi thị (thalamus, quan trọng với giấc ngủ) có thể ghép atlas
  dưới vỏ Harvard-Oxford.

## Kết quả

Chạy trên 32/33 người (151 run, 168 GB thô → 0,88 GB), kiểm tra trên người chưa thấy (GroupKFold 8 fold, dùng chung cho
sklearn, PyTorch và Spark): LightGBM trên đặc trưng EEG đạt macro-F1 0,582 (kappa 0,375), CNN 1D trên EEG thô 0,577,
Spark MLlib Random Forest 0,570, fMRI đơn lẻ 0,42. Thêm fMRI vào EEG không cải thiện (kết hợp sớm 0,570, muộn 0,557).
Kiểm định hoán vị trên LightGBM EEG: mức ngẫu nhiên thật là 0,418 (cao hơn 1/3 vì tỷ lệ lớp khác nhau giữa người),
p = 0,03. Thí nghiệm loại bỏ: chuẩn hóa z theo người làm LightGBM EEG giảm còn 0,500. Dask đạt speedup 2,34 với
3 worker, đo trên **một máy 4 nhân**. Chi tiết trong `RESULTS.md`.

Phần hệ sinh thái dữ liệu lớn (16/12/2026): Spark trích chuỗi ROI từ 3,4 GB NIfTI trên HDFS khớp Dask tới 10⁻⁶
(speedup 1,72 với 2 task); 3,78 triệu cạnh đồ thị ghi vào Cassandra ~144 nghìn hàng/s; Structured Streaming dự đoán
với độ trễ đầu-cuối trung vị 2,8 s. Xem cuối `RESULTS.md`.
