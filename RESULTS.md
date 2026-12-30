# Kết quả chạy đầy đủ (32 người; xử lý 12/12/2026, mô hình chạy lại 13/12/2026 sau review)

## Phạm vi

- **32/33 người** của ds003768. sub-17 bị loại vì OpenNeuro không có fMRI đã tiền xử lý (MNI) cho người này.
- Mỗi người: 2 run nghỉ + tối đa 3 run ngủ (`max_sleep_runs: 3`) → **151 run** được xử lý; 149 run có epoch
  hợp lệ có nhãn trong Gold (2 run không còn epoch nào sau khi loại nhãn `(uncertain)`/`(unscorable)`).
- **Tái lập**: mọi số trong file này sinh từ `configs/full32.yaml` (cấu hình chính) và `configs/full32_subjnorm.yaml`
  (thí nghiệm loại bỏ, kết quả ở `results/subject_norm/`). Không cần tải lại dữ liệu: `make reproduce`
  (PyTorch 25 epoch; phiên bản thư viện trong `requirements-lock.txt`).
  `train`, `baseline`, `spark`, `learning-curve` chỉ cần `data_snapshot/gold` (~85 MB, có trong zip); phần đồ thị cần thêm
  chuỗi ROI ở `data_snapshot/silver` (~70 MB, có trong zip); `deep` cần các epoch EEG `.npy` (~680 MB, không có trong zip).
- **168 GB** dữ liệu thô tải từ S3 → **0,88 GB** sau xử lý (Silver 0,79 GB + Gold 0,09 GB), giảm khoảng **190 lần**.
- **3.750 epoch** 30 s có nhãn: Thức 1.857 · N1 1.214 · N2/N3 679 (N3 chỉ 39 epoch nên gộp vào N2).
  105 epoch có nhãn `(uncertain)`/`(unscorable)` bị loại.
- Máy: 4 nhân CPU, 16 GB RAM, không GPU.

## Hệ thống (phần Big Data)

- Mọi số đo dưới đây chạy trên **một máy 4 nhân** (Dask `LocalCluster`, tối đa 3 worker + tiến trình chính),
  chưa chạy trên cụm nhiều máy (`docker-compose.yml` có sẵn nhưng chưa thử). Hiệu suất giảm còn 78% ở 3 worker
  một phần do các worker tranh chấp CPU/đĩa trên cùng máy.
- Trung bình **62 s/run** trên 1 worker (EEG 15 s, fMRI 47 s). Với 3 worker Dask, 151 run xử lý trong khoảng
  50 phút (cộng dồn 3 lần chạy do một lần dừng giữa chừng).
- Tải S3 (~26 MB/s) chạy song song với xử lý. Cơ chế **backpressure** (`--max-buffered 3`) chỉ giữ dữ liệu thô
  của tối đa 3 người trên đĩa, nên đĩa đỉnh khoảng 30 GB thay vì 168 GB. `--resume` cho phép chạy tiếp sau sự cố.
- Sự cố thật gặp phải và cách xử lý (nên đưa vào báo cáo):
  1. **Đầy đĩa**: phiên bản đầu chỉ xóa dữ liệu thô sau khi tải hết mọi người → thêm backpressure.
  2. **Schema Parquet không đồng nhất** (`label` int ở file này, double ở file khác) làm Spark lỗi → ép kiểu cố định.
  3. **Header EEG trỏ sai tên file** (`rsub-16_...`) → tự sửa header khi đọc.
  4. **Tên file không đồng nhất** (`Sub-04`, `sub-02 _task`) → ghép file bằng regex `task-..._run-N`.
  5. **fMRI lệch thời gian** (phát hiện khi review 13/12): bản fMRI đã tiền xử lý của sub-18 sleep run-1/run-2 có
     274/424 volume trong khi `.vmrk` và BOLD gốc có 429 → không biết volume nào bị bỏ. Pipeline giờ so số volume
     với số R128 và đặt đặc trưng fMRI của run lệch là NaN (60 epoch). Dữ liệu cũ được vá bằng
     `scripts/patch_fmri_alignment.py` (`results/alignment_check.csv`).
  6. **File EEG bị cắt cụt trên OpenNeuro**: sub-16 sleep run-2/3/4 (ví dụ `.eeg` dài 612 s, marker tới giây 913).
     Phần đầu vẫn căn đúng nên giữ lại (19/20/16 epoch); QC giờ ghi `eeg_truncated`.

Strong scaling (9 run, 10,0 GB, cố định khối lượng):

| Worker | Thời gian (s) | Thông lượng (GB/phút) | Speedup | Hiệu suất |
| --- | --- | --- | --- | --- |
| 1 | 484 | 1,24 | 1,00 | 100% |
| 2 | 277 | 2,17 | 1,75 | 87% |
| 3 | 207 | 2,90 | 2,34 | 78% |

## Mô hình (GroupKFold 8 fold theo người: mỗi fold kiểm tra trên 4 người chưa thấy)

Cấu hình chính (`configs/full32.yaml`): **không chuẩn hóa theo người**. Mọi dòng dùng **cùng 8 fold** và cùng cách
cân bằng lớp, kể cả Spark (đã sửa 13/12), nên so sánh trực tiếp được.

| Mô hình | Đặc trưng | Macro-F1 | Kappa |
| --- | --- | --- | --- |
| **LightGBM** | **EEG** | **0,582** | **0,375** |
| PyTorch CNN 1D | EEG thô | 0,577 | 0,364 |
| Spark MLlib Random Forest | EEG + fMRI (kết hợp sớm) | 0,570 | 0,353 |
| LightGBM | EEG + fMRI (kết hợp sớm) | 0,570 | 0,359 |
| PyTorch hai nhánh | EEG thô + fMRI | 0,566 | 0,348 |
| Random Forest | EEG | 0,563 | 0,345 |
| LightGBM | EEG + fMRI (kết hợp muộn) | 0,557 | 0,341 |
| Random Forest | EEG + fMRI (kết hợp sớm) | 0,555 | 0,336 |
| Spark MLlib Logistic Regression | EEG + fMRI (kết hợp sớm) | 0,534 | 0,314 |
| Logistic Regression | EEG + fMRI (kết hợp muộn) | 0,508 | 0,270 |
| Logistic Regression | EEG | 0,503 | 0,265 |
| Logistic Regression | EEG + fMRI (kết hợp sớm) | 0,499 | 0,260 |
| PyTorch MLP | fMRI | 0,423 | 0,142 |
| LightGBM | fMRI | 0,418 | 0,136 |
| Logistic Regression | fMRI | 0,393 | 0,101 |
| Random Forest | fMRI | 0,316 | 0,064 |
| *Baseline chỉ biết loại run (rest/sleep)* | *loại run* | *0,302* | *0,055* |

- Mô hình tốt nhất là **LightGBM trên 372 đặc trưng EEG** (macro-F1 0,582, kappa 0,375), ngang CNN 1D trên
  EEG thô (0,577). "Tốt nhất" được chọn sau khi xem kết quả CV của các cấu hình, không có tập kiểm tra riêng, nên
  hơi lạc quan (siêu tham số cố định từ giai đoạn 8 người; 8 người đó cũng nằm trong 32 người).
- **Spark MLlib** giờ dùng cùng fold, có `weightCol` cân bằng lớp và báo macro-F1: Random Forest đạt
  0,570, gần LightGBM (164 s cho 8 fold trên `local[4]`).

### Mức ngẫu nhiên (kiểm định hoán vị trên LightGBM EEG, 30 lần)

Hoán vị nhãn trong từng người cho macro-F1 trung bình **0,418** (phân vị 95%: 0,446),
cao hơn hẳn 1/3. Lý do: hoán vị giữ nguyên tỷ lệ lớp của từng người, mà tỷ lệ này rất khác nhau (sub-08: 127 epoch Thức,
0 epoch ngủ; sub-03: 0 Thức, 114 N2/N3), nên mô hình đoán đúng một phần chỉ nhờ nhận ra người này "thường ngủ" hay
"thường thức". Mô hình thật đạt 0,582, cao hơn mọi lần hoán vị → **p = 0,03** (nhỏ nhất có thể với 30
lần). Phần vượt mức ngẫu nhiên ≈ 0,16 là thông tin trạng thái của từng epoch.

**fMRI có mức ngẫu nhiên riêng.** Hoán vị tương tự cho LightGBM fMRI cho trung bình **0,353** (phân vị 95%: 0,372, lớn
nhất 0,376), trong khi mô hình thật đạt 0,418 → **p = 0,03**. Con số 0,418 trùng với mức ngẫu nhiên của EEG chỉ là
ngẫu nhiên; hai số thuộc hai phân phối khác nhau. fMRI đơn lẻ có mang thông tin về trạng thái ngủ, nhưng ít.

### Kiểm tra rò rỉ theo loại run

Run nghỉ cũng có nhiều epoch ngủ (rest: Thức 674, N1 336, N2/N3 217; sleep: Thức 1.183, N1 878, N2/N3 462). Mô hình
chỉ dùng loại run đạt macro-F1 0,30 (kappa 0,05), đoán lớp phổ biến
nhất theo loại run 0,22, đều dưới mức ngẫu nhiên. Mô hình **không** đạt kết quả nhờ học
"đây là run ngủ" (`results/task_baseline.json`).

### Kết hợp EEG + fMRI có giúp không?

So với LightGBM chỉ EEG theo 8 fold (`results/metrics.json → wilcoxon`; p của Wilcoxon và của kiểm định t có hiệu chỉnh
Nadeau–Bengio, thận trọng hơn vì các fold có tập huấn luyện trùng nhau):

| Cấu hình | So sánh | Macro-F1 | Fold tốt hơn | Wilcoxon p | t hiệu chỉnh p |
| --- | --- | --- | --- | --- | --- |
| Chính | kết hợp sớm | 0,582 → 0,570 | 4/8 | 0,641 | 0,54 |
| Chính | kết hợp muộn | 0,582 → 0,557 | 2/8 | 0,195 | 0,34 |
| Chuẩn hóa theo người | kết hợp sớm | 0,500 → 0,514 | 8/8 | 0,008 | 0,07 |
| Chuẩn hóa theo người | kết hợp muộn | 0,500 → 0,509 | 6/8 | 0,195 | 0,27 |

- Ở cấu hình chính, thêm fMRI **không** cải thiện (cả LightGBM lẫn PyTorch: CNN 0,577 → hai nhánh 0,566).
- Ở cấu hình có chuẩn hóa, kết hợp sớm nhỉnh hơn nhưng t hiệu chỉnh không có ý nghĩa. Bản 12/12 (trước khi sửa 60 epoch
  fMRI lệch thời gian của sub-18) lại thấy kết hợp **muộn** tốt hơn 8/8 fold, p = 0,008. Kết luận: lợi ích của fMRI
  **nhỏ và không bền vững**; không nên viết "kết hợp tốt hơn một cách nhất quán".
- EEG mạnh hơn fMRI rõ rệt (0,58 so với 0,42 với LightGBM), phù hợp với việc chấm giấc
  ngủ vốn dựa trên EEG; fMRI đơn lẻ vẫn vượt mức ngẫu nhiên của riêng nó (xem trên).

## Thí nghiệm loại bỏ: chuẩn hóa z theo người (`configs/full32_subjnorm.yaml`)

Bản 12/12 chuẩn hóa z mọi đặc trưng trong từng người. Chạy lại toàn bộ với cùng fold, cùng siêu tham số:

| Mô hình | Đặc trưng | Không chuẩn hóa (chính) | Chuẩn hóa theo người | Chênh lệch |
| --- | --- | --- | --- | --- |
| LightGBM | EEG | 0,582 | 0,500 | +0,082 |
| LightGBM | EEG + fMRI (sớm) | 0,570 | 0,514 | +0,056 |
| LightGBM | EEG + fMRI (muộn) | 0,557 | 0,509 | +0,048 |
| LightGBM | fMRI | 0,418 | 0,402 | +0,016 |
| Random Forest | EEG | 0,563 | 0,498 | +0,065 |
| Logistic Regression | EEG | 0,503 | 0,469 | +0,034 |
| PyTorch CNN 1D | EEG thô | 0,577 | 0,549 | +0,028 |
| PyTorch hai nhánh | EEG thô + fMRI | 0,566 | 0,541 | +0,025 |
| PyTorch MLP | fMRI | 0,423 | 0,417 | +0,006 |
| Spark MLlib Random Forest | EEG + fMRI (sớm) | 0,570 | 0,499 | +0,071 |
| *Mức ngẫu nhiên (hoán vị, LightGBM EEG)* |  | 0,418 | 0,388 | +0,030 |

- Bỏ chuẩn hóa tốt hơn ở 7/8 fold với LightGBM EEG (Wilcoxon p = 0,016); CNN cũng tăng.
- **Nguyên nhân**: tỷ lệ giai đoạn ngủ khác nhau rất nhiều giữa người. Trừ trung bình của từng người là trừ luôn "trạng
  thái điển hình" của người đó, nên một epoch Thức của người thức suốt buổi trở thành epoch "trung bình".
- Mức ngẫu nhiên cũng tăng (0,388 → 0,418): một phần lợi ích là thông tin ở mức từng
  người. Phần vượt mức ngẫu nhiên của LightGBM EEG: 0,16 (không chuẩn hóa) so với
  0,11 (có chuẩn hóa).
- Quyết định bỏ chuẩn hóa được đưa ra **sau khi** xem kết quả CV, nên báo cáo cả hai cấu hình. Không chuẩn hóa còn là
  cách làm "inductive" (không cần dữ liệu của người kiểm tra trước khi chấm).

## Ảnh hưởng của số người huấn luyện (`bsd/models/learning_curve.py`)

Giữ nguyên 8 fold kiểm tra, chỉ giảm số người trong tập huấn luyện (LightGBM EEG, cấu hình chính; các mức dưới 28 lặp 3 lần
với người chọn ngẫu nhiên). Mọi mức được chấm trên cùng những người kiểm tra:

| Số người huấn luyện | 4 | 7 | 14 | 21 | 28 |
| --- | --- | --- | --- | --- | --- |
| Macro-F1 trung bình | 0,496 | 0,526 | 0,546 | 0,582 | 0,582 |
| Thấp nhất – cao nhất | 0,465–0,522 | 0,510–0,535 | 0,536–0,553 | 0,578–0,585 | – |

- Thêm người giúp tổng quát hóa (+0,06 từ 7 lên 28 người) nhưng gần như chững lại từ 21 người. Mức tăng này nhỏ hơn ảnh hưởng
  của việc bỏ chuẩn hóa theo người (+0,08), nên lượng dữ liệu **có ích nhưng không phải yếu tố duy nhất quyết định**.
- Bản trước so 0,44 (thử nghiệm 8 người) với 0,549 (32 người): hai số đó đo trên hai nhóm người kiểm tra khác nhau nên
  không so trực tiếp được.

## Phân tích lỗi (LightGBM EEG, hàng = thật)

| | Dự đoán Thức | Dự đoán N1 | Dự đoán N2/N3 |
| --- | --- | --- | --- |
| Thức | 1.346 | 436 | 75 |
| N1 | 404 | 671 | 139 |
| N2/N3 | 92 | 287 | 300 |

- Thức được nhận ra tốt nhất (72%), N1 55%, N2/N3 44%
  (gần một nửa N2/N3 bị đoán là N1). Nhầm trực tiếp Thức ↔ N2/N3 ít (4% hàng Thức).
- Độ chính xác theo người dao động 12%–100% (trung vị 68%). Lỗi thường lệch cả
  người: sub-24 có 102 epoch Thức nhưng gần như mọi epoch bị đoán là N1.

## Đặc trưng quan trọng

LightGBM (kết hợp sớm, huấn luyện trên toàn bộ dữ liệu) dùng EEG cho 78% và fMRI cho 22%
tổng gain. Mười đặc trưng đầu đều là EEG, dẫn đầu là **tỷ lệ theta/alpha và công suất alpha tương đối ở Pz, Cz, P4, P3
và Fz**. Điều này khớp sinh lý học: khi buồn ngủ, nhịp alpha vùng sau đầu biến mất và theta tăng (Thức → N1).

## Hạn chế & hướng phát triển

1. Mức ngẫu nhiên thật ≈ 0,42 chứ không phải 1/3; một phần kết quả đến từ khác biệt giữa người.
2. Mới dùng tối đa 3 run ngủ/người; đặt `max_sleep_runs: null` để dùng toàn bộ (~250 GB, nhiều epoch N2 hơn).
3. Atlas Schaefer chỉ có vỏ não; thêm đồi thị (quan trọng với giấc ngủ) có thể giúp nhánh fMRI. fMRI đang z-score
   theo từng run (`fmri.py`), có thể làm mất khác biệt biên độ BOLD giữa run thức và run ngủ; nên thử `standardize=False`.
4. Mô hình chấm từng epoch độc lập; chuyên gia nhìn cả các epoch xung quanh. Thêm ngữ cảnh thời gian
   (LSTM/Transformer trên chuỗi epoch) là cải tiến tự nhiên tiếp theo.
5. PyTorch: một seed mỗi fold, chưa early stopping, chưa kiểm định hoán vị. Spark trong thí nghiệm loại bỏ chỉ chạy
   Random Forest (Logistic Regression với Window function quá chậm trên 1 máy).
6. Dask mới đo trên một máy 4 nhân; chưa chạy cụm nhiều máy.
7. fMRI đã tiền xử lý của nhóm tác giả không ghi lại volume bị loại (sub-18); dùng BOLD gốc + fMRIPrep sẽ tránh được.

---

# Phần bổ sung (16/12/2026): hệ sinh thái dữ liệu lớn — HDFS, Cassandra, PySpark

Bổ sung theo *Yêu cầu thuyết trình* (đề tài 17: PySpark tích hợp Arrow/NiBabel, Apache Cassandra, HDFS, công cụ
thu thập BIDS; mục tiêu môn học: Streaming, Machine Learning, Graph Processing). Các kết quả phân loại ở trên
**giữ nguyên**. Số liệu dưới đây đo trên **1 máy 4 nhân, 15 GB RAM**: HDFS 3.4.2 giả phân tán (1 NameNode + 1 DataNode,
replication 1), Cassandra 5.0.9 một nút (heap 2 GB), Spark 3.5.8 `local[4]`, Java 17, Python 3.12.
Cấu hình: `configs/bigdata.yaml`; kết quả gốc: `results/bigdata/`.

## Crawler BIDS → Cassandra (`bsd/ingest/bids_crawler.py`)

| | |
| --- | --- |
| File trong ds003768 | 1.716 file, 312,9 GB, 33 người, 262 run (gồm cả run không dùng) |
| Theo loại | EEG 69,8 GB · func 22,5 GB · anat 0,4 GB · sourcedata 220,3 GB (fMRI đã xử lý, nhãn) |
| DTI (`dwi/`) | **không có** → không dựng được ma trận kết nối cấu trúc; dùng đồ thị kết nối chức năng |
| Thời gian | liệt kê S3 0,7 s · đọc 255 sidecar JSON 3,6 s (16 luồng) · ghi Cassandra 0,38 s |

Crawler tự tách thực thể BIDS cả với tên lỗi như `sub-02 _task-rest_run-1_processed.nii.gz`.

## Cassandra (`bsd/bigdata/schema.cql`, `cassandra_store.py`)

9 bảng thiết kế theo truy vấn. Nạp Gold từ HDFS: 3.855 epoch × (372 + 437) đặc trưng; đọc HDFS 19,0 s (gồm khởi động
Spark), ghi `epoch_features` 5,9 s, `epochs_by_stage` 1,5 s. Truy vấn theo khóa phân vùng qua CQL: 1 run (30 epoch)
13,6 ms; epoch N1 của 1 người 6,0 ms. Spark đẩy điều kiện `subject`, `task` xuống Cassandra (`Cassandra Filters` trong plan).

## PySpark + Arrow + NiBabel trên NIfTI 4D (`bsd/bigdata/nifti_spark.py`)

4 file NIfTI đã tiền xử lý (3,36 GB nén, 27 block HDFS) → chuỗi ROI 200 vùng. Mỗi file là một task; worker Python đọc
thẳng HDFS bằng `pyarrow.fs.HadoopFileSystem`, giải mã bằng NiBabel, trích ROI bằng nilearn.

| Số task song song | Thời gian | Speedup |
| --- | --- | --- |
| 1 | 139,9 s | 1,00 |
| 2 | 81,4 s | 1,72 |

Kết quả **trùng với pipeline Dask**: sai khác tuyệt đối lớn nhất 7,5·10⁻⁹, tương quan 1,000000 trên cả 4 run.
Không chạy 3–4 task vì mỗi task cần ~3,5–4 GB RAM trong khi máy 15 GB còn chạy Cassandra và HDFS: trên máy này giới hạn là
bộ nhớ, không phải số nhân. Khi chạy chung tiến trình với các thí nghiệm khác (JVM 6 GB đã đầy), ngay cả 1 task cũng bị
hệ điều hành dừng vì thiếu RAM, nên `make tuning` chạy mỗi thí nghiệm trong một tiến trình riêng.

## Đồ thị kết nối chức năng động + GraphFrames (`bsd/bigdata/fc_graph.py`)

Hai run của sub-18 có fMRI lệch thời gian được loại (sửa 29/12). 3.795 epoch × 995 cạnh mạnh nhất (5% của 19.900)
= **3,78 triệu cạnh** ghi vào Cassandra trong 26,3 s (~144 nghìn hàng/s). Đồ thị đại diện của từng giai đoạn (trung bình Fisher z, giữ 5% cạnh mạnh nhất):

| | Thức | N1 | N2/N3 |
| --- | --- | --- | --- |
| Số epoch | 1.837 | 1.174 | 679 |
| Tỷ lệ cạnh trong cùng mạng Yeo | 0,671 | 0,638 | 0,616 |
| ARI cộng đồng Label Propagation so với 7 mạng Yeo | 0,259 | 0,234 | 0,188 |
| r trung bình (mọi cạnh) | 0,424 | 0,504 | 0,465 |
| Tam giác (tam giác nối 3 mạng khác nhau) | 2.563 (41) | 2.580 (68) | 2.721 (106) |

Trên đồ thị gộp, cấu trúc mạng kém "phân tách" dần từ Thức sang N2/N3. **Nhưng kiểm định theo người không xác nhận**
(Wilcoxon cặp, chỉ số tính trên từng epoch rồi lấy trung bình theo người): tỷ lệ cạnh trong mạng Thức vs N2/N3
p = 0,13 (17/27 người theo hướng đó); r trung bình Thức vs N1 p = 0,06. Epoch 30 s chỉ có ~14 volume nên FC từng epoch
rất nhiễu. Kết luận: GraphFrames xử lý được quy mô này, còn khác biệt đồ thị giữa các giai đoạn chỉ là xu hướng mô tả.

## Structured Streaming (`bsd/bigdata/streaming.py`)

RandomForest MLlib (200 cây, cân bằng lớp) huấn luyện trên 29 người, phát lại 390 epoch của 3 người còn lại
(sub-31, 32, 33) qua thư mục landing trên HDFS với tốc độ 5 epoch/s (nhanh 150 lần thực tế):

| Chỉ số | Giá trị |
| --- | --- |
| Độ trễ đầu-cuối (epoch được ghi → dự đoán đã nằm trong Cassandra) | trung vị 2,8 s · p95 4,3 s · max 6,8 s |
| Trong đó: chờ tới khi micro-batch bắt đầu | trung vị 2,2 s |
| Micro-batch | 66 lô, trung bình 5,9 epoch, ~2,0 s/lô |
| Macro-F1 / kappa trực tuyến (379 epoch có nhãn) | 0,492 / 0,267 |

Macro-F1 trực tuyến thấp hơn kết quả CV (Spark RF 0,570) vì chỉ có 3 người và khác biệt giữa người lớn; số này
không thay thế kết quả đánh giá chính.

Bản 16/12 ghi độ trễ trung vị 1,8 s vì lấy mốc thời gian trước khi chạy mô hình và ghi Cassandra; từ 29/12 độ trễ được đo
sau khi ghi xong. Cột `latency_ms` trong bảng `predictions` chỉ là thời gian chờ (phải tính trước khi ghi).

## Ảnh hưởng của tham số (`bsd/bigdata/tuning.py`, `results/bigdata/tuning.csv`)

| Tham số | Kết quả |
| --- | --- |
| `spark.cassandra.output.concurrent.writes` 1 → 2 → 4 → 8 → 16 | 130 → 170 → 213 → 227 → 232 nghìn hàng/s (1,11 triệu cạnh) |
| `batch.grouping.key = none` (thay vì `partition`) | 131 nghìn hàng/s (−42%) |
| `batch.size.rows = 1` (không gom lô) | 35 nghìn hàng/s (−85%) |
| `consistency.level = ALL` | 215 nghìn hàng/s (1 nút nên gần như không đổi) |
| `spark.cassandra.input.split.sizeInMB` 1 / 4 / 16 / 64 | 351 / 87 / 20 / 14 partition; 2,87 / 0,95 / 0,70 / 0,68 s |
| Arrow khi `toPandas()` 3.855 × 815 | không Arrow 1,47 s; Arrow, `maxRecordsPerBatch` = 1: 8,57 s; 100: 0,34 s; 10.000: 0,28 s |
| `spark.sql.shuffle.partitions` 4 / 8 / 32 / 200 (tắt AQE) | 1,00 / 1,11 / 1,64 / 4,87 s |
| Trigger streaming 1 / 2 / 5 s | độ trễ đầu-cuối trung vị 2,3 / 2,5 / 3,9 s; p95 4,4 / 3,7 / 6,2 s |

Bài học: `maxRecordsPerBatch = 1` cần cho job NIfTI (mỗi bản ghi ~1 GB) nhưng làm `toPandas()` chậm 30 lần nên chỉ đặt
riêng trong job đó; với dữ liệu nhỏ, 200 shuffle partition mặc định chậm gần 5 lần so với 4–8.
