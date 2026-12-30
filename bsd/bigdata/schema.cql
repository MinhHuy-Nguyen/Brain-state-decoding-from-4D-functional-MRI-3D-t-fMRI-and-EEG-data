-- Lược đồ Apache Cassandra cho đề tài "Giải mã trạng thái não bộ từ fMRI 4D và EEG".
-- Thiết kế theo truy vấn (query-first): mỗi bảng phục vụ một mẫu truy vấn, chấp nhận lưu trùng
-- (denormalize) thay vì JOIN. {RF} được thay bằng bigdata.cassandra.replication_factor.
-- Chạy: python -m bsd.bigdata.cassandra_store --config configs/bigdata.yaml init

CREATE KEYSPACE IF NOT EXISTS brain
  WITH replication = {'class': 'SimpleStrategy', 'replication_factor': {RF}};
-- Cụm nhiều trung tâm dữ liệu: {'class': 'NetworkTopologyStrategy', 'dc1': 3}

-- Q1. Crawler BIDS: liệt kê mọi file của một bộ dữ liệu theo người / loại dữ liệu
CREATE TABLE IF NOT EXISTS brain.bids_files (
  dataset   text,
  subject   text,
  datatype  text,          -- anat | func | eeg | sourcedata | (gốc)
  path      text,          -- khóa S3 tương đối trong bộ dữ liệu
  task      text,
  run       int,
  suffix    text,          -- bold | eeg | T1w | processed | sleep-stage ...
  extension text,
  size_bytes bigint,
  crawled_at timestamp,
  PRIMARY KEY ((dataset), subject, datatype, path)
);

-- Q2. Danh mục lượt quét (run): tham số thu nhận lấy từ sidecar JSON + kích thước file
CREATE TABLE IF NOT EXISTS brain.bids_runs (
  dataset   text,
  subject   text,
  task      text,
  run       int,
  fmri_path text,
  fmri_processed_path text,
  eeg_path  text,
  fmri_bytes bigint,
  fmri_processed_bytes bigint,
  eeg_bytes bigint,
  repetition_time double,
  eeg_sampling_frequency double,
  eeg_channel_count int,
  task_name text,
  PRIMARY KEY ((dataset, subject), task, run)
);

-- Q3. Toàn bộ epoch (đặc trưng + nhãn) của một người, theo thứ tự thời gian
CREATE TABLE IF NOT EXISTS brain.epoch_features (
  subject   text,
  task      text,
  run       int,
  epoch     int,
  stage_raw text,
  label     int,           -- 0 = Thức, 1 = N1, 2 = N2/N3, null = không có nhãn
  eeg       list<float>,   -- 372 đặc trưng EEG, thứ tự trong brain.feature_catalog
  fmri      list<float>,   -- 437 đặc trưng fMRI
  PRIMARY KEY ((subject), task, run, epoch)
) WITH CLUSTERING ORDER BY (task ASC, run ASC, epoch ASC)
  AND compression = {'class': 'ZstdCompressor'};

-- Q4. Lấy mẫu epoch theo giai đoạn ngủ (ví dụ: mọi epoch N1 của người 05)
CREATE TABLE IF NOT EXISTS brain.epochs_by_stage (
  label     int,
  subject   text,
  task      text,
  run       int,
  epoch     int,
  eeg       list<float>,
  PRIMARY KEY ((label, subject), task, run, epoch)
);

-- Tên đặc trưng theo vị trí trong list<float>
CREATE TABLE IF NOT EXISTS brain.feature_catalog (
  modality  text,          -- eeg | fmri
  position  int,
  name      text,
  PRIMARY KEY ((modality), position)
);

-- Q5. Đồ thị kết nối chức năng động: các cạnh mạnh nhất của một epoch
CREATE TABLE IF NOT EXISTS brain.fc_edges (
  subject   text,
  task      text,
  run       int,
  epoch     int,
  src       int,           -- chỉ số vùng Schaefer (0..199)
  dst       int,
  weight    float,         -- tương quan Pearson (đã giữ |r| lớn nhất)
  PRIMARY KEY ((subject, task, run, epoch), src, dst)
);

-- Q6. Chỉ số đồ thị (GraphFrames) của từng vùng não theo giai đoạn ngủ
CREATE TABLE IF NOT EXISTS brain.graph_node_metrics (
  stage     text,
  roi       int,
  roi_name  text,
  network   text,
  degree    int,
  pagerank  double,
  community bigint,
  triangles bigint,
  PRIMARY KEY ((stage), roi)
);

-- Q7. Kết quả dự đoán thời gian thực (Structured Streaming): epoch mới nhất đứng đầu
CREATE TABLE IF NOT EXISTS brain.predictions (
  subject   text,
  run_key   text,          -- "sleep-1", "rest-2" ...
  epoch     int,
  event_time timestamp,
  predicted int,
  predicted_name text,
  p_wake    double,
  p_n1      double,
  p_n2n3    double,
  true_label int,
  latency_ms bigint,       -- thời gian chờ: từ lúc epoch "được ghi" đến khi micro-batch bắt đầu xử lý
  PRIMARY KEY ((subject, run_key), epoch)
) WITH CLUSTERING ORDER BY (epoch DESC)
  AND default_time_to_live = 2592000     -- giữ 30 ngày
  AND compaction = {'class': 'TimeWindowCompactionStrategy',
                    'compaction_window_unit': 'DAYS', 'compaction_window_size': 1};

-- Q8. Thống kê cửa sổ trượt 5 phút: số epoch dự đoán theo giai đoạn
CREATE TABLE IF NOT EXISTS brain.stage_windows (
  subject   text,
  window_start timestamp,
  window_end   timestamp,
  n_wake    bigint,
  n_n1      bigint,
  n_n2n3    bigint,
  PRIMARY KEY ((subject), window_start)
) WITH CLUSTERING ORDER BY (window_start DESC);
