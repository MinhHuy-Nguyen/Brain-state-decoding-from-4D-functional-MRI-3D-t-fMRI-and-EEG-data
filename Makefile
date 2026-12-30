CONFIG ?= configs/pilot.yaml
# Số epoch PyTorch dùng cho kết quả trong RESULTS.md
EPOCHS ?= 25
export PYTHONPATH := $(CURDIR)

install:   ; pip install -r requirements.txt
test:      ; pytest -q tests
download:  ; python scripts/download_pilot.py $(CONFIG)
pipeline:  ; python -m bsd.pipeline.run --config $(CONFIG)
# Kiểm tra chất lượng Silver/Gold theo configs/data_contract.yaml; dữ liệu sai thì dừng (mã 1)
check-data: ; python -m bsd.quality --config $(CONFIG)
train:     ; python -m bsd.models.train --config $(CONFIG)
baseline:  ; python -m bsd.models.task_baseline --config $(CONFIG)
# Macro-F1 theo số người huấn luyện (cùng fold kiểm tra) -> results/learning_curve.json
learning-curve: ; python -m bsd.models.learning_curve --config $(CONFIG)
spark:     ; python -m bsd.models.spark_mllib --config $(CONFIG)
deep:      ; for m in eeg fmri fusion; do python -m bsd.models.deep --config $(CONFIG) --mode $$m --epochs $(EPOCHS); done
scaling:   ; python -m bsd.benchmark.scaling --config $(CONFIG) --workers 1 2 3
dashboard: ; streamlit run dashboard/app.py -- --config $(CONFIG)
# Tái lập RESULTS.md từ Gold/Silver có sẵn (không tải dữ liệu): make reproduce
# (cấu hình chính + thí nghiệm loại bỏ "chuẩn hóa theo người" ghi vào results/subject_norm/)
reproduce:
	$(MAKE) check-data train baseline learning-curve spark deep CONFIG=configs/full32.yaml
	$(MAKE) train spark deep CONFIG=configs/full32_subjnorm.yaml
# Kiểm tra căn thời gian fMRI cho Silver/Gold cũ (tải .vmrk ~5 MB từ S3, đã chạy cho data_snapshot)
patch-alignment: ; python scripts/patch_fmri_alignment.py --config $(CONFIG)
all: pipeline check-data train spark deep

# ---------------- Hệ sinh thái dữ liệu lớn (HDFS + Cassandra + Spark) ----------------
# Cần môi trường requirements-bigdata.txt (Python ≤ 3.12, Java 17) và HDFS + Cassandra đang chạy:
#   docker compose -f docker-compose.bigdata.yml up -d namenode datanode cassandra
#   docker compose -f docker-compose.bigdata.yml run --rm app make bigdata-all
# Không có HDFS: thêm BSD_FS=local (đọc thẳng data_snapshot/), ví dụ `BSD_FS=local make graph`.
BD ?= configs/bigdata.yaml
NIFTI_DIR ?= data/nifti
hdfs-put:       ; bash scripts/hdfs_put.sh $(NIFTI_DIR)
nifti-download: ; python scripts/download_nifti_demo.py --out $(NIFTI_DIR)
# Kiểm tra dữ liệu trên HDFS (đúng bản mà Spark sắp đọc) trước khi nạp Cassandra
bigdata-check:  ; python -m bsd.quality --config $(BD)
cassandra-init: ; python -m bsd.bigdata.cassandra_store --config $(BD) init
crawl:          ; python -m bsd.ingest.bids_crawler --config $(BD)
cassandra-load: ; python -m bsd.bigdata.cassandra_store --config $(BD) load
cassandra-query:; python -m bsd.bigdata.cassandra_store --config $(BD) query
nifti-spark:    ; python -m bsd.bigdata.nifti_spark --config $(BD) --mode arrow --parallel 2
graph:          ; python -m bsd.bigdata.fc_graph --config $(BD)
stream:         ; python -m bsd.bigdata.streaming --config $(BD)
tuning:         ; for e in cassandra_write cassandra_read arrow shuffle nifti stream_trigger; do python -m bsd.bigdata.tuning --config $(BD) --only $$e; done
bigdata-all: bigdata-check cassandra-init crawl cassandra-load cassandra-query nifti-spark graph stream
.PHONY: bigdata-check hdfs-put nifti-download cassandra-init crawl cassandra-load cassandra-query nifti-spark graph stream tuning bigdata-all
.PHONY: check-data reproduce patch-alignment baseline install test download pipeline train spark deep scaling dashboard all
