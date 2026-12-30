#!/usr/bin/env bash
# Đẩy dữ liệu đã xử lý (data_snapshot/) và (tùy chọn) file NIfTI lên HDFS. Phần nào không có thì báo và bỏ qua.
#   bash scripts/hdfs_put.sh [thư_mục_nifti]
# Cần lệnh `hdfs` trong PATH (cài Hadoop) hoặc chạy bên trong container namenode của docker-compose.
set -euo pipefail
shopt -s nullglob
ROOT=${HDFS_ROOT:-/brain}
cd "$(dirname "$0")/.."

# Vừa khởi động xong thì NameNode còn ở safe mode / DataNode chưa đăng ký: chờ tối đa 2 phút
for i in $(seq 1 24); do
  if hdfs dfsadmin -report 2>/dev/null | grep -q "Live datanodes ([1-9]"; then break; fi
  if [ "$i" = 24 ]; then echo "LỖI: HDFS chưa có DataNode nào hoạt động" >&2; exit 1; fi
  echo "Chờ HDFS sẵn sàng... ($i)"; sleep 5
done
hdfs dfsadmin -safemode wait

hdfs dfs -mkdir -p $ROOT/gold $ROOT/silver $ROOT/nifti $ROOT/models $ROOT/stream $ROOT/checkpoints
time hdfs dfs -put -f data_snapshot/gold/features $ROOT/gold/

# File nộp chỉ kèm chuỗi ROI (*_roi-timeseries.parquet, 70 MB); epoch EEG .npy (~680 MB) chỉ cần cho `make deep`
silver=(data_snapshot/silver/*)
if [ ${#silver[@]} -gt 0 ]; then
  time hdfs dfs -put -f "${silver[@]}" $ROOT/silver/
else
  echo "BỎ QUA Silver: không có data_snapshot/silver (bước \`make graph\` cần thư mục này)"
fi

if [ $# -ge 1 ]; then
  nifti=("$1"/*.nii.gz)
  if [ ${#nifti[@]} -gt 0 ]; then
    # File NIfTI lớn: blocksize 128 MB mặc định -> 1 file ~1 GB = 8 block
    time hdfs dfs -put -f "${nifti[@]}" $ROOT/nifti/
  else
    echo "BỎ QUA NIfTI: không có file .nii.gz trong $1 (tùy chọn, tải bằng \`make nifti-download\`)"
  fi
fi
hdfs dfs -du -s -h "$ROOT/*"
