"""Tải 4 file fMRI 4D đã tiền xử lý (3,4 GB) dùng cho demo PySpark + Arrow + NiBabel.

    python scripts/download_nifti_demo.py --out data/nifti
Sau đó: make hdfs-put NIFTI_DIR=data/nifti
"""
import argparse
import urllib.parse
from pathlib import Path

from bsd.ingest.s3 import download_key

BASE = "https://s3.amazonaws.com/openneuro.org"
KEYS = [  # tên trên S3 không đồng nhất (có dấu cách ở sub-02)
    "ds003768/sourcedata/fMRI_processed_file_1/sub-01/sub-01_task-rest_run-1_processed.nii.gz",
    "ds003768/sourcedata/fMRI_processed_file_1/sub-01/sub-01_task-sleep_run-1_processed.nii.gz",
    "ds003768/sourcedata/fMRI_processed_file_1/sub-02/sub-02 _task-rest_run-1_processed.nii.gz",
    "ds003768/sourcedata/fMRI_processed_file_1/sub-03/sub-03_task-sleep_run-1_processed.nii.gz",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/nifti")
    out = Path(ap.parse_args().out)
    tmp = out / "_s3"
    for k in KEYS:
        p = download_key(BASE, k, tmp)
        dst = out / Path(k).name.replace(" ", "")
        dst.parent.mkdir(parents=True, exist_ok=True)
        p.rename(dst)
        print(dst, dst.stat().st_size)
