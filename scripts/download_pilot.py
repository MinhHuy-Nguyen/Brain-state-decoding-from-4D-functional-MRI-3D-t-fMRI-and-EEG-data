"""Tải trước dữ liệu pilot (có thể chạy độc lập với pipeline)."""
import logging, sys
from bsd.config import Config
from bsd.pipeline.run import all_subjects
from bsd.ingest.s3 import build_manifest, download_subject
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
cfg = Config.load(sys.argv[1] if len(sys.argv) > 1 else "configs/pilot.yaml")
d = cfg["dataset"]
for s in (all_subjects(cfg) if d["subjects"] == "all" else d["subjects"]):
    m = build_manifest(cfg.s3_base, cfg.dataset_id, s, d["tasks"], d["fmri_source"], d["max_sleep_runs"])
    logging.info("sub-%s: %d run, %.2f GB", s, len(m.runs), m.total_bytes / 1e9)
    download_subject(cfg.s3_base, m, cfg.path("bronze"))
