"""Thu nạp dữ liệu từ kho S3 công khai của OpenNeuro (không cần tài khoản AWS).

Dùng REST API ListObjectsV2 qua HTTPS nên chỉ cần thư viện chuẩn của Python.
Tải theo từng đối tượng (subject) để xử lý cuốn chiếu, tránh phải giữ 313 GB trên đĩa.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

_KEY_RE = re.compile(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", re.S)
_TOKEN_RE = re.compile(r"<NextContinuationToken>([^<]*)</NextContinuationToken>")
_RUN_RE = re.compile(r"task-(?P<task>[a-z]+)_run-(?P<run>\d+)", re.I)


def list_objects(base: str, prefix: str) -> list[tuple[str, int]]:
    """Liệt kê (key, size) dưới một prefix, tự phân trang."""
    url0 = f"{base}?list-type=2&prefix={urllib.parse.quote(prefix)}"
    out, token = [], None
    while True:
        url = url0 + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        xml = _get(url).decode()
        out += [(k, int(s)) for k, s in _KEY_RE.findall(xml)]
        m = _TOKEN_RE.search(xml)
        if not m:
            return out
        token = m.group(1)


def _get(url: str, retries: int = 4, timeout: float = 120) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            log.warning("Lỗi tải %s (%s), thử lại...", url, e)
            time.sleep(2 ** i)
    raise RuntimeError("unreachable")


@dataclass
class RunFiles:
    task: str
    run: int
    eeg: dict[str, str] = field(default_factory=dict)   # ext -> key (.vhdr/.eeg/.vmrk)
    fmri: str | None = None                             # key của NIfTI

    @property
    def name(self) -> str:
        return f"task-{self.task}_run-{self.run}"

    @property
    def complete(self) -> bool:
        return self.fmri is not None and {".vhdr", ".eeg", ".vmrk"} <= set(self.eeg)


@dataclass
class SubjectManifest:
    subject: str
    runs: list[RunFiles]
    labels_key: str
    sizes: dict[str, int]

    @property
    def total_bytes(self) -> int:
        keys = [self.labels_key] + [k for r in self.runs for k in [*r.eeg.values(), r.fmri] if k]
        return sum(self.sizes.get(k, 0) for k in keys)


def build_manifest(base: str, ds: str, subject: str, tasks: list[str],
                   fmri_source: str = "processed", max_sleep_runs: int | None = None) -> SubjectManifest:
    """Ghép file EEG, fMRI và nhãn của một đối tượng theo (task, run).

    Tên file trong sourcedata không đồng nhất (``Sub-04``, ``sub-02 _task``...), nên
    khớp bằng regex ``task-..._run-N`` thay vì dựng tên cố định.
    """
    sizes: dict[str, int] = {}
    runs: dict[tuple[str, int], RunFiles] = {}

    for key, size in list_objects(base, f"{ds}/sub-{subject}/eeg/"):
        sizes[key] = size
        m = _RUN_RE.search(key)
        if not m:
            continue
        r = runs.setdefault((m["task"].lower(), int(m["run"])), RunFiles(m["task"].lower(), int(m["run"])))
        r.eeg[Path(key).suffix] = key

    if fmri_source == "processed":
        fprefix = f"{ds}/sourcedata/fMRI_processed_file_1/sub-{subject}/"
    else:
        fprefix = f"{ds}/sub-{subject}/func/"
    for key, size in list_objects(base, fprefix):
        if not key.endswith(".nii.gz"):
            continue
        sizes[key] = size
        m = _RUN_RE.search(key)
        if m and (m["task"].lower(), int(m["run"])) in runs:
            runs[(m["task"].lower(), int(m["run"]))].fmri = key

    selected = sorted((r for r in runs.values() if r.task in tasks and r.complete),
                      key=lambda r: (r.task, r.run))
    if max_sleep_runs is not None:
        sleep = [r for r in selected if r.task == "sleep"][:max_sleep_runs]
        selected = [r for r in selected if r.task != "sleep"] + sleep

    labels_key = f"{ds}/sourcedata/sub-{subject}-sleep-stage.tsv"
    return SubjectManifest(subject, selected, labels_key, sizes)


def download_key(base: str, key: str, dest_root: Path, expected_size: int | None = None) -> Path:
    """Tải 1 object về ``dest_root/<key>``; bỏ qua nếu đã có đủ dung lượng."""
    dest = dest_root / key
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{base}/{urllib.parse.quote(key)}"
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(8 << 20):
                    f.write(chunk)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise OSError(f"kích thước sai {tmp.stat().st_size} != {expected_size}")
            tmp.rename(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            log.warning("Tải %s lỗi (%s), thử lại %d", key, e, i + 1)
            time.sleep(2 ** i)
    raise RuntimeError(f"Không tải được {key}")


def download_subject(base: str, manifest: SubjectManifest, dest_root: Path, n_threads: int = 4) -> dict:
    """Tải song song toàn bộ file của một đối tượng. Trả về map key -> đường dẫn cục bộ."""
    keys = [manifest.labels_key] + [k for r in manifest.runs for k in [*r.eeg.values(), r.fmri] if k]
    t0 = time.time()
    with ThreadPoolExecutor(n_threads) as ex:
        paths = list(ex.map(lambda k: download_key(base, k, dest_root, manifest.sizes.get(k)), keys))
    log.info("sub-%s: tải %.2f GB trong %.0f s", manifest.subject, manifest.total_bytes / 1e9, time.time() - t0)
    return dict(zip(keys, paths))
