"""Đọc cấu hình YAML và cung cấp đường dẫn chuẩn hóa cho toàn bộ pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> "Config":
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        root = Path(root) if root else path.resolve().parent.parent
        return cls(raw=raw, root=root)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, name: str) -> Path:
        p = Path(self.raw["paths"][name])
        p = p if p.is_absolute() else self.root / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def dataset_id(self) -> str:
        return self.raw["dataset"]["id"]

    @property
    def s3_base(self) -> str:
        return self.raw["dataset"]["s3_base"].rstrip("/")
