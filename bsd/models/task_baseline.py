"""Kiểm tra rò rỉ: mô hình chỉ biết loại run (rest/sleep) đạt bao nhiêu?

    python -m bsd.models.task_baseline --config configs/full32.yaml

Nếu nhãn giai đoạn ngủ gần như trùng với loại run thì mô hình có thể chỉ học "đây là run ngủ".
Hai baseline, cùng GroupKFold theo người như train.py:
  - "majority": mỗi loại run dự đoán lớp phổ biến nhất của loại run đó trong tập huấn luyện;
  - "balanced": Logistic Regression có class_weight="balanced" với đặc trưng duy nhất là loại run
    (cùng cách cân bằng lớp như các mô hình chính).
Kết quả ghi vào results/task_baseline.json.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold

from bsd.config import Config
from bsd.models.data import labeled, load_gold


def scores(y, p, n_classes) -> dict:  # giống bsd.models.train.scores, tránh import lightgbm
    return {"macro_f1": float(f1_score(y, p, average="macro", labels=list(range(n_classes)), zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(y, p)),
            "kappa": float(cohen_kappa_score(y, p)),
            "accuracy": float(np.mean(y == p))}

log = logging.getLogger("bsd.task_baseline")


def run(cfg: Config) -> dict:
    names = cfg["labels"]["names"]
    k = len(names)
    df = labeled(load_gold(cfg.path("gold")))
    y, groups, task = df["label"].to_numpy(), df["subject"].to_numpy(), df["task"].astype(str).to_numpy()
    n_splits = min(cfg["model"]["cv_folds"], len(np.unique(groups)))
    X = (task == "sleep").astype(float)[:, None]
    maj, bal = np.zeros_like(y), np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        overall = np.bincount(y[tr], minlength=k).argmax()
        for t in np.unique(task[te]):
            m_tr = task[tr] == t
            maj[te[task[te] == t]] = np.bincount(y[tr][m_tr], minlength=k).argmax() if m_tr.any() else overall
        bal[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict(X[te])
    counts = {t: dict(zip(names, np.bincount(y[task == t], minlength=k).tolist())) for t in np.unique(task)}
    res = {"n_folds": n_splits, "class_counts_by_task": counts,
           "majority": scores(y, maj, k), "balanced": scores(y, bal, k)}
    (cfg.path("results") / "task_baseline.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log.info("Baseline theo loại run: %s", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Config.load(a.config))


if __name__ == "__main__":
    main()
