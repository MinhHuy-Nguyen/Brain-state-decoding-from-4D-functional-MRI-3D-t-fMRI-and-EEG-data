"""Đường cong học: macro-F1 trên người mới thay đổi thế nào theo SỐ NGƯỜI huấn luyện?

    python -m bsd.models.learning_curve --config configs/full32.yaml

Giữ nguyên các fold kiểm tra của bsd.models.train, chỉ chọn ngẫu nhiên n người trong tập huấn luyện của mỗi
fold (lặp ``--repeats`` lần). Nhờ vậy mọi mức n được chấm trên CÙNG những người kiểm tra; so sánh hai lần chạy
với hai nhóm người khác nhau (ví dụ 8 người và 32 người) thì trộn lẫn ảnh hưởng của lượng dữ liệu và của nhóm người.
Kết quả: results/learning_curve.json
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from bsd.config import Config
from bsd.models.data import feature_sets, group_folds, load_gold, prepare, subsample_folds
from bsd.models.train import cv_predict, models, scores

log = logging.getLogger("bsd.learning_curve")


def run(cfg: Config, sizes: list[int], repeats: int, key: str) -> dict:
    mcfg, k = cfg["model"], len(cfg["labels"]["names"])
    raw = load_gold(cfg.path("gold"))
    sets = feature_sets(raw)
    df = prepare(raw, sets["EEG+fMRI"], bool(mcfg.get("subject_norm", False)))
    y, groups = df["label"].to_numpy(), df["subject"].to_numpy()
    folds = group_folds(groups, min(mcfg["cv_folds"], len(np.unique(groups))))
    mname, set_name = (x.strip() for x in key.split("|"))
    X, model = df[sets[set_name]].to_numpy(np.float32), models(mcfg["random_state"])[mname]
    full = min(len(np.unique(groups[tr])) for tr, _ in folds)
    rows = []
    for n in [s for s in sizes if s < full] + [full]:
        runs = []
        for rep in range(repeats if n < full else 1):      # đủ người thì chỉ có một cách chọn
            fs = folds if n == full else subsample_folds(folds, y, groups, n, rep, k)
            proba, _ = cv_predict(model, X, y, fs, k)
            runs.append(float(scores(y, proba.argmax(1), k)["macro_f1"]))
        rows.append({"train_subjects": int(n), "macro_f1_mean": float(np.mean(runs)), "macro_f1_runs": runs})
        log.info("%2d người huấn luyện: macro-F1 %.3f %s", n, rows[-1]["macro_f1_mean"], np.round(runs, 3).tolist())
    out = {"model": key, "n_folds": len(folds), "repeats": repeats, "curve": rows}
    (cfg.path("results") / "learning_curve.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full32.yaml")
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 7, 14, 21])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", default="LightGBM | EEG")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Config.load(a.config), a.sizes, a.repeats, a.model)


if __name__ == "__main__":
    main()
