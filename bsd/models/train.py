"""Huấn luyện & đánh giá: baseline đơn phương thức, kết hợp sớm/muộn, kiểm định hoán vị.

    python -m bsd.models.train --config configs/pilot.yaml

Mọi đánh giá dùng GroupKFold theo người: không epoch nào của người kiểm tra lọt vào tập huấn luyện.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bsd.config import Config
from bsd.models.data import feature_sets, group_folds, load_gold, prepare

log = logging.getLogger("bsd.train")
warnings.filterwarnings("ignore", category=UserWarning)


def models(seed: int) -> dict:
    return {
        "LogReg": make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
        "RandomForest": make_pipeline(SimpleImputer(), RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1,
            random_state=seed)),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                                       class_weight="balanced", random_state=seed, verbose=-1),
    }


def scores(y, p, n_classes) -> dict:
    return {"macro_f1": f1_score(y, p, average="macro", labels=list(range(n_classes)), zero_division=0),
            "balanced_acc": balanced_accuracy_score(y, p),
            "kappa": cohen_kappa_score(y, p),
            "accuracy": float(np.mean(y == p))}


def cv_predict(model, X: np.ndarray, y: np.ndarray, folds: list, n_classes: int):
    """Trả về xác suất out-of-fold (n, k) và chỉ số fold của mỗi mẫu. ``folds`` từ group_folds()."""
    proba = np.zeros((len(y), n_classes))
    fold = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(folds):
        m = clone(model).fit(X[tr], y[tr])
        pr = m.predict_proba(X[te])
        proba[np.ix_(te, m.classes_)] = pr
        fold[te] = f
    return proba, fold


def corrected_ttest(a, b, n_splits: int) -> float:
    """Kiểm định t cặp có hiệu chỉnh của Nadeau & Bengio (2003) cho điểm theo fold.

    Các fold có tập huấn luyện trùng nhau nên điểm theo fold không độc lập; Wilcoxon/t thường
    cho p quá lạc quan. Hiệu chỉnh phương sai bằng (1/k + n_test/n_train) với n_test/n_train = 1/(k-1).
    """
    d = np.asarray(b) - np.asarray(a)
    k = len(d)
    if k < 2 or d.std(ddof=1) == 0:
        return float("nan")
    t = d.mean() / np.sqrt((1 / k + 1 / (n_splits - 1)) * d.var(ddof=1))
    return float(2 * t_dist.sf(abs(t), k - 1))


def per_fold(y, pred, fold, n_classes) -> list[dict]:
    return [scores(y[fold == f], pred[fold == f], n_classes) for f in np.unique(fold)]


def permutation_models(mcfg: dict) -> list[str]:
    return list(mcfg.get("permutation_models") or [mcfg.get("permutation_model", "LightGBM | EEG")])


def permutation_test(mcfg: dict, key: str, df: pd.DataFrame, sets: dict, y, groups, folds, k: int, real: float) -> dict:
    """Hoán vị nhãn TRONG từng người rồi chạy lại toàn bộ CV của mô hình ``key`` ("tên mô hình | bộ đặc trưng")."""
    mname, set_name = (x.strip() for x in key.split("|"))
    X = df[sets[set_name]].to_numpy(np.float32)
    model = models(mcfg["random_state"])[mname]
    rng = np.random.default_rng(mcfg["random_state"])
    null = []
    for i in range(mcfg["n_permutations"]):
        yp = y.copy()
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            yp[idx] = rng.permutation(yp[idx])
        pr, _ = cv_predict(model, X, yp, folds, k)
        null.append(scores(yp, pr.argmax(1), k)["macro_f1"])
        log.info("%s: hoán vị %d/%d: macroF1=%.3f", key, i + 1, mcfg["n_permutations"], null[-1])
    return {"model": key, "macro_f1": float(real), "null_mean": float(np.mean(null)),
            "null_95": float(np.quantile(null, 0.95)), "null_max": float(np.max(null)),
            "p_value": float((1 + np.sum(np.array(null) >= real)) / (1 + len(null))), "n": len(null)}


def run_permutation_only(cfg: Config, key: str) -> dict:
    """Chỉ chạy kiểm định hoán vị cho một mô hình và ghi thêm vào metrics.json có sẵn."""
    mcfg, k = cfg["model"], len(cfg["labels"]["names"])
    raw = load_gold(cfg.path("gold"))
    sets = feature_sets(raw)
    df = prepare(raw, sets["EEG+fMRI"], bool(mcfg.get("subject_norm", False)))
    y, groups = df["label"].to_numpy(), df["subject"].to_numpy()
    folds = group_folds(groups, min(mcfg["cv_folds"], len(np.unique(groups))))
    mname, set_name = (x.strip() for x in key.split("|"))
    proba, _ = cv_predict(models(mcfg["random_state"])[mname], df[sets[set_name]].to_numpy(np.float32), y, folds, k)
    res = permutation_test(mcfg, key, df, sets, y, groups, folds, k, scores(y, proba.argmax(1), k)["macro_f1"])
    path = cfg.path("results") / "metrics.json"
    summary = json.loads(path.read_text())
    first = summary["permutation_test"]
    summary.setdefault("permutation_tests", {first["model"]: first})[key] = res
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    log.info("%s", res)
    return res


def run(cfg: Config) -> dict:
    mcfg, names = cfg["model"], cfg["labels"]["names"]
    k = len(names)
    subject_norm = bool(mcfg.get("subject_norm", False))
    raw = load_gold(cfg.path("gold"))
    sets = feature_sets(raw)
    df = prepare(raw, sets["EEG+fMRI"], subject_norm)
    y, groups = df["label"].to_numpy(), df["subject"].to_numpy()
    n_splits = min(mcfg["cv_folds"], len(np.unique(groups)))
    folds = group_folds(groups, n_splits)          # cùng các fold cho mọi cấu hình
    log.info("%d epoch có nhãn, %d người, %d fold, phân bố lớp %s, chuẩn hóa theo người: %s", len(df),
             len(np.unique(groups)), n_splits, np.bincount(y, minlength=k).tolist(), subject_norm)

    results, oof, fold_scores = [], {}, {}
    fold = None
    for set_name, cols in sets.items():
        X = df[cols].to_numpy(np.float32)
        for mname, model in models(mcfg["random_state"]).items():
            t = time.time()
            proba, fold = cv_predict(model, X, y, folds, k)
            pred = proba.argmax(1)
            key = f"{mname} | {set_name}"
            oof[key] = proba
            fold_scores[key] = per_fold(y, pred, fold, k)
            results.append({"model": mname, "features": set_name, "n_features": len(cols),
                            "fit_seconds": time.time() - t, **scores(y, pred, k)})
            log.info("%-28s macroF1=%.3f kappa=%.3f", key, results[-1]["macro_f1"], results[-1]["kappa"])

    # Kết hợp muộn: trung bình xác suất của mô hình EEG và fMRI (cùng các fold ở trên).
    for mname in ("LogReg", "LightGBM"):
        proba = (oof[f"{mname} | EEG"] + oof[f"{mname} | fMRI"]) / 2
        pred = proba.argmax(1)
        key = f"{mname} late-fusion | EEG+fMRI"
        oof[key] = proba
        fold_scores[key] = per_fold(y, pred, fold, k)
        results.append({"model": f"{mname} (late fusion)", "features": "EEG+fMRI (late)",
                        "n_features": len(sets["EEG+fMRI"]), "fit_seconds": 0.0, **scores(y, pred, k)})
        log.info("%-28s macroF1=%.3f kappa=%.3f", key, results[-1]["macro_f1"], results[-1]["kappa"])

    res = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    best_key = f"{res.iloc[0]['model'].replace(' (late fusion)', ' late-fusion')} | " \
               f"{res.iloc[0]['features'].replace(' (late)', '')}"
    best_pred = oof[best_key].argmax(1)

    # Kiểm định hoán vị cho từng mô hình trong model.permutation_models (mặc định chỉ "LightGBM | EEG").
    # Mỗi mô hình có mức ngẫu nhiên riêng, nên phải so điểm với phân bố hoán vị của CHÍNH mô hình đó.
    perm = {}
    for key in permutation_models(mcfg):
        real = scores(y, oof[key].argmax(1), k)["macro_f1"]
        perm[key] = permutation_test(mcfg, key, df, sets, y, groups, folds, k, real)
    main_perm = next(iter(perm.values()))

    # So sánh LightGBM EEG với hai cách kết hợp EEG+fMRI theo fold. Wilcoxon cặp (với 8 fold, p nhỏ
    # nhất là 2/2^8 = 0,0078) và kiểm định t có hiệu chỉnh Nadeau-Bengio (thận trọng hơn).
    base = [s["macro_f1"] for s in fold_scores["LightGBM | EEG"]]
    wilcoxon_tests = {}
    for name, key in (("early_fusion", "LightGBM | EEG+fMRI"), ("late_fusion", "LightGBM late-fusion | EEG+fMRI")):
        comp = [s["macro_f1"] for s in fold_scores[key]]
        wilcoxon_tests[name] = {
            "baseline": "LightGBM | EEG", "compared": key,
            "mean_diff": float(np.mean(comp) - np.mean(base)),
            "p_value": float(wilcoxon(base, comp).pvalue) if len(base) >= 5 else None,
            "p_corrected_ttest": corrected_ttest(base, comp, n_splits),
            "folds_improved": int(sum(c > b for b, c in zip(base, comp))), "n_folds": len(base)}
    wil = wilcoxon_tests["early_fusion"]["p_value"]

    X = df[sets["EEG+fMRI"]].to_numpy(np.float32)
    # Độ quan trọng đặc trưng (LightGBM trên toàn bộ dữ liệu, gain)
    full = clone(models(mcfg["random_state"])["LightGBM"]).fit(X, y)
    imp = pd.DataFrame({"feature": sets["EEG+fMRI"], "gain": full.booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)

    out = cfg.path("results")
    res.to_csv(out / "model_comparison.csv", index=False)
    imp.to_csv(out / "feature_importance.csv", index=False)
    pred_df = df[["subject", "task", "run", "epoch", "label"]].copy()
    pred_df["pred"] = best_pred
    for i, n in enumerate(names):
        pred_df[f"p_{n}"] = oof[best_key][:, i]
    pred_df.to_parquet(out / "predictions.parquet", index=False)
    summary = {
        "n_epochs": int(len(df)), "n_subjects": int(len(np.unique(groups))), "n_folds": n_splits,
        "class_counts": dict(zip(names, np.bincount(y, minlength=k).tolist())),
        "best": best_key, "best_scores": scores(y, best_pred, k),
        "confusion_matrix_best": confusion_matrix(y, best_pred, labels=list(range(k))).tolist(),
        "subject_norm": subject_norm,
        "permutation_test": main_perm,     # mô hình đầu tiên trong model.permutation_models
        "permutation_tests": perm,
        "wilcoxon_eeg_vs_fusion_p": wil,   # giữ để tương thích: EEG vs kết hợp SỚM
        "wilcoxon": wilcoxon_tests,
        "fold_scores": fold_scores,
        "chance_macro_f1": main_perm["null_mean"],
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    log.info("Tốt nhất: %s  macroF1=%.3f | hoán vị p=%.3f", best_key, summary["best_scores"]["macro_f1"], main_perm["p_value"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--permutation-only", metavar="MÔ_HÌNH",
                    help='chỉ chạy hoán vị cho một mô hình, ví dụ "LightGBM | fMRI", rồi ghi thêm vào metrics.json')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.permutation_only:
        run_permutation_only(Config.load(a.config), a.permutation_only)
    else:
        run(Config.load(a.config))


if __name__ == "__main__":
    main()
