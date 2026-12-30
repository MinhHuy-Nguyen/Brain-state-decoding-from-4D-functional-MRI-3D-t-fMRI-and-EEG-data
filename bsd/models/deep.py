"""Mô hình học sâu hai nhánh: CNN 1D trên EEG thô + MLP trên đặc trưng vùng não fMRI.

    python -m bsd.models.deep --config configs/pilot.yaml --mode fusion --epochs 25

``--mode``: eeg | fmri | fusion. Đánh giá GroupKFold theo người, dùng đúng các fold của bsd.models.train
(bsd.models.data.group_folds). Chuẩn hóa:
  - ``model.subject_norm: false`` (mặc định): mean/std từng kênh EEG và từng đặc trưng fMRI tính trên
    tập HUẤN LUYỆN của fold rồi áp cho tập kiểm tra (không dùng dữ liệu người kiểm tra).
  - ``model.subject_norm: true``: chuẩn hóa trong từng người (cách cũ, "transductive").
Chạy được trên CPU; có GPU thì thêm ``--device cuda``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from bsd.config import Config
from bsd.models.data import group_folds, load_gold, prepare
from bsd.models.train import scores

log = logging.getLogger("bsd.deep")


class EEGBranch(nn.Module):
    def __init__(self, n_ch: int, out: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, 32, 50, stride=6), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(8), nn.Dropout(0.3),
            nn.Conv1d(32, 64, 8, padding=4), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64, out, 8, padding=4), nn.BatchNorm1d(out), nn.ReLU(), nn.AdaptiveAvgPool1d(1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FMRIBranch(nn.Module):
    def __init__(self, d: int, out: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.4),
                                 nn.Linear(128, out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class FusionNet(nn.Module):
    def __init__(self, n_ch: int, d_fmri: int, n_classes: int, mode: str):
        super().__init__()
        self.mode = mode
        self.eeg = EEGBranch(n_ch) if mode in ("eeg", "fusion") else None
        self.fmri = FMRIBranch(d_fmri) if mode in ("fmri", "fusion") else None
        d = 64 * (2 if mode == "fusion" else 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, n_classes))

    def forward(self, xe, xf):
        z = [b(x) for b, x in ((self.eeg, xe), (self.fmri, xf)) if b is not None]
        return self.head(torch.cat(z, 1))


def load_arrays(cfg: Config, subject_norm: bool):
    raw = load_gold(cfg.path("gold"))
    fcols = [c for c in raw.columns if c.startswith("fmri_")]
    df = prepare(raw, fcols, subject_norm)
    silver = cfg.path("silver")
    eeg = []
    for (s, t, r), g in df.groupby(["subject", "task", "run"], sort=False):
        arr = np.load(silver / f"sub-{s}" / f"sub-{s}_task-{t}_run-{r}_eeg-epochs.npy").astype(np.float32)
        eeg.append(arr[g["epoch"].to_numpy()])
    df = pd.concat([g for _, g in df.groupby(["subject", "task", "run"], sort=False)])
    xe = np.concatenate(eeg)
    if subject_norm:   # chuẩn hóa EEG theo người và theo kênh
        for s in df["subject"].unique():
            m = (df["subject"] == s).to_numpy()
            mu = xe[m].mean(axis=(0, 2), keepdims=True)
            sd = xe[m].std(axis=(0, 2), keepdims=True) + 1e-6
            xe[m] = np.clip((xe[m] - mu) / sd, -10, 10)
    xf = df[fcols].to_numpy(np.float32)            # có thể còn NaN (fMRI thiếu) -> xử lý trong fold
    return df.reset_index(drop=True), xe, xf


def _fold_normalize(xe, xf, tr, te, subject_norm: bool):
    """Trả về (Xe_tr, Xf_tr, Xe_te, Xf_te) đã chuẩn hóa; thống kê chỉ lấy từ tập huấn luyện."""
    if subject_norm:   # đã chuẩn hóa theo người trong load_arrays; NaN fMRI -> 0 (= trung bình)
        f = np.nan_to_num(xf)
        return xe[tr], f[tr], xe[te], f[te]
    mu_e = xe[tr].mean(axis=(0, 2), keepdims=True)
    sd_e = xe[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    mu_f = np.nanmean(xf[tr], axis=0)
    sd_f = np.nanstd(xf[tr], axis=0) + 1e-6
    ne = lambda a: np.clip((a - mu_e) / sd_e, -10, 10).astype(np.float32)   # noqa: E731
    nf = lambda a: np.nan_to_num((a - mu_f) / sd_f).astype(np.float32)      # noqa: E731
    return ne(xe[tr]), nf(xf[tr]), ne(xe[te]), nf(xf[te])


def run(cfg: Config, mode: str = "fusion", epochs: int | None = None, device: str = "cpu") -> dict:
    mcfg = cfg["model"]
    epochs = epochs or mcfg.get("deep_epochs", 25)
    subject_norm = bool(mcfg.get("subject_norm", False))
    seed = int(mcfg.get("random_state", 42))
    k = len(cfg["labels"]["names"])
    df, xe, xf = load_arrays(cfg, subject_norm)
    y, groups = df["label"].to_numpy(), df["subject"].to_numpy()
    pred = np.zeros_like(y)
    n_splits = min(mcfg["cv_folds"], len(np.unique(groups)))
    fold_res = []
    for fold, (tr, te) in enumerate(group_folds(groups, n_splits)):
        torch.manual_seed(seed + fold)             # seed riêng cho mỗi fold: kết quả không phụ thuộc thứ tự
        Xe_tr, Xf_tr, Xe_te, Xf_te = _fold_normalize(xe, xf, tr, te, subject_norm)
        model = FusionNet(xe.shape[1], xf.shape[1], k, mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        w = torch.tensor(len(tr) / (k * np.bincount(y[tr], minlength=k) + 1), dtype=torch.float32)
        lossf = nn.CrossEntropyLoss(weight=w.to(device))
        Xe, Xf, Y = torch.from_numpy(Xe_tr), torch.from_numpy(Xf_tr), torch.from_numpy(y[tr])
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Y))
            for i in range(0, len(Y), 32):
                b = perm[i:i + 32]
                opt.zero_grad()
                loss = lossf(model(Xe[b].to(device), Xf[b].to(device)), Y[b].to(device))
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred[te] = model(torch.from_numpy(Xe_te).to(device), torch.from_numpy(Xf_te).to(device)).argmax(1).cpu().numpy()
        fold_res.append(scores(y[te], pred[te], k))
        log.info("%s | fold %d (%d người): %s", mode, fold, len(np.unique(groups[te])), fold_res[-1])
    res = {"mode": mode, "epochs": epochs, "subject_norm": subject_norm, **scores(y, pred, k),
           "fold_macro_f1": [float(r["macro_f1"]) for r in fold_res]}
    out = cfg.path("results") / "deep_metrics.json"
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres[mode] = res
    out.write_text(json.dumps(allres, indent=1))
    pd.DataFrame({"subject": groups, "label": y, "pred": pred}).to_parquet(
        cfg.path("results") / f"deep_predictions_{mode}.parquet", index=False)
    log.info("Kết quả %s: %s", mode, res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--mode", default="fusion", choices=["eeg", "fmri", "fusion"])
    ap.add_argument("--epochs", type=int, default=None,
                    help="mặc định: model.deep_epochs trong config, hoặc 25")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Config.load(a.config), a.mode, a.epochs, a.device)


if __name__ == "__main__":
    main()
