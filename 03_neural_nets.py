#!/usr/bin/env python
"""Neural networks on the raw window signal, optionally with GPS and time-of-day context.

Input "raw": the raw IMU samples of the labeled window, shape (5 time steps x 9 channels: acc x/y/z,
gyro x/y/z, yaw/pitch/roll), standardized with training-fold statistics. Windows with fewer than 5
samples are zero-padded; a 10th channel marks real (1) vs. padded (0) steps.
Input "raw+context": the same sequence plus the 7 window-level context features of the traditional ML
models (GPS speed, log distance from home, GPS accuracy, GPS-available flag, hour sin/cos, weekend),
median-imputed and standardized with training-fold statistics. They are concatenated to the pooled
sequence representation just before the classification layer (late fusion; for the MLP, to the
flattened input).

Models: MLP, 1D-CNN, bidirectional GRU, Transformer (small: the input has only 5 steps).
Training: AdamW (lr 1e-3, weight decay 1e-4), batch 64, class-weighted cross-entropy, up to 150 epochs
with early stopping (patience 20) on the macro-F1 of a validation set of participants taken from the
training folds (20 %). Every configuration is trained with 3 seeds; fold scores are averaged over seeds.
Evaluation: the 5 subject-wise folds in splits.csv.

Outputs: results/nn_folds.csv, results/nn_results.csv, results/predictions/nn_*.csv
Results of (task, input) combinations that are not re-run are kept.

    python 03_neural_nets.py [--tasks activity intensity binary] [--inputs raw raw+context]
                             [--models mlp cnn gru transformer] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import importlib
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from common import IMU, N_FOLDS, RESULTS, TASKS, WINDOW_LEN, load_samples, load_windows, scores, task_frame, window_tensor

MODELS = ["mlp", "cnn", "gru", "transformer"]
IN_CH = len(IMU) + 1                                    # 9 IMU channels + mask
INPUTS = {"raw": "raw imu", "raw+context": "raw imu+context"}     # CLI name -> name in the results
CONTEXT = ["gps_speed", "gps_log_dist_home", "gps_accuracy", "gps_available", "hour_sin", "hour_cos", "weekend"]


# ---------------------------------------------------------------------------------------- models
def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """h: (B, T, C), mask: (B, T) -> (B, C) mean over real steps."""
    m = mask.unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def with_context(h: torch.Tensor, ctx) -> torch.Tensor:
    """Late fusion: append the window-level context features to the pooled representation."""
    return h if ctx is None else torch.cat([h, ctx], dim=1)


class MLP(nn.Module):
    def __init__(self, n_classes, ctx_dim=0, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WINDOW_LEN * IN_CH + ctx_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden // 2, n_classes))

    def forward(self, x, mask, ctx=None):
        return self.net(with_context(x.flatten(1), ctx))


class CNN(nn.Module):
    def __init__(self, n_classes, ctx_dim=0, ch=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(IN_CH, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
                                  nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch + ctx_dim, n_classes))

    def forward(self, x, mask, ctx=None):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.head(with_context(masked_mean(h, mask), ctx))


class GRU(nn.Module):
    def __init__(self, n_classes, ctx_dim=0, hidden=64, dropout=0.3):
        super().__init__()
        self.rnn = nn.GRU(IN_CH, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden + ctx_dim, n_classes))

    def forward(self, x, mask, ctx=None):
        h, _ = self.rnn(x)
        return self.head(with_context(masked_mean(h, mask), ctx))


class Transformer(nn.Module):
    def __init__(self, n_classes, ctx_dim=0, d=64, heads=4, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(IN_CH, d)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW_LEN, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d + ctx_dim, n_classes))

    def forward(self, x, mask, ctx=None):
        h = self.enc(self.inp(x) + self.pos, src_key_padding_mask=mask < 0.5)
        return self.head(with_context(masked_mean(h, mask), ctx))


ARCH = {"mlp": MLP, "cnn": CNN, "gru": GRU, "transformer": Transformer}


# -------------------------------------------------------------------------------------- training
def standardize(x, m, train_idx):
    real = m[train_idx].astype(bool)
    vals = x[train_idx][real]                           # (n_real_samples, 9)
    mu, sd = vals.mean(0), vals.std(0) + 1e-6
    z = (x - mu) / sd
    z = np.clip(z, -10, 10) * m[..., None]              # padded steps stay 0
    return np.concatenate([z, m[..., None]], axis=-1).astype(np.float32)


def standardize_context(c, train_idx):
    """Median-impute and z-score the context features with training-fold statistics."""
    med = np.nanmedian(c[train_idx], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    c = np.where(np.isnan(c), med, c)
    mu, sd = c[train_idx].mean(0), c[train_idx].std(0) + 1e-6
    return np.clip((c - mu) / sd, -10, 10).astype(np.float32)


def _ctx(c, idx):
    return None if c is None else torch.from_numpy(c[idx])


def predict(model, x, m, c=None, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            sl = slice(i, i + bs)
            out.append(model(torch.from_numpy(x[sl]), torch.from_numpy(m[sl]), _ctx(c, sl)).argmax(1).numpy())
    return np.concatenate(out)


def train_one(arch, n_classes, x, m, y, tr, va, seed, c=None, epochs=150, patience=20, bs=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ARCH[arch](n_classes, ctx_dim=0 if c is None else c.shape[1])
    cw = compute_class_weight("balanced", classes=np.arange(n_classes), y=y[tr]) if len(np.unique(y[tr])) == n_classes \
        else _safe_weights(y[tr], n_classes)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, mt, yt = torch.from_numpy(x[tr]), torch.from_numpy(m[tr]), torch.from_numpy(y[tr]).long()
    ct = None if c is None else torch.from_numpy(c[tr])
    best, best_state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(xt[b], mt[b], None if ct is None else ct[b]), yt[b]).backward()
            opt.step()
        f1 = f1_score(y[va], predict(model, x[va], m[va], None if c is None else c[va]), average="macro", zero_division=0)
        if f1 > best:
            best, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


def _safe_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    return w


def validation_subjects(subjects: np.ndarray, seed: int, frac=0.2) -> set:
    rng = np.random.default_rng(1000 + seed)
    s = np.array(sorted(set(subjects)))
    return set(rng.choice(s, size=max(1, int(round(frac * len(s)))), replace=False))


def merge_with_previous(new: pd.DataFrame, path) -> pd.DataFrame:
    """Keep earlier results of (task, input) pairs that were not re-run."""
    if path.exists():
        old = pd.read_csv(path)
        if "features" not in old.columns:                       # files written before the context input existed
            old["features"] = "raw imu"
        done = set(zip(new["task"], new["features"]))
        keep = [(t, f) not in done for t, f in zip(old["task"], old["features"])]
        new = pd.concat([old[keep], new], ignore_index=True)
    return new


def context_features(samples, windows):
    """The 7 window-level context features, computed exactly as in 02_traditional_ml.py."""
    ml = importlib.import_module("02_traditional_ml")
    return ml.window_features(samples, windows)[CONTEXT]


# ------------------------------------------------------------------------------------------ main
def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--inputs", nargs="*", default=list(INPUTS), choices=list(INPUTS))
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    windows, samples = load_windows(), load_samples()
    ctx_all = context_features(samples, windows) if "raw+context" in args.inputs else None
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    for task in args.tasks:
        w = task_frame(windows, task)
        enc = LabelEncoder().fit(w["y"])
        y = enc.transform(w["y"])
        x_raw, m = window_tensor(samples, w)
        subj = w["subject_id"].to_numpy()
        c_raw = None if ctx_all is None else \
            ctx_all.reindex(pd.MultiIndex.from_frame(w[["subject_id", "window_id"]])).to_numpy(np.float64)
        for inp in args.inputs:
            feat = INPUTS[inp]
            for arch in args.models:
                t0 = time.time()
                preds = []
                for seed in args.seeds:
                    pred = np.empty(len(w), dtype=int)
                    for k in range(1, N_FOLDS + 1):
                        te = np.flatnonzero(w["fold"].to_numpy() == k)
                        trval = np.flatnonzero(w["fold"].to_numpy() != k)
                        val_s = validation_subjects(subj[trval], seed + 10 * k)
                        va = trval[np.isin(subj[trval], list(val_s))]
                        tr = trval[~np.isin(subj[trval], list(val_s))]
                        x = standardize(x_raw, m, tr)
                        c = standardize_context(c_raw, tr) if inp == "raw+context" else None
                        model = train_one(arch, len(enc.classes_), x, m, y, tr, va, seed, c=c)
                        pred[te] = predict(model, x[te], m[te], None if c is None else c[te])
                        rows.append({"task": task, "features": feat, "model": arch, "seed": seed, "fold": k,
                                     "n_test": len(te), **scores(y[te], pred[te])})
                    preds.append(enc.inverse_transform(pred))
                out = w[["subject_id", "window_id", "fold", "y"]].copy()
                for s, p in zip(args.seeds, preds):
                    out[f"pred_seed{s}"] = p
                suffix = "" if inp == "raw" else "_context"
                out.to_csv(RESULTS / "predictions" / f"nn_{task}_{arch}{suffix}.csv", index=False)
                r = pd.DataFrame([q for q in rows if q["task"] == task and q["model"] == arch and q["features"] == feat])
                per_fold = r.groupby("fold")[["macro_f1", "balanced_accuracy", "accuracy"]].mean()
                print(f"{task:9s} {inp:12s} {arch:11s} macro-F1 {per_fold.macro_f1.mean():.3f} ± "
                      f"{per_fold.macro_f1.std():.3f}  BA {per_fold.balanced_accuracy.mean():.3f}  "
                      f"acc {per_fold.accuracy.mean():.3f}  ({time.time() - t0:.0f} s)", flush=True)

    folds = merge_with_previous(pd.DataFrame(rows), RESULTS / "nn_folds.csv")
    folds.to_csv(RESULTS / "nn_folds.csv", index=False)
    per_fold = folds.groupby(["task", "features", "model", "fold"], sort=False)[
        ["macro_f1", "balanced_accuracy", "accuracy"]].mean()
    summ = per_fold.groupby(["task", "features", "model"], sort=False).agg(["mean", "std"])
    summ.columns = [f"{mm}_{s}" for mm, s in summ.columns]
    summ.reset_index().to_csv(RESULTS / "nn_results.csv", index=False)


if __name__ == "__main__":
    main()
