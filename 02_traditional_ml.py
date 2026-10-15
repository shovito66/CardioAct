#!/usr/bin/env python
"""Traditional machine learning on hand-crafted window features.

Feature sets
    imu          per channel (acc x/y/z, gyro x/y/z, yaw/pitch/roll, |acc|, |gyro|): mean, std, min, max,
                 median, plus the number of samples in the window (56 features)
    imu+context  imu + GPS speed, distance from home (log), GPS accuracy, GPS-available flag,
                 hour of day (sin/cos) and weekend flag

Models: majority class, logistic regression, k-nearest neighbors, SVM (RBF), random forest, XGBoost.
Class-balanced weights wherever the model supports them. Evaluation: the 5 subject-wise folds in
splits.csv (train on 4 folds, test on the held-out participants).

Outputs: results/ml_folds.csv (one row per task x features x model x fold), results/ml_results.csv
(mean and SD over folds), results/predictions/ml_*.csv

    python 02_traditional_ml.py [--tasks activity intensity] [--models logreg rf ...]
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from common import ACC, GYRO, IMU, N_FOLDS, RESULTS, TASKS, load_samples, load_windows, scores, task_frame

FEATURE_SETS = ["imu", "imu+context"]
MODELS = ["majority", "logreg", "knn", "svm", "rf", "xgb"]


# ------------------------------------------------------------------------------------- features
def window_features(samples: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    s = samples.copy()
    s["acc_mag"] = np.sqrt((s[ACC] ** 2).sum(axis=1, min_count=1))
    s["gyro_mag"] = np.sqrt((s[GYRO] ** 2).sum(axis=1, min_count=1))
    chans = IMU + ["acc_mag", "gyro_mag"]
    g = s.groupby(["subject_id", "window_id"])
    f = g[chans].agg(["mean", "std", "min", "max", "median"])
    f.columns = [f"{c}_{stat}" for c, stat in f.columns]
    f[[c for c in f.columns if c.endswith("_std")]] = f[[c for c in f.columns if c.endswith("_std")]].fillna(0.0)
    f["n_samples"] = g.size()

    ctx = pd.DataFrame(index=f.index)
    ctx["gps_speed"] = g["gps_speed"].mean()
    ctx["gps_log_dist_home"] = np.log1p(g["gps_dist_home"].median())
    ctx["gps_accuracy"] = g["gps_accuracy"].median()
    ctx["gps_available"] = g["gps_dist_home"].count().gt(0).astype(float)
    t = windows.set_index(["subject_id", "window_id"])["timestamp"].reindex(f.index)
    t = pd.to_datetime(t)
    hour = t.dt.hour + t.dt.minute / 60
    ctx["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    ctx["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    ctx["weekend"] = (t.dt.dayofweek >= 5).astype(float)
    return f.join(ctx)


def columns(feats: pd.DataFrame, fs: str) -> list[str]:
    ctx = ["gps_speed", "gps_log_dist_home", "gps_accuracy", "gps_available", "hour_sin", "hour_cos", "weekend"]
    imu = [c for c in feats.columns if c not in ctx]
    return imu if fs == "imu" else imu + ctx


# --------------------------------------------------------------------------------------- models
def make_model(name: str, seed: int = 0):
    imp = SimpleImputer(strategy="median")
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    if name == "knn":
        return make_pipeline(imp, StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance"))
    if name == "svm":
        return make_pipeline(imp, StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced"))
    if name == "rf":
        return make_pipeline(imp, RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                         class_weight="balanced_subsample", n_jobs=-1, random_state=seed))
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=4, random_state=seed)
    raise ValueError(name)


def fit(model, name, x, y):
    if name == "xgb":
        model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(x, y)
    return model


def merge_with_previous(new: pd.DataFrame, path) -> pd.DataFrame:
    """Keep earlier results of tasks that were not re-run, so `--tasks binary` adds rather than replaces."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["task"].isin(new["task"].unique())], new], ignore_index=True)
    return new


# ----------------------------------------------------------------------------------------- main
def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--features", nargs="*", default=FEATURE_SETS)
    ap.add_argument("--models", nargs="*", default=MODELS)
    args = ap.parse_args()

    windows, samples = load_windows(), load_samples()
    feats = window_features(samples, windows)
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)

    rows = []
    for task in args.tasks:
        w = task_frame(windows, task)
        enc = LabelEncoder().fit(w["y"])
        y_all = enc.transform(w["y"])
        X = feats.reindex(pd.MultiIndex.from_frame(w[["subject_id", "window_id"]]))
        for fs in args.features:
            x_all = X[columns(feats, fs)].to_numpy(np.float32)
            for name in args.models:
                if name == "majority" and fs != args.features[0]:
                    continue                                    # identical for every feature set
                t0 = time.time()
                pred = np.empty(len(w), dtype=int)
                for k in range(1, N_FOLDS + 1):
                    te = (w["fold"] == k).to_numpy()
                    m = fit(make_model(name), name, x_all[~te], y_all[~te])
                    pred[te] = m.predict(x_all[te])
                    sc = scores(y_all[te], pred[te])
                    rows.append({"task": task, "features": "-" if name == "majority" else fs, "model": name,
                                 "fold": k, "n_test": int(te.sum()), **sc})
                out = w[["subject_id", "window_id", "fold", "y"]].assign(pred=enc.inverse_transform(pred))
                out.to_csv(RESULTS / "predictions" / f"ml_{task}_{fs}_{name}.csv", index=False)
                last = pd.DataFrame(rows[-N_FOLDS:])
                print(f"{task:9s} {fs:12s} {name:9s} macro-F1 {last.macro_f1.mean():.3f} ± {last.macro_f1.std():.3f}  "
                      f"BA {last.balanced_accuracy.mean():.3f}  acc {last.accuracy.mean():.3f}  ({time.time() - t0:.0f} s)",
                      flush=True)

    folds = merge_with_previous(pd.DataFrame(rows), RESULTS / "ml_folds.csv")
    folds.to_csv(RESULTS / "ml_folds.csv", index=False)
    summ = folds.groupby(["task", "features", "model"], sort=False)[["macro_f1", "balanced_accuracy", "accuracy"]].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.reset_index().to_csv(RESULTS / "ml_results.csv", index=False)


if __name__ == "__main__":
    main()
