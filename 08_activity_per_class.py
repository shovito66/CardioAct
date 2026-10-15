#!/usr/bin/env python
"""Per-class F1 of the 16-class activity task (paper: fig:per_class).

    python 08_activity_per_class.py

Compares the best motion-only model (XGBoost on IMU features) with the best traditional model given
GPS and time-of-day context (logistic regression on IMU + GPS + time features), using the test-fold
predictions saved by 02_traditional_ml.py. Every labeled window is predicted once, by the model
trained on the other four folds, so the predictions of the five folds are pooled before the
per-class F1 is computed. The chance level of a class is its share of the windows: the expected F1
of a classifier that guesses each class with its frequency.

Writes results/tables/activity_per_class_f1.csv and results/figures/fig_activity_per_class.png.
"""
from __future__ import annotations

import figure_style as fs  # sets the non-interactive matplotlib backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import f1_score, precision_recall_fscore_support

from common import FIGURES, RESULTS, TABLES

PRED = RESULTS / "predictions"
MODELS = {   # key: (prediction file, legend label, color as in fig_landscape)
    "motion": ("ml_activity_imu_xgb.csv", "Motion only (XGBoost)", fs.BLUE),
    "context": ("ml_activity_imu+context_logreg.csv", "Motion + GPS + time (logistic regression)", fs.GREEN),
}
fs.use_style(black_text=True)


def per_class_table() -> pd.DataFrame:
    cols = {}
    for key, (fname, _, _) in MODELS.items():
        d = pd.read_csv(PRED / fname)
        classes = d["y"].value_counts().index            # most frequent first
        f1 = precision_recall_fscore_support(d["y"], d["pred"], labels=classes, zero_division=0)[2]
        cols[key] = pd.Series(f1, index=classes)
        fold_macro = np.mean([f1_score(g["y"], g["pred"], average="macro", zero_division=0) for _, g in d.groupby("fold")])
        print(f"  {key:8s} macro-F1: fold mean {fold_macro:.3f} (as in the results table), pooled {f1.mean():.3f}")
    n = d["y"].value_counts()
    t = pd.DataFrame({"windows": n, "chance_f1": n / n.sum(), "f1_motion": cols["motion"], "f1_context": cols["context"]})
    return t.loc[n.index]


def figure(t: pd.DataFrame):
    x = np.arange(len(t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 2.3))
    for off, key in ((-w / 2, "motion"), (w / 2, "context")):
        _, label, color = MODELS[key]
        ax.bar(x + off, t[f"f1_{key}"], width=w, color=color, edgecolor=fs.SURFACE, linewidth=0.8, zorder=2, label=label)
    ax.hlines(t["chance_f1"], x - w, x + w, color=fs.BLACK, lw=1.4, zorder=3)
    ax.set_xticks(x, [f"{a} ({n})" for a, n in zip(t.index, t["windows"])], rotation=30, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.6, len(t) - 0.4)
    top = t[["f1_motion", "f1_context", "chance_f1"]].to_numpy().max()
    ax.set_ylim(0, top * 1.04)                       # no headroom: the legend sits beside the tall bars
    ax.set_yticks(np.arange(0, top, 0.1))
    ax.set_ylabel("F1 score")
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=MODELS[k][2], label=MODELS[k][1]) for k in MODELS]
    handles.append(Line2D([], [], color=fs.BLACK, lw=1.4, label="Chance (share of the class)"))
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.4,
              borderaxespad=0.2, labelspacing=0.3)
    fs.save(fig, FIGURES / "fig_activity_per_class.png")


def main():
    if not (PRED / MODELS["motion"][0]).exists():
        raise SystemExit("no saved predictions: run 02_traditional_ml.py first")
    TABLES.mkdir(parents=True, exist_ok=True)
    t = per_class_table()
    t.round(4).to_csv(TABLES / "activity_per_class_f1.csv", index_label="activity")
    print(t.round(3).to_string())
    figure(t)


if __name__ == "__main__":
    main()
