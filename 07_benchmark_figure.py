#!/usr/bin/env python
"""Every model on every task in one figure (paper appendix: fig:landscape).

    python 07_benchmark_figure.py

Reads the fold-level results of scripts 02 and 03 and writes results/figures/fig_landscape.png:
macro-F1 (mean ± SD over the 5 subject-wise folds) per model and input, one panel per task.
The dashed line marks the majority-class baseline.
"""
from __future__ import annotations

import figure_style as fs  # sets the non-interactive matplotlib backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import FIGURES, TASKS, fold_scores, summarize

INPUTS = {                                                   # input -> (legend label, color)
    "imu": ("ML · IMU", fs.BLUE),
    "imu+context": ("ML · IMU + GPS + time", fs.GREEN),
    "raw imu": ("NN · raw IMU", fs.ORANGE),
    "raw imu+context": ("NN · raw IMU + GPS + time", fs.PURPLE),
}
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "knn": "k-NN", "svm": "SVM (RBF)",
         "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP", "cnn": "1D-CNN", "gru": "BiGRU",
         "transformer": "Transformer"}
ML_ORDER = ["logreg", "knn", "svm", "rf", "xgb"]
NN_ORDER = ["mlp", "cnn", "gru", "transformer"]
TITLE = {"activity": "Activity (16 classes)", "intensity": "Intensity (3 classes)",
         "binary": "Sedentary vs. active (2 classes)"}
fs.use_style(large=True)


def rows_for(summary, task):
    """Fixed row order: baseline, ML on IMU, ML on IMU + context, NN on raw IMU, NN on raw IMU + context."""
    t = summary[summary["task"] == task].set_index(["features", "model"])
    rows = [("-", "majority")] + [("imu", m) for m in ML_ORDER] + [("imu+context", m) for m in ML_ORDER] + \
           [("raw imu", m) for m in NN_ORDER] + [("raw imu+context", m) for m in NN_ORDER]
    out = [{"features": f, "model": m, "mean": t.loc[(f, m), "macro_f1_mean"], "sd": t.loc[(f, m), "macro_f1_std"]}
           for f, m in rows if (f, m) in t.index]
    return pd.DataFrame(out)


def draw_task(ax, summary, task, show_labels):
    d = rows_for(summary, task)
    starts = np.flatnonzero(d["features"].ne(d["features"].shift()).to_numpy())
    gap = {int(i): 0.45 for i in starts if i > 0}             # small space between input groups
    y, pos = 0.0, []
    for i in range(len(d)):
        y += gap.get(i, 0) + (1 if i else 0)
        pos.append(y)
    pos = np.array(pos)
    colors = [fs.LIGHT_GRAY if f == "-" else INPUTS[f][1] for f in d["features"]]
    ax.barh(pos, d["mean"], height=0.74, color=colors, zorder=2,
            xerr=d["sd"], error_kw=dict(ecolor=fs.ERRBAR, elinewidth=0.8, capsize=1.6))
    xmax = (d["mean"] + d["sd"]).max()
    for p, m, s in zip(pos, d["mean"], d["sd"]):
        ax.text(m + s + xmax * 0.02, p, f"{m:.2f}", va="center", fontsize=8.5, color=fs.BLACK)
    maj = d.loc[d["model"] == "majority", "mean"].iloc[0]
    ax.axvline(maj, color=fs.BLACK, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.set_yticks(pos, [NAMES[m] for m in d["model"]])
    ax.tick_params(axis="y", labelleft=show_labels)
    ax.set_ylim(pos[-1] + 0.6, pos[0] - 0.6)
    ax.set_xlim(0, xmax * 1.2)
    ax.set_xlabel("Macro-F1")
    ax.grid(axis="y", visible=False)


def main():
    summary = summarize(fold_scores())
    tasks = [t for t in TASKS if t in set(summary["task"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(11, 4.6), layout="constrained", sharey=True)
    for i, (ax, task) in enumerate(zip(np.atleast_1d(axes), tasks)):
        draw_task(ax, summary, task, show_labels=(i == 0))
        fs.panel_title(ax, "abc"[i], TITLE[task], pad=5)
    handles = [Patch(color=fs.LIGHT_GRAY, label="Majority class")] + \
              [Patch(color=c, label=label) for label, c in INPUTS.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               handlelength=1.3, columnspacing=1.4)
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.02)
    fs.save(fig, FIGURES / "fig_landscape.png", dpi=220, pad=0.08)


if __name__ == "__main__":
    main()
