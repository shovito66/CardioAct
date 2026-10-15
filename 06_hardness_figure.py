#!/usr/bin/env python
"""Factors associated with benchmark difficulty (paper: fig:hardness and its paragraph).

    python 06_hardness_figure.py [--replot]

Needs the outputs of 00_dataset_stats.py and 01_make_windows.py. Writes:

    results/figures/fig_hardness.png      a  share of labeled windows in which the phone was not
                                             moving, per activity of the activity task
                                          b  XGBoost with time of day only, motion only, and both,
                                             on the benchmark folds
    results/hardness/hardness_numbers.csv every number quoted in the figure and the paper text
    results/hardness/time_vs_motion.csv   fold-level scores behind panel b

"Not moving" means a mean |user acceleration| below 0.01 m/s² in the window. Windows without any
acceleration value (44 of 2,218) are left out of the shares. --replot reuses time_vs_motion.csv
instead of training the 30 XGBoost models again (about 2 min).
"""
from __future__ import annotations

import argparse
import importlib
import warnings

import figure_style as fs  # sets the non-interactive matplotlib backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.preprocessing import LabelEncoder

from common import ACC, FIGURES, N_FOLDS, RESULTS, load_samples, load_windows, scores, task_frame

ml = importlib.import_module("02_traditional_ml")      # features and XGBoost settings of the benchmark

OUT = RESULTS / "hardness"
STILL = 0.01                                           # m/s²
TASKS = ["activity", "intensity"]
TIME = ["hour_sin", "hour_cos", "weekend"]
FEATURE_SETS = [("time only", "Time only", fs.ORANGE), ("motion only", "Motion only", fs.BLUE),
                ("motion + time", "Motion + time", fs.GREEN)]
TASK_NAME = {"activity": "Activity\n(16 classes)", "intensity": "Intensity\n(3 classes)"}
INTENSITY_SHORT = {"sedentary": "Sedentary", "light": "Light", "mvpa": "Moderate–vigorous"}
fs.use_style(large=True)


# --------------------------------------------------------------------------------------- numbers
def still_windows(windows, samples):
    """Labeled windows with their mean |acceleration| and a not-moving flag; windows without any
    acceleration value are dropped."""
    s = samples.copy()
    s["acc_mag"] = np.sqrt((s[ACC] ** 2).sum(axis=1, min_count=1))
    m = s.groupby(["subject_id", "window_id"])["acc_mag"].mean().rename("acc_mean").reset_index()
    w = windows.merge(m, on=["subject_id", "window_id"])
    w = w[w["acc_mean"].notna()].copy()
    w["still"] = w["acc_mean"] < STILL
    return w


def time_vs_motion(windows, samples):
    """XGBoost on time-of-day features only, motion features only, and both; benchmark folds."""
    feats = ml.window_features(samples, windows)
    motion = ml.columns(feats, "imu")
    sets = {"time only": TIME, "motion only": motion, "motion + time": motion + TIME}
    rows = []
    for task in TASKS:
        w = task_frame(windows, task)
        y = LabelEncoder().fit_transform(w["y"])
        X = feats.reindex(pd.MultiIndex.from_frame(w[["subject_id", "window_id"]]))
        for name, cols in sets.items():
            x = X[cols].to_numpy(np.float32)
            for k in range(1, N_FOLDS + 1):
                te = (w["fold"] == k).to_numpy()
                m = ml.fit(ml.make_model("xgb"), "xgb", x[~te], y[~te])
                rows.append({"task": task, "features": name, "fold": k, **scores(y[te], m.predict(x[te]))})
            last = pd.DataFrame(rows[-N_FOLDS:])
            print(f"  {task:9s} {name:14s} macro-F1 {last['macro_f1'].mean():.3f} ± {last['macro_f1'].std():.3f}",
                  flush=True)
    return pd.DataFrame(rows)


def numbers_table(w, per, tv):
    per_label = pd.read_csv(RESULTS / "dataset_stats" / "per_label.csv")
    n_windows = int(pd.read_csv(RESULTS / "dataset_stats" / "per_subject.csv")["n_windows"].sum())
    n_lab = int(per_label["windows"].sum())
    rows = [
        ("labeled windows", n_lab),
        ("all windows", n_windows),
        ("windows per label (1 in N)", round(n_windows / n_lab)),
        ("share of labels that are 'Work'", round(per_label.set_index("label").loc["Work", "share"], 3)),
        ("activities", len(per_label)),
        ("activities with < 10 windows", int((per_label["windows"] < 10).sum())),
        ("activities from a single participant", int((per_label["participants"] == 1).sum())),
        ("labeled windows without acceleration (left out)", n_lab - len(w)),
        (f"labeled windows with phone not moving (< {STILL} m/s²)", round(w["still"].mean(), 4)),
    ]
    rows += [(f"phone not moving: {a}", round(v, 4)) for a, v in per.sort_values(ascending=False).items()]
    for (task, name), v in tv.groupby(["task", "features"])["macro_f1"].mean().items():
        rows.append((f"{task}: XGBoost {name} macro-F1", round(v, 3)))
    both = tv[tv["features"] == "motion + time"].set_index(["task", "fold"])["macro_f1"]
    for task in TASKS:
        best_single = tv[(tv["task"] == task) & (tv["features"] != "motion + time")].groupby("fold")["macro_f1"].max()
        rows.append((f"{task}: folds where motion + time beats both single sets", int((both[task] > best_single).sum())))
    return pd.DataFrame(rows, columns=["quantity", "value"], dtype=object)


# --------------------------------------------------------------------------------------- figure
def draw_still(ax, per, band):
    order = per.sort_values().index                                   # most still at the top
    ax.barh(range(len(order)), 100 * per[order], height=0.7, color=[fs.INTENSITY[band[a]] for a in order], zorder=2)
    for i, a in enumerate(order):
        ax.text(100 * per[a] + 1.2, i, f"{100 * per[a]:.0f}%", va="center", fontsize=8.5, color=fs.BLACK)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("Labeled windows with the phone not moving")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=fs.INTENSITY[k], label=v) for k, v in INTENSITY_SHORT.items()],
              loc="lower right", handlelength=1.2, handleheight=0.6, labelspacing=0.12, borderpad=0.1,
              borderaxespad=0.1, fontsize=9)                          # beside the short Walk/Drive/Travel bars


def draw_time_vs_motion(ax, tv):
    summ = tv.groupby(["task", "features"])["macro_f1"].agg(["mean", "std"]).reset_index()
    x = np.arange(len(TASKS))
    wdt = 0.26
    top = (summ["mean"] + summ["std"]).max()
    for j, (key, label, col) in enumerate(FEATURE_SETS):
        s = summ[summ["features"] == key].set_index("task").reindex(TASKS)
        xs = x + (j - 1) * wdt
        ax.bar(xs, s["mean"], width=wdt * 0.88, color=col, zorder=2, label=label, yerr=s["std"],
               error_kw=dict(ecolor=fs.ERRBAR, elinewidth=0.8, capsize=2))
        for xx, v, sd in zip(xs, s["mean"], s["std"]):
            ax.text(xx, v + sd + top * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=fs.BLACK)
    ax.set_xticks(x, [TASK_NAME[t] for t in TASKS])
    ax.set_ylim(0, top * 1.12)
    ax.set_ylabel("Macro-F1")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", handlelength=1.3, borderaxespad=0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replot", action="store_true", help="reuse results/hardness/time_vs_motion.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    windows, samples = load_windows(), load_samples()
    band = windows.dropna(subset=["activity"]).groupby("activity")["intensity"].first()   # bar colors

    w = still_windows(windows, samples)
    per = w[w["activity"].notna()].groupby("activity")["still"].mean()
    if args.replot and (OUT / "time_vs_motion.csv").exists():
        tv = pd.read_csv(OUT / "time_vs_motion.csv")
    else:
        print("time of day vs. motion (XGBoost):")
        tv = time_vs_motion(windows, samples)
        tv.to_csv(OUT / "time_vs_motion.csv", index=False)

    num = numbers_table(w, per, tv)
    num.to_csv(OUT / "hardness_numbers.csv", index=False)
    print(num.to_string(index=False))

    fig = plt.figure(figsize=(10, 3.4), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0])
    draw_still(ax, per, band)
    fs.panel_title(ax, "a", "The phone is usually not moving", pad=5)
    ax = fig.add_subplot(gs[1])
    draw_time_vs_motion(ax, tv)
    fs.panel_title(ax, "b", "Time of day vs. motion (XGBoost)", pad=5)
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.04)
    fs.save(fig, FIGURES / "fig_hardness.png", dpi=220, pad=0.08)


if __name__ == "__main__":
    main()
