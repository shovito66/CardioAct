#!/usr/bin/env python
"""Dataset figures of the paper, computed from the CardioACT folder only.

    python 05_dataset_figures.py [--data data/CardioAct-dataset] [--replot]

Step 1 summarizes the 40 sensor files into small tables in results/figures/data/ (about 1-2 min).
Step 2 draws the figures. --replot skips step 1 and reuses the tables.

    results/figures/fig_participants.png  (paper: fig:participants) recording period, hours of data,
                                          labeled windows and prompts answered, per participant
    results/figures/fig_labels.png        (paper: fig:labels) labeled windows per activity, time of
                                          day of the labels, samples per labeled window
    results/figures/fig_motion.png        (paper: fig:motion) phone acceleration during each activity
    results/figures/fig_medication.png    (paper: fig:medication) adherence per participant and
                                          bottle openings by hour
"""
from __future__ import annotations

import argparse

import figure_style as fs  # sets the non-interactive matplotlib backend
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import ACC, FIGURES, MIN_PARTICIPANTS, MIN_WINDOWS, data_arg, intensity_band, sensor_files

TAB = FIGURES / "data"
fs.use_style()


# --- step 1: summary tables ------------------------------------------------------------------
def summarize(data):
    """Per participant: minutes with data per day, samples per hour of day, prompts answered and
    timed out, and one row per labeled window (time, label, samples, mean |acceleration|)."""
    TAB.mkdir(parents=True, exist_ok=True)
    days, hours, lab_windows, prompts = [], [], [], []
    for f in sensor_files(data):
        sid = f.stem
        d = pd.read_parquet(f, columns=["window_id", "timestamp", "label", "prompt"] + ACC)
        minute = d["timestamp"].dt.floor("min")
        per_day = minute.drop_duplicates().dt.date.value_counts()               # minutes with data per day
        days.append(pd.DataFrame({"subject_id": sid, "date": per_day.index, "hours": per_day.values / 60}))
        h = d["timestamp"].dt.hour.value_counts()
        hours.append(pd.DataFrame({"subject_id": sid, "hour": h.index, "samples": h.values}))
        win = d.groupby("window_id").agg(prompt=("prompt", "first"))
        prompts.append({"subject_id": sid, "answered": int((win["prompt"] == "answered").sum()),
                        "timeout": int((win["prompt"] == "timeout").sum())})
        lab = d[d["label"].notna()].copy()
        # NaN when a sample has no acceleration value; a window without any is left NaN
        lab["acc_mag"] = np.sqrt((lab[ACC].astype(float) ** 2).sum(axis=1, min_count=1))
        lw = lab.groupby("window_id").agg(timestamp=("timestamp", "first"), label=("label", "first"),
                                          n_samples=("timestamp", "size"), acc_mag_mean=("acc_mag", "mean"))
        lab_windows.append(lw.reset_index().assign(subject_id=sid))
        print(f"  {sid}", end="", flush=True)
    print()
    pd.concat(days).to_csv(TAB / "daily_hours.csv", index=False)
    pd.concat(hours).to_csv(TAB / "samples_by_hour.csv", index=False)
    pd.DataFrame(prompts).to_csv(TAB / "prompts.csv", index=False)
    pd.concat(lab_windows).to_csv(TAB / "labeled_windows.csv", index=False)


class Summary:
    """The small inputs the figures need."""

    def __init__(self, data):
        self.daily = pd.read_csv(TAB / "daily_hours.csv")
        self.by_hour = pd.read_csv(TAB / "samples_by_hour.csv")
        self.prompts = pd.read_csv(TAB / "prompts.csv")
        self.lw = pd.read_csv(TAB / "labeled_windows.csv", parse_dates=["timestamp"])
        self.labels = pd.read_csv(data / "labels.csv")
        self.adherence_daily = pd.read_csv(data / "medication" / "adherence_daily.csv")
        self.events = pd.read_csv(data / "medication" / "pillsy_events.csv", parse_dates=["timestamp"])
        self.order = sorted(self.daily["subject_id"].unique(), key=lambda s: int(str(s)[1:]))   # P01 … P40
        self.hours = self.daily.groupby("subject_id")["hours"].sum().reindex(self.order)
        self.n_labels = self.lw.groupby("subject_id").size().reindex(self.order).fillna(0)
        p = self.prompts.set_index("subject_id").reindex(self.order)
        self.rate = p["answered"] / (p["answered"] + p["timeout"]).replace(0, np.nan)
        self.band = intensity_band(self.labels)


# --- drawing helpers -------------------------------------------------------------------------
def header(ax, title, sub=None, handles=None, panel=None, reserve_legend=False):
    """Title, optional subtitle and optional one-row legend stacked above the plot area.

    Distances are in points, so the three never overlap each other or the data. reserve_legend
    keeps an empty legend row so that titles of neighboring panels line up."""
    y = 4
    if reserve_legend and not handles:
        y += 17
    if handles:
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=len(handles), borderaxespad=0.4,
                  handlelength=1.4, handletextpad=0.5, columnspacing=1.6)
        y += 17
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, y), textcoords="offset points",
                    ha="left", va="bottom", color=fs.INK2, fontsize=8.5)
        y += 15
    ax.set_title(f"{panel}   {title}" if panel else title, pad=y + 4)


def median_line(ax, value, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(value, color=fs.INK2, lw=0.9, ls=(0, (4, 3)), zorder=3)


def draw_bars_by_participant(ax, values, order, horizontal=False):
    pos = np.arange(len(order))
    if horizontal:
        ax.barh(pos, values.values, height=fs.BAR, color=fs.BLUE, zorder=2)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.tick_params(axis="y", labelleft=False)
        fs.value_grid_only(ax, "x")
        median_line(ax, np.nanmedian(values.values), horizontal=False)
    else:
        ax.bar(pos, values.values, width=fs.BAR, color=fs.BLUE, zorder=2)
        ax.set_xlim(-0.7, len(order) - 0.3)
        ax.set_xticks(pos, order, rotation=90, fontsize=7.5)
        fs.value_grid_only(ax, "y")
        median_line(ax, np.nanmedian(values.values))


def draw_timeline(ax, d: Summary):
    """One row per participant: days with >= 1 h of sensor data and days with >= 1 label."""
    y = {s: i for i, s in enumerate(d.order)}
    dd = d.daily[d.daily["hours"] >= 1]
    ax.scatter(pd.to_datetime(dd["date"]), dd["subject_id"].map(y), marker="|", s=34, color=fs.GRAY, linewidths=1.3,
               zorder=2)
    ld = d.lw.assign(date=d.lw["timestamp"].dt.normalize()).drop_duplicates(["subject_id", "date"])
    ax.scatter(ld["date"], ld["subject_id"].map(y), s=9, color=fs.BLUE, linewidths=0, zorder=3)
    ax.set_yticks(range(len(d.order)), d.order, fontsize=7.5)
    ax.set_ylim(len(d.order) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.spines["left"].set_visible(False)


def timeline_handles():
    return [Line2D([], [], marker="|", ls="", color=fs.GRAY, markersize=9, mew=1.6, label="≥ 1 h of sensor data"),
            Line2D([], [], marker="o", ls="", color=fs.BLUE, markersize=4.5, label="≥ 1 activity label")]


def draw_label_counts(ax, d: Summary):
    stats = d.lw.groupby("label").agg(windows=("window_id", "size"), participants=("subject_id", "nunique"))
    stats = stats.sort_values("windows")
    ax.barh(range(len(stats)), stats["windows"], height=fs.BAR, color=[fs.INTENSITY[d.band[lab]] for lab in stats.index],
            zorder=2)
    for i, (n, p) in enumerate(zip(stats["windows"], stats["participants"])):
        ax.text(n + stats["windows"].max() * 0.012, i, f"{n}  ({p} pt.)", va="center", color=fs.INK2, fontsize=7.5)
    ax.set_yticks(range(len(stats)), stats.index, fontsize=8)
    ax.set_ylim(-0.6, len(stats) - 0.4)
    fs.value_grid_only(ax, "x")
    ax.set_xlim(0, stats["windows"].max() * 1.17)
    ax.set_xlabel("Labeled windows")


def draw_time_of_day(ax, d: Summary):
    s = d.by_hour.groupby("hour")["samples"].sum().reindex(range(24), fill_value=0)
    lab = d.lw["timestamp"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    ax.bar(range(24), 100 * lab / lab.sum(), width=fs.BAR, color=fs.BLUE, zorder=2)
    ax.plot(range(24), 100 * s / s.sum(), color=fs.ORANGE, lw=2, solid_capstyle="round", zorder=3)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlim(-0.7, 23.7)
    ax.set_ylabel("Share of total (%)")
    fs.value_grid_only(ax, "y")
    ax.legend(handles=[Patch(color=fs.BLUE, label="Labeled windows"),
                       Line2D([], [], color=fs.ORANGE, lw=2, label="All sensor samples")],
              loc="upper left", borderaxespad=0.6, handlelength=1.4)


def draw_window_size(ax, d: Summary):
    c = d.lw["n_samples"].clip(upper=5).value_counts().reindex(range(1, 6), fill_value=0)
    ax.bar(c.index, c.values, width=fs.BAR, color=fs.BLUE, zorder=2)
    for x, v in c.items():
        ax.text(x, v + c.max() * 0.03, f"{v / c.sum():.0%}", ha="center", va="bottom", color=fs.INK, fontsize=8)
    ax.set_ylim(0, c.max() * 1.15)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Samples in the window (nominal: 5)")
    ax.set_ylabel("Labeled windows")
    fs.value_grid_only(ax, "y")


# --- figures ---------------------------------------------------------------------------------
def fig_participants(d: Summary):
    fig = plt.figure(figsize=(12.5, 8.25), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[3.4, 1, 1, 1], wspace=0.04)
    ax0 = fig.add_subplot(gs[0])
    draw_timeline(ax0, d)
    header(ax0, "Recording period", "Each row is one participant.", timeline_handles(), panel="a")
    cols = [(d.hours, "Hours of data", "Hours", "b", "{:,.0f} h"),
            (d.n_labels, "Labeled windows", "Windows", "c", "{:,.0f}"),
            (100 * d.rate, "Prompts answered", "%", "d", "{:.0f}%")]
    for i, (vals, title, unit, panel, fmt) in enumerate(cols, start=1):
        ax = fig.add_subplot(gs[i], sharey=ax0)
        draw_bars_by_participant(ax, vals, d.order, horizontal=True)
        ax.tick_params(axis="y", labelleft=False)
        ax.set_xlabel(unit)
        if unit == "%":
            ax.set_xlim(0, 106)
            ax.set_xticks(range(0, 101, 25))
        header(ax, title, f"Dashed: median {fmt.format(np.nanmedian(vals.values))}", panel=panel, reserve_legend=True)
    fs.save(fig, FIGURES / "fig_participants.png")


def fig_labels(d: Summary):
    fig = plt.figure(figsize=(13, 6.3), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1])

    ax = fig.add_subplot(gs[:, 0])
    draw_label_counts(ax, d)
    fs.panel_title(ax, "a", "Activity labels")
    note = Line2D([], [], ls="none", label="(n pt.) = participants who used the label")
    ax.legend(handles=fs.intensity_handles() + [note], loc="lower right", title="Intensity", title_fontsize=8.5,
              alignment="left", handlelength=1.4)

    ax = fig.add_subplot(gs[0, 1])
    draw_time_of_day(ax, d)
    fs.panel_title(ax, "b", "Labeling time")

    ax = fig.add_subplot(gs[1, 1])
    draw_window_size(ax, d)
    fs.panel_title(ax, "c", "Samples per labeled window")

    fig.get_layout_engine().set(h_pad=0.08, hspace=0.04)
    fs.save(fig, FIGURES / "fig_labels.png")


def fig_motion(d: Summary):
    """Mean |acceleration| per labeled window for the activities of the activity task. Windows
    without any acceleration value are left out; values below 0.001 m/s² are drawn at 0.001."""
    st = d.lw.groupby("label").agg(n=("window_id", "size"), p=("subject_id", "nunique"))
    keep = st.index[(st["n"] >= MIN_WINDOWS) & (st["p"] >= MIN_PARTICIPANTS)]
    x = d.lw[d.lw["label"].isin(keep) & d.lw["acc_mag_mean"].notna()].copy()
    x["acc"] = x["acc_mag_mean"].clip(lower=1e-3)
    order = x.groupby("label")["acc"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 3.3))
    bp = ax.boxplot([x.loc[x["label"] == lab, "acc"] for lab in order], positions=range(len(order)), widths=0.55,
                    showfliers=False, patch_artist=True, medianprops=dict(color=fs.SURFACE, lw=1.8),
                    whiskerprops=dict(color=fs.MUTED, lw=1), capprops=dict(color=fs.MUTED, lw=1), boxprops=dict(lw=0))
    for patch, lab in zip(bp["boxes"], order):
        patch.set_facecolor(fs.INTENSITY[d.band[lab]])
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean |acceleration| in window\n(m/s², log scale)")
    fs.value_grid_only(ax, "y")
    ax.legend(handles=fs.intensity_handles(), loc="upper left", borderaxespad=0.6, handlelength=1.4)
    fs.save(fig, FIGURES / "fig_motion.png")


def fig_medication(d: Summary):
    adh = d.adherence_daily.groupby("subject_id")["status"].apply(lambda s: 100 * (s == "RECORDED").mean())
    adh = adh.sort_values(ascending=False)
    opens = d.events[d.events["event"] == "OPEN"]["timestamp"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.75), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")

    ax = axes[0]
    draw_bars_by_participant(ax, adh, list(adh.index))
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, 106)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Days with dose taken (%)")
    ax.annotate(f"Median {adh.median():.0f}%", xy=(len(adh) - 0.3, adh.median()), xytext=(0, 3),
                textcoords="offset points", ha="right", va="bottom", color=fs.BLACK, fontsize=8.5)
    fs.panel_title(ax, "a", "Adherence per participant")

    ax = axes[1]
    ax.bar(range(24), opens.values, width=fs.BAR, color=fs.BLUE, zorder=2)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlim(-0.7, 23.7)
    ax.set_ylabel("Bottle openings")
    fs.value_grid_only(ax, "y")
    fs.panel_title(ax, "b", "Bottle openings by hour")

    fig.get_layout_engine().set(w_pad=0.06, wspace=0.03)
    fs.save(fig, FIGURES / "fig_medication.png")


def main():
    ap = data_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--replot", action="store_true", help="reuse the tables in results/figures/data/")
    args = ap.parse_args()
    if not args.replot:
        summarize(args.data)
    elif not (TAB / "labeled_windows.csv").exists():
        raise SystemExit("no summary tables yet: run without --replot first")
    d = Summary(args.data)
    for f in (fig_participants, fig_labels, fig_motion, fig_medication):
        f(d)


if __name__ == "__main__":
    main()
