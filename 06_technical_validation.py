#!/usr/bin/env python
"""Technical validation of the dataset (paper: Technical Validation), computed from the CardioAct folder only.

    python 06_technical_validation.py [--data data/CardioAct-dataset] [--reconciliation PATH]

Checks recording continuity, sensor values, agreement between the activity reports and sensor channels
that do not use the label, the delivered prompt schedule, the reconstructed clock times of P01 and the
consistency of the two medication sources (about 30 s).

Writes results/technical_validation/:
    summary_numbers.csv            every number quoted in the Technical Validation section
    per_participant_quality.csv    one row per participant: gaps, completeness, missing values, prompts
    daily_coverage.csv             hours with data per participant and calendar day
    label_sensor_consistency.csv   per activity: phone not moving, GPS speed > 5 m/s, near the usual place
and the figures
    results/figures/fig_recording_quality.png          (paper: fig:quality) coverage per day, window
                                                       spacing, samples per window
    results/figures/fig_label_sensor_consistency.png   (paper: fig:label_sensor) activity reports
                                                       against independent sensor channels

--reconciliation takes the per-participant log of the cleaning script, which is not released because
it lists participant identifiers. With it, the script also writes cleaning_reconciliation.csv and checks
that the cleaned row counts equal the released samples; without it, that check is skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import figure_style as fs  # sets the non-interactive matplotlib backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from common import (ACC, ATT, FIGURES, GPS, GYRO, MIN_PARTICIPANTS, MIN_WINDOWS, RESULTS, data_arg,
                    intensity_band, sensor_files)

OUT = RESULTS / "technical_validation"
STILL = 0.01            # m/s^2: mean |acceleration| below this means the phone is not moving
VEHICLE = 5.0           # m/s (18 km/h): faster than walking or running
USUAL = 100.0           # m: within this distance of the participant's most frequent location
fs.use_style(large=True)


# --- per participant -----------------------------------------------------------------------------
def per_participant(f: Path):
    """Quality numbers, labeled windows, daily coverage, samples per window and the histogram of the
    time between window starts, for one sensor file."""
    sid = f.stem
    d = pd.read_parquet(f, columns=["window_id", "timestamp"] + ACC + GYRO + ATT + GPS
                        + ["label", "prompt", "app_model_label"])
    d["acc_mag"] = np.sqrt((d[ACC] ** 2).sum(axis=1, min_count=1))
    d["gyro_mag"] = np.sqrt((d[GYRO] ** 2).sum(axis=1, min_count=1))
    g = d.groupby("window_id", sort=True)
    w = g.agg(start=("timestamp", "first"), n=("timestamp", "size"), prompt=("prompt", "first"),
              label=("label", "first"), app=("app_model_label", "first"), acc=("acc_mag", "mean"),
              speed=("gps_speed", "mean"), dist=("gps_dist_home", "median"), gps_n=("gps_dist_home", "count"))
    w = w.sort_values("start")
    gap = w["start"].diff().dt.total_seconds().dropna()

    # daily coverage: minutes with at least one sample, per calendar day
    minutes = d["timestamp"].dt.floor("min").drop_duplicates()
    per_day = minutes.dt.normalize().value_counts().sort_index() / 60

    miss = {f"missing_{c}": d[c].isna().mean() for c in ["acc_x", "gyro_x", "yaw", "gps_speed", "gps_accuracy",
                                                         "gps_dist_home", "gps_altitude"]}
    acc_q = d["acc_mag"].quantile([0.5, 0.95, 0.99]).to_numpy()
    att = d[ATT]
    prompts = w[w["prompt"].isin(["answered", "timeout"])]
    p_hour = prompts["start"].dt.hour
    lab = w[w["label"].notna()].copy()
    first_prompt = prompts["start"].min()
    row = {
        "subject_id": sid, "samples": len(d), "windows": len(w), "days_with_data": len(per_day),
        "median_gap_s": gap.median(), "share_gap_9_11s": gap.between(9, 11).mean(),
        "share_gap_over_1min": (gap > 60).mean(), "share_gap_over_1h": (gap > 3600).mean(),
        "share_windows_5plus": (w["n"] >= 5).mean(), "share_windows_gps": (w["gps_n"] > 0).mean(),
        "gps_accuracy_median_m": d["gps_accuracy"].median(),
        "share_gps_accuracy_over_100m": (d["gps_accuracy"].dropna() > 100).mean(),
        "acc_mag_p50": acc_q[0], "acc_mag_p95": acc_q[1], "acc_mag_p99": acc_q[2], "acc_mag_max": d["acc_mag"].max(),
        "samples_acc_over_40": int((d["acc_mag"] > 40).sum()),
        "gyro_mag_p99": d["gyro_mag"].quantile(0.99),
        "attitude_out_of_range": int(((att.abs() > np.pi + 1e-6).sum(axis=1) > 0).sum()),
        "prompts": len(prompts), "answered": int((prompts["prompt"] == "answered").sum()),
        "prompt_days": prompts["start"].dt.normalize().nunique(),
        "prompts_per_prompt_day": len(prompts) / max(prompts["start"].dt.normalize().nunique(), 1),
        "share_prompts_outside_8_21": ((p_hour < 8) | (p_hour >= 21)).mean() if len(prompts) else np.nan,
        "prompt_span_days": (prompts["start"].max() - first_prompt).days + 1 if len(prompts) else 0,
        "labels": len(lab),
        "share_labels_after_day14": ((lab["start"] - first_prompt).dt.days >= 14).mean() if len(lab) else np.nan,
        **miss,
    }
    lab["subject_id"] = sid
    cov = pd.DataFrame({"subject_id": sid, "date": per_day.index, "hours": per_day.values})
    counts = w["n"].clip(upper=6).value_counts()
    hist, _ = np.histogram(np.log10(gap[gap > 0]), bins=np.linspace(-1, 6, 141))
    print(f"  {sid}", end="", flush=True)
    return row, lab.reset_index(), cov, counts, hist


# --- medication ----------------------------------------------------------------------------------
def medication(data: Path) -> dict:
    """Bottle openings and closings, and their agreement with the daily dose log."""
    ev = pd.read_csv(data / "medication" / "pillsy_events.csv", parse_dates=["timestamp"]).sort_values(
        ["subject_id", "timestamp"])
    log = pd.read_csv(data / "medication" / "adherence_daily.csv", parse_dates=["date"])
    nxt = ev.groupby("subject_id")[["event", "timestamp"]].shift(-1)
    opens = ev[ev["event"] == "OPEN"].copy()
    nx = nxt.loc[opens.index]
    paired = (nx["event"] == "CLOSE") & ((nx["timestamp"] - opens["timestamp"]).dt.total_seconds() <= 1800)
    dur = (nx["timestamp"] - opens["timestamp"]).dt.total_seconds()[paired]

    rec = log[log["status"] == "RECORDED"]
    same_time = (pd.to_datetime(rec["dose_time"]).dt.strftime("%H:%M") == rec["reminder_time"].astype(str).str[:5])

    both = sorted(set(ev["subject_id"]) & set(log["subject_id"]))
    opens["date"] = opens["timestamp"].dt.normalize()
    open_days = opens.groupby(["subject_id", "date"]).size().rename("opens").reset_index()
    lb = log[log["subject_id"].isin(both)].merge(open_days, on=["subject_id", "date"], how="left")
    lb["opened"] = lb["opens"].fillna(0) > 0
    xt = pd.crosstab(lb["status"], lb["opened"])

    # first opening of the day relative to the scheduled reminder time
    first = opens.groupby(["subject_id", "date"])["timestamp"].min().rename("first_open").reset_index()
    lt = log.merge(first, on=["subject_id", "date"], how="inner")
    rem = pd.to_datetime(lt["date"].dt.strftime("%Y-%m-%d") + " " + lt["reminder_time"].astype(str).str[:5])
    diff_min = (lt["first_open"] - rem).dt.total_seconds() / 60
    return {
        "events": len(ev), "event_participants": ev["subject_id"].nunique(),
        "opens": int((ev["event"] == "OPEN").sum()), "closes": int((ev["event"] == "CLOSE").sum()),
        "share_opens_closed_within_30min": paired.mean(), "open_duration_median_s": dur.median(),
        "log_days": len(log), "log_participants": log["subject_id"].nunique(),
        "share_recorded": (log["status"] == "RECORDED").mean(),
        "share_recorded_dose_time_equals_reminder": same_time.mean(),
        "participants_with_both": len(both), "log_days_with_both": len(lb),
        "recorded_with_open": int(xt.loc["RECORDED", True]) if True in xt.columns else 0,
        "recorded_without_open": int(xt.loc["RECORDED", False]) if False in xt.columns else 0,
        "missed_with_open": int(xt.loc["MISSED", True]) if "MISSED" in xt.index and True in xt.columns else 0,
        "missed_without_open": int(xt.loc["MISSED", False]) if "MISSED" in xt.index and False in xt.columns else 0,
        "days_open_and_reminder": len(diff_min),
        "first_open_minus_reminder_median_min": diff_min.median(),
        "share_first_open_within_1h_of_reminder": (diff_min.abs() <= 60).mean(),
    }


# --- activity reports against sensor channels ----------------------------------------------------
def label_sensor_table(lab: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """For the activities of the activity task: share of labeled windows in which the phone was not
    moving, the GPS speed exceeded VEHICLE, and the phone was within USUAL of the usual place."""
    st = lab.groupby("label").agg(windows=("window_id", "size"), participants=("subject_id", "nunique"))
    keep = st.index[(st["windows"] >= MIN_WINDOWS) & (st["participants"] >= MIN_PARTICIPANTS)]
    x = lab[lab["label"].isin(keep)]
    gps = x[x["gps_n"] > 0]
    t = pd.DataFrame({
        "windows": x.groupby("label").size(),
        "still": x.dropna(subset=["acc"]).assign(s=lambda v: v["acc"] < STILL).groupby("label")["s"].mean(),
        "gps_available": x.assign(g=x["gps_n"] > 0).groupby("label")["g"].mean(),
        "vehicle_speed": gps.dropna(subset=["speed"]).assign(v=lambda v: v["speed"] > VEHICLE).groupby("label")["v"].mean(),
        "at_usual_place": gps.dropna(subset=["dist"]).assign(u=lambda v: v["dist"] <= USUAL).groupby("label")["u"].mean(),
    })
    t["band"] = intensity_band(labels).reindex(t.index)
    return t.sort_values("windows", ascending=False)


def reconciliation(path: Path, s: dict):
    """Per-participant row counts of the cleaning steps (private log) against the released samples."""
    r = pd.read_csv(path)
    keep = ["subject_id", "n_rows_raw", "drop_no_imu_or_time", "drop_repeated_sample_id", "drop_frozen_copies",
            "n_rows_clean", "n_labelled_windows_raw", "n_labelled_windows_clean"]
    r = r[keep].rename(columns={"n_labelled_windows_raw": "labeled_windows_raw",
                                "n_labelled_windows_clean": "labeled_windows_clean"})
    r.to_csv(OUT / "cleaning_reconciliation.csv", index=False)
    s["raw_rows"] = int(r["n_rows_raw"].sum())
    s["removed_frozen"] = int(r["drop_frozen_copies"].sum())
    s["removed_no_imu_or_time"] = int(r["drop_no_imu_or_time"].sum())
    s["removed_repeated_id"] = int(r["drop_repeated_sample_id"].sum())
    s["clean_rows"] = int(r["n_rows_clean"].sum())
    s["clean_rows_match_release"] = bool(s["clean_rows"] == s["samples"])
    s["labeled_windows_raw"] = int(r["labeled_windows_raw"].sum())


# --- figures -------------------------------------------------------------------------------------
def fig_recording(cov: pd.DataFrame, counts: pd.Series, hist: np.ndarray):
    cov = cov.copy()
    cov["day"] = cov.groupby("subject_id")["date"].transform(lambda s: (s - s.min()).dt.days)
    order = sorted(cov["subject_id"].unique(), key=lambda s: int(s[1:]))
    ndays = int(cov["day"].max()) + 1
    m = np.full((len(order), ndays), np.nan)
    for i, sid in enumerate(order):
        c = cov[cov["subject_id"] == sid]
        m[i, c["day"].to_numpy()] = c["hours"].to_numpy()
    fig = plt.figure(figsize=(12, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1])
    ax = fig.add_subplot(gs[:, 0])
    cmap = LinearSegmentedColormap.from_list("cov", ["#eef4fc", fs.INTENSITY["sedentary"], fs.BLUE, fs.INTENSITY["mvpa"]])
    cmap.set_bad("white")
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=24, interpolation="nearest")
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.set_xlabel("Day since the participant's first day of data")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label("Hours with data")
    fs.panel_title(ax, "a", "Recording coverage per day", pad=5)

    ax = fig.add_subplot(gs[0, 1])
    edges = np.linspace(-1, 6, 141)
    centers = 10 ** ((edges[:-1] + edges[1:]) / 2)
    ax.bar(centers, hist / hist.sum() * 100, width=np.diff(10 ** edges), color=fs.BLUE, align="center")
    ax.set_xscale("log")
    ax.set_xlim(1, 1e5)
    ax.set_xlabel("Time between window starts (s)")
    ax.set_ylabel("Share of intervals (%)")
    for xv, txt in ((10, "10 s"), (60, "1 min"), (3600, "1 h")):
        ax.axvline(xv, color=fs.BLACK, lw=0.7, ls=(0, (3, 3)))
        ax.text(xv * 1.1, ax.get_ylim()[1] * 0.92, txt, fontsize=8.5)
    fs.value_grid_only(ax, "y")
    fs.panel_title(ax, "b", "Window spacing", pad=5)

    ax = fig.add_subplot(gs[1, 1])
    c = counts.reindex(range(1, 7), fill_value=0)
    ax.bar(range(1, 7), c.values / c.sum() * 100, color=fs.BLUE, width=fs.BAR)
    ax.set_xticks(range(1, 7), ["1", "2", "3", "4", "5", ">5"])
    ax.set_xlabel("Samples per window (all windows)")
    ax.set_ylabel("Share of windows (%)")
    for xv, v in zip(range(1, 7), c.values / c.sum() * 100):
        ax.text(xv, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5)
    fs.value_grid_only(ax, "y")
    fs.panel_title(ax, "c", "Samples per window", pad=5)
    fs.save(fig, FIGURES / "fig_recording_quality.png", dpi=220, pad=0.08)


def fig_label_sensor(t: pd.DataFrame):
    t = t.sort_values("at_usual_place")                          # most home-bound activity at the top
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, layout="constrained")
    cols = [("still", "a", "Phone not moving"), ("vehicle_speed", "b", f"GPS speed > {VEHICLE:.0f} m/s"),
            ("at_usual_place", "c", f"Within {USUAL:.0f} m of usual place")]
    for ax, (col, p, title) in zip(axes, cols):
        v = 100 * t[col]
        ax.barh(range(len(t)), v, color=[fs.INTENSITY[b] for b in t["band"]], height=0.7, zorder=2)
        for i, x in enumerate(v):
            ax.text(x + 1.5, i, f"{x:.0f}%", va="center", fontsize=8.5)
        top = 50 if col == "vehicle_speed" else 100              # vehicle speed is rare: finer scale
        step = 10 if top == 50 else 25
        ax.set_xlim(0, top * 1.1)
        ax.set_xticks(range(0, top + 1, step), [f"{k}%" for k in range(0, top + 1, step)])
        ax.grid(axis="y", visible=False)
        fs.panel_title(ax, p, title, pad=5)
    axes[0].set_yticks(range(len(t)), t.index)
    axes[0].set_xlabel("Share of labeled windows")
    axes[1].set_xlabel("Share of labeled windows with GPS")
    axes[2].set_xlabel("Share of labeled windows with GPS")
    fig.legend(handles=[Patch(color=fs.INTENSITY[k], label=v) for k, v in
                        {"sedentary": "Sedentary", "light": "Light", "mvpa": "Moderate–vigorous"}.items()],
               loc="outside lower center", ncol=3, handlelength=1.2, frameon=False)
    fs.save(fig, FIGURES / "fig_label_sensor_consistency.png", dpi=220, pad=0.08)


# --- main ----------------------------------------------------------------------------------------
def main():
    ap = data_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--reconciliation", type=Path, default=None,
                    help="per-participant log of the cleaning script (not released)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    rows, labs, covs, counts, hist = [], [], [], pd.Series(dtype=float), 0
    for f in sensor_files(args.data):
        r, l, c, n, h = per_participant(f)
        rows.append(r), labs.append(l), covs.append(c)
        counts = counts.add(n, fill_value=0)
        hist = hist + h
    print()
    pp = pd.DataFrame(rows)
    pp.to_csv(OUT / "per_participant_quality.csv", index=False)
    lab = pd.concat(labs, ignore_index=True)
    cov = pd.concat(covs, ignore_index=True)
    cov.to_csv(OUT / "daily_coverage.csv", index=False)
    labels = pd.read_csv(args.data / "labels.csv")

    # dataset-level numbers (window- or sample-weighted over participants)
    s = {
        "samples": int(pp["samples"].sum()), "windows": int(pp["windows"].sum()),
        "share_gap_9_11s": float(np.average(pp["share_gap_9_11s"], weights=pp["windows"])),
        "share_gap_over_1min": float(np.average(pp["share_gap_over_1min"], weights=pp["windows"])),
        "share_gap_over_1h": float(np.average(pp["share_gap_over_1h"], weights=pp["windows"])),
        "share_windows_5plus_all": float(counts.loc[[5, 6]].sum() / counts.sum()),
        "share_windows_gps": float(np.average(pp["share_windows_gps"], weights=pp["windows"])),
        "samples_acc_over_40": int(pp["samples_acc_over_40"].sum()),
        "attitude_out_of_range_samples": int(pp["attitude_out_of_range"].sum()),
        "missing_acc": float(np.average(pp["missing_acc_x"], weights=pp["samples"])),
        "missing_gps_dist": float(np.average(pp["missing_gps_dist_home"], weights=pp["samples"])),
        "gps_accuracy_median_of_participants": float(pp["gps_accuracy_median_m"].median()),
        "prompts": int(pp["prompts"].sum()), "participants_over_98_prompts": int((pp["prompts"] > 98).sum()),
        "share_prompts_outside_8_21": float((pp["share_prompts_outside_8_21"] * pp["prompts"]).sum() / pp["prompts"].sum()),
        "median_prompts_per_prompt_day": float(pp.loc[pp["prompts"] > 0, "prompts_per_prompt_day"].median()),
        "participants_prompt_span_over_20d": int((pp["prompt_span_days"] > 20).sum()),
        "share_labels_after_day14": float((pp["share_labels_after_day14"] * pp["labels"]).sum() / pp["labels"].sum()),
    }
    app = lab[lab["app"].notna() & (lab["app"] != "None")]
    s["labeled_with_app_guess"] = len(app)
    s["app_agreement"] = float((app["app"] == app["label"]).mean())
    h = lab["start"].dt.hour
    s["p01_labels_7_to_23"] = float(h[lab["subject_id"] == "P01"].between(7, 23).mean())
    s["p01_median_label_hour"] = float(h[lab["subject_id"] == "P01"].median())
    s["others_median_label_hour"] = float(h[lab["subject_id"] != "P01"].median())
    s.update(medication(args.data))
    if args.reconciliation is not None:
        reconciliation(args.reconciliation, s)

    t = label_sensor_table(lab, labels)
    t.round(4).to_csv(OUT / "label_sensor_consistency.csv")
    pd.Series(s, name="value").to_csv(OUT / "summary_numbers.csv", header=True)
    print(pd.Series(s).to_string())
    print(t.round(3).to_string())
    fig_recording(cov, counts, hist)
    fig_label_sensor(t)


if __name__ == "__main__":
    main()
