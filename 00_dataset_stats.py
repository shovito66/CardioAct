#!/usr/bin/env python
"""Dataset statistics (paper: Data Records and Technical Validation), computed from the CardioAct folder only.

    python 00_dataset_stats.py [--data data/CardioAct-dataset]

Writes results/dataset_stats/:
    overview.csv      dataset-level numbers (participants, samples, windows, labels, medication)
    per_subject.csv   one row per participant
    per_label.csv     one row per activity label: windows, participants, MET, intensity, share
    window_size.csv   labeled windows by number of samples
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import RESULTS, data_arg, sensor_files

COLS = ["subject_id", "window_id", "timestamp", "label", "prompt"]


def main():
    args = data_arg(argparse.ArgumentParser(description=__doc__)).parse_args()
    out = RESULTS / "dataset_stats"
    out.mkdir(parents=True, exist_ok=True)

    per_subject, labeled = [], []
    for f in sensor_files(args.data):
        d = pd.read_parquet(f, columns=COLS)
        win = d.groupby("window_id").agg(prompt=("prompt", "first"), label=("label", "first"),
                                         n_samples=("timestamp", "size"), t=("timestamp", "first"))
        minutes = d["timestamp"].dt.floor("min").value_counts()
        per_subject.append({
            "subject_id": f.stem,
            "n_samples": len(d),
            "n_windows": len(win),
            "first_day": d["timestamp"].min().date(),
            "last_day": d["timestamp"].max().date(),
            "days_with_data": d["timestamp"].dt.date.nunique(),
            "hours_with_data": round(len(minutes) / 60, 1),             # minutes with >= 1 sample
            "prompts_answered": int((win["prompt"] == "answered").sum()),
            "prompts_timeout": int((win["prompt"] == "timeout").sum()),
            "labeled_windows": int(win["label"].notna().sum()),
            "unique_labels": int(win["label"].nunique()),
        })
        lw = win[win["label"].notna()].reset_index()
        lw.insert(0, "subject_id", f.stem)
        labeled.append(lw)
        print(f"  {f.stem}: {len(d):>9,} samples, {per_subject[-1]['labeled_windows']:>3} labeled windows", flush=True)

    subj = pd.DataFrame(per_subject)
    subj["response_rate"] = (subj["prompts_answered"] / (subj["prompts_answered"] + subj["prompts_timeout"])).round(3)
    subj.to_csv(out / "per_subject.csv", index=False)

    lw = pd.concat(labeled, ignore_index=True)
    labels = pd.read_csv(args.data / "labels.csv").drop_duplicates("label").set_index("label")
    per_label = (lw.groupby("label").agg(windows=("window_id", "size"), participants=("subject_id", "nunique"))
                   .join(labels[["met", "intensity"]]).sort_values("windows", ascending=False).reset_index())
    per_label["share"] = (per_label["windows"] / per_label["windows"].sum()).round(4)
    per_label.to_csv(out / "per_label.csv", index=False)

    ws = lw["n_samples"].clip(upper=6).value_counts().sort_index()
    ws.index = [str(i) if i < 6 else ">5" for i in ws.index]
    ws.rename_axis("samples_in_window").rename("labeled_windows").to_csv(out / "window_size.csv")

    ev = pd.read_csv(args.data / "medication" / "pillsy_events.csv")
    dl = pd.read_csv(args.data / "medication" / "adherence_daily.csv")
    lab_subj = subj[subj["labeled_windows"] > 0]
    overview = pd.Series({
        "participants": len(subj),
        "participants with labels": len(lab_subj),
        "study period": f"{subj['first_day'].min()} to {subj['last_day'].max()}",
        "sensor samples (1 Hz)": int(subj["n_samples"].sum()),
        "windows (5-s bursts)": int(subj["n_windows"].sum()),
        "hours with data": round(subj["hours_with_data"].sum()),
        "days per participant, median (IQR)": _miqr(subj["days_with_data"]),
        "prompts answered / timed out": f"{subj['prompts_answered'].sum()} / {subj['prompts_timeout'].sum()}",
        "labeled windows": len(lw),
        "labeled windows per participant, median (IQR)": _miqr(lab_subj["labeled_windows"]),
        "labeled windows with >= 5 samples": f"{(lw['n_samples'] >= 5).sum()} ({(lw['n_samples'] >= 5).mean():.0%})",
        "unique labels": lw["label"].nunique(),
        "labels with >= 20 windows and >= 5 participants": int(((per_label["windows"] >= 20) & (per_label["participants"] >= 5)).sum()),
        "Pillsy bottle events (participants)": f"{len(ev)} ({ev['subject_id'].nunique()})",
        "adherence-log days (participants)": f"{len(dl)} ({dl['subject_id'].nunique()})",
        "adherence: share of RECORDED days": round((dl["status"] == "RECORDED").mean(), 3),
    }, name="value")
    overview.rename_axis("metric").to_csv(out / "overview.csv")
    print()
    print(overview.to_string())
    print()
    print(per_label.to_string(index=False))


def _miqr(s: pd.Series) -> str:
    q = np.percentile(s, [25, 50, 75])
    return f"{q[1]:.0f} ({q[0]:.0f}-{q[2]:.0f})"


if __name__ == "__main__":
    main()
