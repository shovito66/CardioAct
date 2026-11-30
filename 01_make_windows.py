#!/usr/bin/env python
"""Extract the labeled windows from the CardioAct folder and assign the fixed subject-wise folds.

Benchmark unit: one labeled window = the burst of (nominally) 5 samples at 1 Hz that the participant's
activity label belongs to. Neighboring unlabeled windows are not used.

Tasks
    activity   labels with >= 20 windows from >= 5 participants (16 classes); other windows are left out
    intensity  sedentary (MET <= 1.5) / light (1.5-3) / mvpa (moderate-to-vigorous, MET >= 3), all windows
    binary     energy: low (MET <= 1.5) vs. higher (MET > 1.5), all windows; derived from the
               reported activity, so it is not a measurement of sedentary behavior

Splits
    5 subject-wise folds (no participant in both train and test), stored in splits.csv. The file is part
    of the release; it is only re-created if missing (greedy balance of labeled windows per fold).

Outputs (work/)
    windows.csv                one row per labeled window: subject_id, window_id, timestamp, n_samples,
                               label, activity, intensity, binary, fold
    labeled_samples.parquet    the samples of those windows (IMU + GPS)

    python 01_make_windows.py [--data data/CardioAct-dataset]
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import (GPS, HERE, IMU, MIN_PARTICIPANTS, MIN_WINDOWS, N_FOLDS, SEDENTARY_MAX_MET, WORK, data_arg,
                    intensity_band, sensor_files)

SPLITS = HERE / "splits.csv"


def make_folds(win: pd.DataFrame) -> pd.DataFrame:
    counts = win.groupby("subject_id").size().sort_values(ascending=False, kind="mergesort")
    load = [0] * N_FOLDS
    rows = []
    for sid, n in counts.items():
        k = min(range(N_FOLDS), key=lambda i: (load[i], i))
        load[k] += n
        rows.append({"subject_id": sid, "fold": k + 1})
    return pd.DataFrame(rows).sort_values("subject_id", key=lambda s: s.str[1:].astype(int))


def main():
    args = data_arg(argparse.ArgumentParser(description=__doc__)).parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    parts = []
    for f in sensor_files(args.data):
        d = pd.read_parquet(f, columns=["subject_id", "window_id", "timestamp", "label"] + IMU + GPS)
        parts.append(d[d["label"].notna()])
    samples = pd.concat(parts, ignore_index=True).sort_values(["subject_id", "window_id", "timestamp"])
    samples["subject_id"] = samples["subject_id"].astype(str)
    samples["label"] = samples["label"].astype(str)

    win = (samples.groupby(["subject_id", "window_id"], sort=False)
                  .agg(timestamp=("timestamp", "first"), n_samples=("timestamp", "size"), label=("label", "first"))
                  .reset_index())

    labels = pd.read_csv(args.data / "labels.csv")
    win["intensity"] = win["label"].map(intensity_band(labels))
    labels = labels.drop_duplicates("label").set_index("label")
    win["binary"] = win["label"].map(labels["met"]).le(SEDENTARY_MAX_MET).map({True: "sedentary", False: "active"})

    stats = win.groupby("label").agg(n=("window_id", "size"), p=("subject_id", "nunique"))
    classes = sorted(stats.index[(stats["n"] >= MIN_WINDOWS) & (stats["p"] >= MIN_PARTICIPANTS)])
    win["activity"] = win["label"].where(win["label"].isin(classes))

    if not SPLITS.exists():
        make_folds(win).to_csv(SPLITS, index=False)
        print(f"created {SPLITS.name}")
    folds = pd.read_csv(SPLITS)
    win = win.merge(folds, on="subject_id", how="left")
    if win["fold"].isna().any():
        raise RuntimeError("participants missing from splits.csv: " + str(win.loc[win["fold"].isna(), "subject_id"].unique()))
    win["fold"] = win["fold"].astype(int)

    win.to_csv(WORK / "windows.csv", index=False)
    samples.drop(columns=["label"]).to_parquet(WORK / "labeled_samples.parquet", index=False)

    print(f"{len(win)} labeled windows, {win['subject_id'].nunique()} participants, {len(samples)} samples")
    print(f"activity: {win['activity'].notna().sum()} windows, {len(classes)} classes: {', '.join(classes)}")
    print("intensity:", win["intensity"].value_counts().to_dict())
    print("binary:", win["binary"].value_counts().to_dict())
    print(win.groupby("fold").agg(participants=("subject_id", "nunique"), windows=("window_id", "size")).to_string())


if __name__ == "__main__":
    main()
