"""Shared paths, constants and helpers for the CardioACT benchmark scripts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"            # intermediate files written by 01_make_windows.py
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"   # every figure of the paper
TABLES = RESULTS / "tables"     # every table of the paper


def _default_data() -> Path:
    """The dataset folder: data/CardioAct-dataset/ inside this repository, or a CardioAct-dataset/ folder next to it."""
    for p in (HERE / "data" / "CardioAct-dataset", HERE.parent / "CardioAct-dataset"):
        if (p / "sensor").is_dir():
            return p
    return HERE / "data" / "CardioAct-dataset"


DEFAULT_DATA = _default_data()

# sensor columns (see the dataset README)
ACC = ["acc_x", "acc_y", "acc_z"]
GYRO = ["gyro_x", "gyro_y", "gyro_z"]
ATT = ["yaw", "pitch", "roll"]
IMU = ACC + GYRO + ATT
GPS = ["gps_speed", "gps_altitude", "gps_accuracy", "gps_dist_home"]
WINDOW_LEN = 5                  # the phone records 5 samples (1 Hz) per window

TASKS = ["activity", "intensity", "binary"]
SEDENTARY_MAX_MET = 1.5         # sedentary behavior: <= 1.5 MET (SBRN consensus, Tremblay et al. 2017)
MIN_WINDOWS, MIN_PARTICIPANTS = 20, 5   # an activity enters the activity task if it has this many
N_FOLDS = 5
METRICS = ["macro_f1", "balanced_accuracy", "accuracy"]


def data_arg(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CardioACT dataset folder")
    return ap


def sensor_files(data: Path) -> list[Path]:
    files = sorted((Path(data) / "sensor").glob("P*.parquet"), key=lambda p: int(p.stem[1:]))
    if not files:
        raise FileNotFoundError(f"no sensor files in {Path(data) / 'sensor'}. Put the dataset in data/CardioAct-dataset/ "
                                "(see data/README.md) or pass --data PATH.")
    return files


def intensity_band(labels: pd.DataFrame) -> pd.Series:
    """label -> sedentary / light / mvpa (moderate and vigorous merged), from labels.csv."""
    return labels.drop_duplicates("label").set_index("label")["intensity"].replace({"moderate": "mvpa", "vigorous": "mvpa"})


# --------------------------------------------------------------------------- benchmark inputs
def load_windows() -> pd.DataFrame:
    """One row per labeled window, with the task labels and the test fold of its participant."""
    return pd.read_csv(WORK / "windows.csv")


def load_samples() -> pd.DataFrame:
    """The sensor samples of the labeled windows."""
    return pd.read_parquet(WORK / "labeled_samples.parquet")


def task_frame(windows: pd.DataFrame, task: str) -> pd.DataFrame:
    """Windows that belong to a task (column `y`), in a fixed order."""
    w = windows[windows[task].notna()].copy()
    w["y"] = w[task].astype(str)
    return w.sort_values(["subject_id", "window_id"]).reset_index(drop=True)


def window_tensor(samples: pd.DataFrame, keys: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(n_windows, WINDOW_LEN, 9) raw IMU values and a (n_windows, WINDOW_LEN) mask of real samples.

    Windows with fewer than WINDOW_LEN samples are zero-padded at the end; extra samples are cut."""
    s = samples.merge(keys[["subject_id", "window_id"]].reset_index(), on=["subject_id", "window_id"])
    s = s.sort_values(["index", "timestamp"])
    s["pos"] = s.groupby("index").cumcount()
    s = s[s["pos"] < WINDOW_LEN]
    x = np.zeros((len(keys), WINDOW_LEN, len(IMU)), dtype=np.float32)
    m = np.zeros((len(keys), WINDOW_LEN), dtype=np.float32)
    vals = np.nan_to_num(s[IMU].to_numpy(np.float32))
    x[s["index"].to_numpy(), s["pos"].to_numpy()] = vals
    m[s["index"].to_numpy(), s["pos"].to_numpy()] = 1.0
    return x, m


# --------------------------------------------------------------------------- evaluation
def scores(y_true, y_pred) -> dict:
    """Macro-F1 over the classes present in this test fold (or predicted), balanced accuracy, accuracy."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def fold_scores() -> pd.DataFrame:
    """One row per task x features x model x fold. Neural-network scores are averaged over seeds first."""
    parts = []
    if (RESULTS / "ml_folds.csv").exists():
        parts.append(pd.read_csv(RESULTS / "ml_folds.csv").assign(family="ml"))
    if (RESULTS / "nn_folds.csv").exists():
        nn = pd.read_csv(RESULTS / "nn_folds.csv")
        nn = nn.groupby(["task", "features", "model", "fold"], as_index=False, sort=False)[METRICS].mean()
        parts.append(nn.assign(family="nn"))
    if not parts:
        raise FileNotFoundError("no fold results: run 02_traditional_ml.py and 03_neural_nets.py first")
    f = pd.concat(parts, ignore_index=True)
    f.loc[f["model"] == "majority", "family"] = "baseline"
    return f[["task", "family", "features", "model", "fold"] + METRICS]


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD (ddof=1) over the test folds, at full precision."""
    s = folds.groupby(["task", "family", "features", "model"], sort=False)[METRICS].agg(["mean", "std"])
    s.columns = [f"{m}_{stat}" for m, stat in s.columns]
    return s.reset_index()
