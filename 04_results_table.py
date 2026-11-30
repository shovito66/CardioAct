#!/usr/bin/env python
"""Benchmark tables from the fold-level results of scripts 02 and 03.

    python 04_results_table.py

Every number is the mean (± SD, ddof = 1) over the 5 subject-wise test folds, computed at full
precision from results/ml_folds.csv and results/nn_folds.csv; neural-network scores are first
averaged over the 3 seeds of each fold. Writes to results/tables/:

    benchmark_summary.csv   all models, inputs, tasks and metrics (full precision)
    benchmark_table.md      the same, rounded, as Markdown
    results_full.tex        the Online-only results table of the paper (macro-F1 and balanced accuracy)
    results_accuracy.tex    the same runs with plain accuracy (not in the paper)

Bold in the LaTeX tables: the best macro-F1 within each input group.
"""
from __future__ import annotations

import pandas as pd

from common import METRICS, TABLES, TASKS, fold_scores, summarize

NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "knn": "k-NN", "svm": "SVM (RBF)",
         "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP", "cnn": "1D-CNN", "gru": "BiGRU",
         "transformer": "Transformer"}
GROUPS = [   # (features, Markdown name, LaTeX group heading, models in row order)
    ("-", "—", None, ["majority"]),
    ("imu", "IMU features", r"Traditional ML, IMU features (56)", ["logreg", "knn", "svm", "rf", "xgb"]),
    ("imu+context", "IMU + GPS + time features", r"Traditional ML, IMU + GPS + time (63)",
     ["logreg", "knn", "svm", "rf", "xgb"]),
    ("raw imu", "raw IMU signal", r"Neural network, raw IMU ($5\times10$)", ["mlp", "cnn", "gru", "transformer"]),
    ("raw imu+context", "raw IMU signal + GPS + time features", r"Neural network, raw IMU + GPS + time",
     ["mlp", "cnn", "gru", "transformer"]),
]
FAMILY = {"baseline": "Baseline", "ml": "Traditional ML", "nn": "Neural network"}
METRIC_NAME = {"macro_f1": "Macro-F1", "balanced_accuracy": "Bal. acc.", "accuracy": "Accuracy"}

CAPTION = {
    "results_full": (r"Benchmark results on \cardio: every model, task and input. Macro-F1 (mean\,$\pm$\,SD over the "
                     r"five subject-wise test folds) and balanced accuracy (mean). Neural-network scores are first "
                     r"averaged over three seeds per fold. \textbf{Bold}: best macro-F1 within each input group. "
                     r"Chance level for balanced accuracy is 0.0625, 0.333 and 0.5."),
    "results_acc": (r"Plain accuracy for the same runs as \tblref{results_full} (mean over folds; macro-F1 repeated "
                    r"for reference). Accuracy rewards predicting the frequent classes; the majority-class baseline "
                    r"reaches 0.30, 0.47 and 0.53."),
}


def ordered(summary: pd.DataFrame, task: str) -> pd.DataFrame:
    t = summary[summary["task"] == task].set_index(["features", "model"])
    rows = [t.loc[(f, m)].rename((f, m)) for f, _, _, models in GROUPS for m in models if (f, m) in t.index]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- Markdown
def markdown(summary: pd.DataFrame) -> str:
    lines = ["# CardioAct benchmark", "",
             "Labeled windows (up to 5 samples at 1 Hz), 5 subject-wise folds; mean ± SD over folds. "
             "Neural-network scores are averaged over 3 seeds per fold.", ""]
    names = {f: n for f, n, _, _ in GROUPS}
    for task in TASKS:
        t = ordered(summary, task)
        if t.empty:
            continue
        lines += [f"## Task: {task}", "",
                  "| Family | Model | Input | " + " | ".join(METRIC_NAME[m] for m in METRICS) + " |",
                  "|---|---|---|" + "---|" * len(METRICS)]
        for (feat, model), r in t.iterrows():
            cells = [f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}" for m in METRICS]
            lines.append(f"| {FAMILY[r['family']]} | {NAMES[model]} | {names[feat]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------- LaTeX
def num(v: float) -> str:
    """0.0291 -> '.029' (three decimals, no leading zero)."""
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0") else s


def latex(summary: pd.DataFrame, label: str, second: str) -> str:
    """second: the metric shown next to macro-F1 ('balanced_accuracy' or 'accuracy')."""
    tables = {task: ordered(summary, task) for task in TASKS}
    best = {}                                    # (task, features) -> model with the highest macro-F1
    for task, t in tables.items():
        for feat, _, _, _ in GROUPS[1:]:
            g = t.loc[[i for i in t.index if i[0] == feat]]
            best[(task, feat)] = g["macro_f1_mean"].idxmax()[1]

    def cells(feat, model):
        out = []
        for task in TASKS:
            r = tables[task].loc[(feat, model)]
            f1 = num(r["macro_f1_mean"])
            if best.get((task, feat)) == model:
                f1 = rf"\textbf{{{f1}}}"
            out += [rf"{f1}\,{{\tiny$\pm$\,{num(r['macro_f1_std'])}}}", num(r[f"{second}_mean"])]
        return " & ".join(out)

    second_name = r"Bal.\ acc." if second == "balanced_accuracy" else "Accuracy"
    lines = [r"\begin{table*}[t]" if label == "results_full" else r"\begin{table*}[h!]",
             rf"\caption{{{CAPTION[label]}}}",
             rf"\label{{tbl:{label}}}",
             r"\footnotesize\setlength{\tabcolsep}{4.2pt}",
             r"\begin{tabular}{@{}llcccccc@{}}",
             r"\toprule",
             r" & & \multicolumn{2}{c}{\textbf{Activity} (16 classes)} & \multicolumn{2}{c}{\textbf{Intensity} "
             r"(3 classes)} & \multicolumn{2}{c}{\textbf{Energy} ($\le$ vs.\ $>$\,1.5 MET)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             rf"\textbf{{Input}} & \textbf{{Model}} & Macro-F1 & {second_name} & Macro-F1 & {second_name} & "
             rf"Macro-F1 & {second_name} \\",
             r"\midrule",
             rf"Baseline & Majority class & {cells('-', 'majority')} \\"]
    for feat, _, heading, models in GROUPS[1:]:
        lines += [r"\addlinespace[2pt]", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{heading}}}}} \\"]
        for m in models:
            name = r"$k$-NN" if m == "knn" else NAMES[m]
            lines.append(rf" & {name} & {cells(feat, m)} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    summary = summarize(fold_scores())
    summary.to_csv(TABLES / "benchmark_summary.csv", index=False)
    md = markdown(summary)
    (TABLES / "benchmark_table.md").write_text(md)
    (TABLES / "results_full.tex").write_text(latex(summary, "results_full", "balanced_accuracy"))
    (TABLES / "results_accuracy.tex").write_text(latex(summary, "results_acc", "accuracy"))
    print(md)
    print("  wrote results/tables/benchmark_summary.csv, benchmark_table.md, results_full.tex, results_accuracy.tex")


if __name__ == "__main__":
    main()
