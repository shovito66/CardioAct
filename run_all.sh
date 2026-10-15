#!/usr/bin/env bash
# Reproduce every result, table and figure of the paper.
#   bash run_all.sh                              dataset in data/CardioAct-dataset/ (or ../CardioAct-dataset/)
#   bash run_all.sh /path/to/CardioAct-dataset    dataset elsewhere
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
DATA="${1:-}"

reads_data() {        # scripts that read the sensor files accept --data
  if [[ -n "$DATA" ]]; then "$PYTHON" "$1" --data "$DATA"; else "$PYTHON" "$1"; fi
}

reads_data 00_dataset_stats.py
reads_data 01_make_windows.py
"$PYTHON" 02_traditional_ml.py
"$PYTHON" 03_neural_nets.py
"$PYTHON" 04_results_table.py
reads_data 05_dataset_figures.py
"$PYTHON" 06_hardness_figure.py
"$PYTHON" 07_benchmark_figure.py
"$PYTHON" 08_activity_per_class.py
