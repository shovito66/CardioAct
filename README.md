# CardioAct: code for the dataset

Code for the paper **"CardioAct: Free-Living Smartphone Dataset of Daily Activity and Medication in Adults with Cardiovascular Risk"**. It loads the CardioAct dataset, computes the dataset statistics
and the technical validation, runs the reference activity-recognition baselines, and reproduces the
data figures and the results table of the paper.

CardioAct contains smartphone motion and GPS sensing from 40 adults (5 with diagnosed heart failure
and 35 with cardiovascular risk factors), collected during an eight-week study protocol, together with
2,218 in-situ activity reports, smart pill-bottle opening and closing events, and daily dose logs. The dataset itself is not part of this
repository (see [Getting the data](#getting-the-data)).

![Overview of the CardioAct study: recruitment, data collection with a study phone and a smart pill bottle, data preparation, release and benchmark, and the eight-week study protocol](docs/research_protocol.png)

*Overview of the study, from recruitment to the released dataset and benchmark, with the eight-week
study protocol below (paper Fig. `fig:overview`; [PDF](docs/research_protocol.pdf)).*

## Repository contents

```
CardioAct/
├── data/                         put the dataset here (see data/README.md)
├── docs/
│   └── research_protocol.pdf     study overview figure (also as .png)
├── notebooks/
│   └── cardioact_quickstart.ipynb  how to load every file, plus a short exploratory analysis
├── 00_dataset_stats.py           dataset statistics
├── 01_make_windows.py            benchmark instances (labeled windows) and task labels
├── 02_traditional_ml.py          feature-based models
├── 03_neural_nets.py             neural networks on the raw signal
├── 04_results_table.py           results tables (Markdown and LaTeX)
├── 05_dataset_figures.py         dataset figures
├── 06_technical_validation.py    technical validation: recording, sensor values, labels vs. sensors, medication
├── common.py                     shared paths, constants and helpers
├── figure_style.py               shared figure style
├── splits.csv                    the fixed subject-wise folds
├── run_all.sh                    runs scripts 00–06 in order
├── METHODS.md                    full description of the benchmark
├── requirements.txt
└── results/                      created by the scripts (not part of the repository)
```

## Getting the data

The CardioAct dataset is available at **[DATASET LINK — to be added]** under its own terms of use.
After downloading it, place the `CardioAct-dataset/` folder inside `data/`:

```
data/
└── CardioAct-dataset/
    ├── README.md
    ├── labels.csv
    ├── subjects.csv
    ├── medication/
    │   ├── adherence_daily.csv
    │   └── pillsy_events.csv
    └── sensor/
        ├── P01.parquet
        ├── …
        └── P40.parquet
```

The scripts also find the dataset in a `CardioAct-dataset/` folder next to this repository. For any other
location, pass `--data /path/to/CardioAct-dataset` to scripts 00, 01, 05 and 06, or the path as the argument of
`run_all.sh`.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/shovito66/CardioAct.git
cd CardioAct
pip install -r requirements.txt
pip install jupyterlab            # only for the notebook
```

The numbers and figures in the paper were produced with Python 3.13, pandas 3.0, NumPy 2.5, scikit-learn 1.9,
XGBoost 3.4, PyTorch 2.14 (CPU), matplotlib 3.11 and pyarrow 25. Other versions may give slightly
different numbers.

## Quick start

Open `notebooks/cardioact_quickstart.ipynb`. It shows how to read the sensor, label, participant
and medication files, and gives a first look at the data: the labels, prompt responses, phone motion
per activity, adherence, and how to link bottle openings to the phone's sensor stream.

## Reproducing the paper

```bash
bash run_all.sh                     # or: bash run_all.sh /path/to/CardioAct-dataset
```

## The benchmark in brief

- **Instance:** one labeled window, the burst of (nominally) 5 samples at 1 Hz that a participant's
  answer to an activity prompt belongs to.
- **Tasks:**

  | Task | Classes | Windows |
  |---|---|---|
  | Activity | the 16 activities with ≥ 20 windows from ≥ 5 participants | 2,144 |
  | Intensity | sedentary (≤ 1.5 MET), light (1.5–3 MET), moderate-to-vigorous (≥ 3 MET) | 2,218 |
  | Energy (derived from the reported activity) | ≤ 1.5 MET vs. > 1.5 MET | 2,218 |

- **Evaluation:** 5 fixed subject-wise folds (`splits.csv`); no participant is in both training and
  test data. Macro-F1 (primary), balanced accuracy and accuracy, as mean ± SD over the test folds.
- **Models:** majority class; logistic regression, k-NN, SVM, random forest and XGBoost on 56 IMU
  features, or 63 with GPS and time-of-day features; MLP, 1D-CNN, bidirectional GRU and Transformer
  on the raw 5 × 10 window, with or without the same GPS and time-of-day features (3 seeds each).

`METHODS.md` describes every step; after a run, `results/tables/benchmark_table.md` lists every
result.
With motion alone, balanced accuracy stays close to chance on all three tasks; adding GPS and time
of day improves every model.

## Citation

If you use the dataset or this code, please cite:

```bibtex
@article{cardioact2026,
  title   = {CardioAct: Free-Living Smartphone Dataset of Daily Activity and Medication in Adults
             with Cardiovascular Risk},
  author  = {Soumma, Shovito Barua and Mamun, Abdullah and Evangelista, Lorraine and
             Cook, Diane J. and Ghasemzadeh, Hassan},
  journal = {Scientific Data},
  year    = {2026},
  note    = {Under review. Dataset DOI to be added. Code: https://github.com/shovito66/CardioAct}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The CardioAct dataset is
distributed separately under its own terms of use.

## Contact

Questions and issues: Shovito Barua Soumma ([shovito@asu.edu](mailto:shovito@asu.edu)).
