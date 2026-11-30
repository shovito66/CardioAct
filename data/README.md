# Dataset location

The CardioAct dataset is not part of this repository. It is available at **[DATASET LINK — to be added]**
and place the `CardioAct-dataset/` folder here:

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

Everything in this folder except this README is ignored by git, so the data cannot be committed by
accident. To keep the dataset elsewhere, pass `--data /path/to/CardioAct-dataset` to the scripts (see the
main README).
