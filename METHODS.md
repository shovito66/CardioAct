# CardioAct benchmark: methods

This file describes how the benchmark was built and evaluated. Every step is implemented in the
numbered scripts (`01_make_windows.py` to `04_results_table.py`), and all of them read only the
CardioAct dataset.

## 1. Benchmark instances

The study app recorded the phone's inertial sensors in short bursts ("windows") of nominally 5
consecutive samples at 1 Hz, about every 10 s. When a participant answered an activity prompt, the
label was attached to the window recorded at that moment.

One benchmark instance is one labeled window. Only the samples of that window are used; neighboring
unlabeled windows are not. The dataset contains 2,218 labeled windows from 39 participants.
The windows are often incomplete:
- 61% have at least 5 samples;
- 17% have a single sample.

## 2. Tasks

All tasks are defined from the participant's label. The MET values come from `labels.csv` of the
dataset and are based on the Compendium of Physical Activities.

| Task | Classes | Definition | Windows |
|---|---|---|---|
| **Activity** | 16 | Every activity with ≥ 20 labeled windows from ≥ 5 participants: Bathe, Clean, Cook, Dress, Drive, Eat, Exercise, Play, Read, Relax, Sleep, Socialize, Travel, Walk, Watch TV, Work. Windows of rarer activities are excluded from this task only. | 2,144 |
| **Intensity** | 3 | Sedentary (MET ≤ 1.5), light (1.5 < MET < 3), moderate-to-vigorous (MVPA, MET ≥ 3). | 2,218 (1,041 / 912 / 265) |
| **Energy** | 2 | Low (MET ≤ 1.5) vs. higher (MET > 1.5) energy cost of the reported activity. | 2,218 (1,041 / 1,177) |

**Threshold for the binary task.** We use 1.5 MET, the standard cutoff for sedentary behavior (energy
expenditure ≤ 1.5 MET; Sedentary Behavior Research Network consensus, Tremblay et al., 2017). It is
also the upper bound of the sedentary band in the intensity task.

The cutoff gives two almost balanced classes (47% vs. 53%):
- **Low (≤ 1.5 MET):** Work, Watch TV, Read, Sleep, Bathe and other seated or lying activities.
- **Higher (> 1.5 MET):** Eat, Relax, Drive, Socialize, Exercise, Clean, Cook, Walk and others.

Two caveats apply:
- The MET value belongs to the activity label, not to the measured movement. Some labels above 1.5
  MET can also be done while seated (e.g., Eat and Relax, both 1.8 MET).
- Sleep is classed as sedentary because of its low energy cost, although the consensus definition
  covers waking behavior only.

A stricter cutoff at 3 MET (moderate-to-vigorous vs. the rest) would leave only 12% of windows in
the positive class; that split is already covered by the intensity task.

## 3. Train and test split

All results use the same 5 subject-wise folds, stored in `splits.csv`:
- every participant belongs to exactly one fold, so no participant contributes to both training and
  test data;
- each fold has 7–8 participants and 442–446 labeled windows.

To build the folds, participants were sorted by their number of labeled windows. Each was then
assigned to the fold with the fewest windows so far. The folds were created once and are fixed.

For each fold, the models are trained on the other 4 folds and tested on it. Everything estimated
from data is fitted on the training folds only:
- feature scaling;
- imputation of missing values;
- class weights;
- the neural networks' normalization statistics and early stopping.

The traditional ML models use fixed, standard hyperparameters, with no search. The neural networks
choose their stopping epoch on validation participants taken from the training folds (Section 5). No
choice uses the test fold.

## 4. Traditional machine learning

### Feature extraction (per window)

- **IMU features (56).**
  - **Channels (11):** the 9 IMU channels (user acceleration x/y/z in m/s²; rotation rate x/y/z in
    rad/s; yaw, pitch and roll in rad), plus the magnitudes of acceleration and of rotation rate.
  - **Statistics per channel (5):** mean, standard deviation, minimum, maximum and median, giving 55
    features.
  - **Number of samples in the window**, the 56th feature.
  - **Edge cases:** the standard deviation of a single-sample window is set to 0. No frequency-domain
    features are used: with at most 5 samples at 1 Hz, a spectrum carries no usable information.
- **Context features (7)** for the second feature set:
  - mean GPS speed;
  - log(1 + median distance from the participant's most frequent location);
  - median GPS horizontal accuracy;
  - a GPS-available flag;
  - hour of day encoded as sine and cosine;
  - a weekend flag.

The two feature sets are therefore **IMU** (56 features) and **IMU + GPS + time** (63 features).
Missing feature values are replaced by the training-fold median, except for XGBoost, which handles
them natively.

### Models

| Model | Configuration |
|---|---|
| Majority class | Always predicts the most frequent class of the training folds. |
| Logistic regression | Standardized features; L2, C = 1; balanced class weights. |
| k-nearest neighbors | Standardized features; k = 15; distance weighting. |
| SVM | RBF kernel, C = 1; standardized features; balanced class weights. |
| Random forest | 500 trees; minimum 2 samples per leaf; balanced class weights per bootstrap sample. |
| XGBoost | 300 trees, maximum depth 4, learning rate 0.1, row and column subsampling 0.8, histogram method; samples weighted inversely to class frequency. |

Implementation: scikit-learn and the xgboost library (`02_traditional_ml.py`).

## 5. Neural networks

### Input

- **Shape:** the raw samples of the window, 5 time steps × 9 IMU channels.
- **Normalization:** each channel is standardized with the mean and standard deviation of all real
  samples in the training participants of the current fold, then clipped to ±10.
- **Padding:** windows with fewer than 5 samples are zero-padded at the end, and a tenth "mask"
  channel marks real (1) vs. padded (0) time steps. The input is therefore 5 × 10.
- **Two input variants.** Every network is trained twice:
  - **Raw IMU:** the 5 × 10 sequence only, so the network sees motion only.
  - **Raw IMU + GPS + time:** the same sequence plus the 7 context features of the traditional ML
    models (Section 4). The context features are median-imputed and standardized with training-fold
    statistics, then clipped to ±10. They are joined by **late fusion**: concatenated to the pooled
    sequence representation just before the final linear layer (for the MLP, to the flattened
    input).

  This variant gives the networks the same information as the traditional ML models with the
  "IMU + GPS + time" feature set, so the two families can be compared fairly.

### Architectures

The models are deliberately small, because the input has only five time steps. In the context
variant, the input width of the final layer (and of the MLP's first layer) grows by 7; nothing else
changes.

| Model | Architecture |
|---|---|
| MLP | Flatten (50, or 57 with context) → 128 → 64 → classes; ReLU; dropout 0.3. |
| 1D-CNN | Two convolution layers (64 filters, kernel 3, batch normalization, ReLU) → mean over real time steps → dropout 0.3 → linear classifier. |
| Bidirectional GRU | 64 units per direction → mean of the outputs over real time steps → dropout 0.3 → linear classifier. |
| Transformer encoder | Linear embedding (64) + learned positional embedding; 2 layers, 4 heads, feed-forward width 128, dropout 0.1; padded steps masked → mean over real steps → dropout 0.3 → linear classifier. |

### Training

- **Optimizer and loss:** AdamW (learning rate 10⁻³, weight decay 10⁻⁴), mini-batches of 64,
  cross-entropy weighted by inverse class frequency in the training data.
- **Inner validation:** in every outer fold, 20% of the training participants are held out as a
  validation set. They are drawn at random, differently for each fold and seed.
- **Early stopping:** training runs for at most 150 epochs and stops when the validation macro-F1 has
  not improved for 20 epochs. The weights of the best validation epoch are restored before testing.
- **Seeds:** every model is trained with three random seeds (0, 1, 2). A fold's score is the mean over
  the seeds.

Implementation: PyTorch, CPU (`03_neural_nets.py`).

## 6. Evaluation

For every task, model and test fold we compute three metrics:
- **macro-F1**, the primary metric: the unweighted mean of the per-class F1 scores over the classes
  that occur in the fold's true labels or predictions;
- **balanced accuracy**: the mean per-class recall over the classes that occur in the fold's true
  labels;
- **accuracy**.

We report the mean and standard deviation (ddof = 1) over the 5 test folds; for neural networks,
of the seed-averaged fold scores. `04_results_table.py` computes them at full precision from the
fold-level files. The majority-class baseline is reported for every task, because accuracy alone is
misleading on imbalanced classes. Chance-level balanced accuracy is 1/16, 1/3 and 1/2; for the
activity task, two test folds contain only 15 of the 16 classes, so the majority baseline reaches
0.064 rather than 0.0625.

All outputs are written to `results/`: the numbers to `results/tables/`, the figures to
`results/figures/`, and the predictions of every model on every test window to
`results/predictions/`. The folder is not part of the repository; `run_all.sh` recreates it.

## 7. Results at a glance

The best model of each family, as macro-F1 (mean ± SD over 5 folds), with balanced accuracy in
brackets:

| Task | Majority class | Traditional ML, IMU | Traditional ML, IMU + GPS + time | Neural network, raw IMU | Neural network, raw IMU + GPS + time |
|---|---|---|---|---|---|
| Activity (16) | 0.03 (0.06) | 0.08 ± 0.02 (0.09), XGBoost | 0.11 ± 0.04 (0.17), logistic regression | 0.06 ± 0.02 (0.11), 1D-CNN | 0.11 ± 0.02 (0.19), MLP |
| Intensity (3) | 0.21 (0.33) | 0.35 ± 0.05 (0.37), XGBoost | 0.37 ± 0.03 (0.38), XGBoost | 0.35 ± 0.04 (0.37), 1D-CNN | 0.38 ± 0.02 (0.40), Transformer |
| Energy (2) | 0.35 (0.50) | 0.53 ± 0.02 (0.53), random forest | 0.57 ± 0.04 (0.57), random forest | 0.52 ± 0.03 (0.53), 1D-CNN | 0.55 ± 0.02 (0.56), MLP |

**Motion alone.** With motion only, balanced accuracy stays close to chance on every task. Even the
binary energy task reaches only 0.53 (chance is 0.50).

**Adding GPS and time of day.** Context improves every model on every task (27 of 27 model–task
pairs). With the same information, the neural networks and the traditional models reach similar
scores.

## 8. Software

Python 3.13; pandas 3.0, NumPy 2.5, scikit-learn 1.9, XGBoost 3.4, PyTorch 2.14 (CPU), matplotlib 3.11,
pyarrow 25. Every result can be reproduced from the dataset with `bash run_all.sh`. Results may differ
slightly with other library versions or hardware.

## Reference

Tremblay, M. S., Aubert, S., Barnes, J. D., et al. (2017). Sedentary Behavior Research Network (SBRN):
Terminology Consensus Project process and outcome. *International Journal of Behavioral Nutrition and
Physical Activity*, 14, 75.
