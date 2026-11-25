# Smartphone Activity Change Detection and Recognition with GLRT

SDET course project, Team EstiMators.

We use generalized likelihood-ratio tests (GLRTs) for two tasks on smartphone
inertial data:

1. **Activity recognition**: classify a short window into one of several
   activities with one regularized Gaussian density per activity.
2. **Change detection**: detect when the activity changes in a continuous
   recording with a mean-shift scan GLR, compared against two threshold
   baselines.

The final report and slides are in [`submission/`](submission/).

## Main results

All results are on subjects held out from training.

| Task | Dataset | Result |
|---|---|---|
| Recognition, 6 classes | UCI HAR | 94.0% accuracy with accelerometer + per-axis gyroscope features (87.9% without gyroscope) |
| Recognition, 6 classes | WISDM v1.1 | 82.6% with gravity-aligned accelerometer features and RDA (no gyroscope available) |
| Recognition, 5 classes | WISDM 507 | 90.7% with gravity-aligned accelerometer + gyroscope features |
| Change detection | UCI HAPT | GLR detects 95.8% of 216 transitions at 0.49 false alarms per minute (F1 0.90); a fixed two-block test reaches F1 0.88 |

The gyroscope gives the largest improvement in both tasks. Which gyroscope
features help depends on phone placement: per-axis features for a phone fixed
at the waist, gravity-aligned features for a phone in a pocket.

## Repository layout

```text
glrt/          library: loaders, features, classifiers, change detectors
baseline/      variance-threshold baselines and their reports
analysis/      experiment scripts; each output folder has its own README
tests/         unit tests
submission/    report, slides, and the figure script
Datasets/      UCI HAR and WISDM v1.1 (UCI HAPT and WISDM 507 are downloaded separately)
IEEE_Conference_Template/IEEEtran.cls   LaTeX class for the report
```

Experiment write-ups:

| Folder | Contents |
|---|---|
| `analysis/hapt_transitions/` | Change detection on continuous UCI HAPT recordings |
| `analysis/gyro_features/` | Gyroscope features on UCI HAR and WISDM 507 |
| `analysis/six_class_optimization/` | Feature set and covariance search for the Gaussian classifier |
| `analysis/robust_likelihoods/` | Gaussian vs Student-t vs Laplace class likelihoods |
| `analysis/rda_glrt/`, `analysis/gravity_features/` | RDA and gravity-aligned features |
| `analysis/fundamental_signal_audit/` | Timestamp and boundary audit showing WISDM v1.1 cannot support transition detection |
| `baseline/` | Variance-threshold baselines for UCI HAR and WISDM v1.1 |

## Setup

Python 3.11 or newer with NumPy. The figure script also needs Matplotlib.

UCI HAR and WISDM v1.1 are included under `Datasets/`. Download the other two
from the UCI repository and unzip them as follows (both are git-ignored):

| Dataset | Source | Location |
|---|---|---|
| UCI HAPT | https://archive.ics.uci.edu/dataset/341 | `Datasets/UCI_HAPT/` (containing `RawData/`) |
| WISDM 507 | https://archive.ics.uci.edu/dataset/507 | `Datasets/WISDM_507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset/wisdm-dataset/` |

## Reproduce

Run from the repository root.

```bash
python3 -m unittest discover -s tests                 # unit tests

# Recognition
python3 baseline/variance_threshold_baseline.py
python3 baseline/wisdm_variance_threshold_baseline.py
python3 analysis/optimize_six_class_glrt.py --dataset all
python3 analysis/compare_robust_likelihoods.py --dataset all
python3 analysis/evaluate_rda_glrt.py --dataset all
python3 analysis/evaluate_gravity_features.py --dataset all
python3 glrt/improved_six_class_glrt.py --dataset all
python3 analysis/evaluate_gyro_features.py            # UCI HAR, about 14 min
python3 analysis/evaluate_wisdm507_gyro.py            # WISDM 507, about 6 min

# Change detection
python3 analysis/evaluate_hapt_transitions.py         # about 20 s

# Data audit
python3 analysis/fundamental_signal_audit.py
```

Figures, report, and slides: see [`submission/README.md`](submission/README.md).

## Datasets and licences

- UCI Human Activity Recognition Using Smartphones (UCI 240)
- UCI Smartphone-Based Recognition of Human Activities and Postural Transitions (UCI 341)
- WISDM Activity Prediction v1.1
- WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (UCI 507)

Consult the licence and citation notice of each dataset before redistributing
or using it in published work.
