# `glrt/`: detectors, classifiers, features, and loaders

Library code used by the experiment scripts in `analysis/`. Nothing here reads
labels when computing a detection score.

| Module | What it provides |
|---|---|
| `six_class_glrt.py` | UCI HAR and WISDM v1.1 loaders, the 15 accelerometer features, Gaussian class models, and the maximum-likelihood decision rule. Running it reproduces the original fixed-configuration six-class result in `results/`. |
| `rda_glrt.py` | Friedman's regularized discriminant analysis (class-to-pooled mixing λ, eigenvalue shrinkage γ). |
| `robust_likelihoods.py` | Student-t (fixed ν, fitted by EM) and independent Laplace class likelihoods. |
| `gravity_features.py` | Nine gravity-aligned accelerometer features, invariant to phone rotation about gravity. |
| `gyro_features.py` | Per-axis gyroscope features, gravity-aligned gyroscope features, and the UCI HAR gyroscope loader. |
| `wisdm507.py` | WISDM 507 phone loader: de-duplication, resampling of accelerometer and gyroscope onto a shared 20 Hz grid, 10 s windows. |
| `improved_six_class_glrt.py` | Runs the training-selected WISDM v1.1 model (gravity-aligned features with RDA) and writes `results/improved/`. |
| `hapt.py` | UCI HAPT continuous recordings, ground-truth events and ignore regions, and the 1 s / 0.5 s detection features. |
| `mean_shift_glr.py` | The mean-shift scan GLR, the two-block and energy baselines, alarm generation, and one-to-one event matching. |

Design notes and earlier results:

- `SIX_CLASS_GLRT_REPORT.md`: derivation and results of the six-class Gaussian GLRT.
- `LITERATURE_REVIEW.md`: the review behind the RDA and gravity-aligned feature experiments.
