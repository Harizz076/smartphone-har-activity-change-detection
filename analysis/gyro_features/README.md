# Gyroscope features for the GLRT classifier

Two datasets carry phone gyroscope data:

- **UCI HAR** (6 classes): body angular velocity for every 128-sample window,
  phone strapped to the waist in a fixed orientation.
- **WISDM 507** (UCI dataset 507, 5 classes): phone accelerometer and
  gyroscope streams, phone in a trouser pocket with uncontrolled orientation.
  Only the whole-body activities are used (walking, jogging, stairs, sitting,
  standing); the 13 hand activities are invisible to a pocketed phone.

WISDM v1.1, the dataset behind the 6-class WISDM result, has no gyroscope and
is not used here.

## Gyroscope feature types

**Per-axis** (`gyro_features`, 12 values): the accelerometer extractor applied
to angular velocity — log variance, cross-axis correlation, and log jerk
energy per axis, plus dominant frequency, spectral entropy, and log band power.
A variant with the three axis means (mostly sensor bias) was also tested.

**Gravity-aligned** (`aligned_gyro_features`, 8 values): the accelerometer
window mean gives the gravity direction g. Angular velocity is split into
rotation about g (turning) and the norm of the rest (tilting, leg swing).
The features are log power and log jerk of both components, plus log power and
the spectral summary of total rotation magnitude. These do not change when the
phone is rotated in the pocket (unit-tested for a 90° turn and an upside-down
flip).

## Protocol

Every feature family uses the same 7 × 8 RDA grid
(λ ∈ {0, .05, .1, .25, .5, .75, 1}, γ ∈ {0, .01, .03, .1, .25, .5, .75, 1})
and three subject-disjoint training folds. Selection maximizes training-fold
balanced accuracy (ties: macro F1, then accuracy). Held-out subjects are
scored once, after selection.

The gravity-aligned gyroscope families were added in a second round, after the
per-axis families had been run on both datasets. They were selected the same
way, but this makes the results exploratory rather than confirmatory.

## UCI HAR (6 classes, 9 held-out subjects, 2,947 windows)

| Features | Count | CV balanced acc. | Test acc.* |
|---|---:|---:|---:|
| Accelerometer (previous final model) | 15 | 87.82% | 87.92% |
| **+ per-axis gyro (selected)** | 27 | **92.26%** | **93.96%** |
| + per-axis gyro with means | 30 | 92.04% | 94.06% |
| Gravity-aligned accel + per-axis gyro | 36 | 92.06% | 93.62% |
| + aligned gyro | 23 | 90.94% | 92.84% |
| Gravity-aligned accel + aligned gyro | 32 | 91.33% | 92.60% |

Selected model (λ = 0.05, γ = 0): accuracy 93.96%, balanced accuracy 93.87%,
macro F1 93.84%. All nine test subjects improve; mean per-subject gain
6.3 points (subject bootstrap 95% CI 3.8 to 9.4).

| Class | Recall before | Recall after |
|---|---:|---:|
| Walking | 91.9% | 91.5% |
| Upstairs | 86.2% | 95.5% |
| Downstairs | 92.9% | 95.2% |
| Sitting | 62.5% | 83.7% |
| Standing | 93.0% | 97.2% |
| Laying | 100.0% | 100.0% |

Sitting improves because standing windows rotate more about the phone's
x axis: on the training set the gyroscope x log variance is −9.26 for sitting
and −7.38 for standing (about 6.5× the variance, Cohen's d = 0.92). This is
consistent with postural sway while standing, though the data cannot confirm
the mechanism. Sitting predicted as standing (78 of 491 windows) is still the
largest error.

## WISDM 507 (5 classes, 17 held-out subjects, 1,448 windows)

Preprocessing (`glrt/wisdm507.py`):

- Subject 1629's files contain every session twice; 35,709 duplicate rows
  were dropped.
- Phones sampled at about 20, 25, or 50 Hz despite the documented 20 Hz, so
  accelerometer and gyroscope are interpolated onto one 20 Hz grid over the
  interval where both exist. Windows spanning a raw gap above 0.25 s are
  dropped (none were).
- 10 s non-overlapping windows (200 samples), as for WISDM v1.1.
- Missing recordings: jogging for subjects 1609 and 1616, stairs for 1642.
- Subjects with ID divisible by 3 are held out (17 of 51), mirroring the
  WISDM v1.1 split. 2,856 training and 1,448 test windows.

| Features | Count | CV balanced acc. | Test acc.* |
|---|---:|---:|---:|
| Accelerometer (baseline) | 15 | 85.29% | 81.63% |
| Gravity-aligned accel | 24 | 88.92% | 88.40% |
| + per-axis gyro | 27 | 83.67% | 83.84% |
| Gravity-aligned accel + per-axis gyro | 36 | 88.29% | 88.88% |
| + aligned gyro | 23 | 88.50% | 89.02% |
| **Gravity-aligned accel + aligned gyro (selected)** | 32 | **90.47%** | **90.75%** |

Selected model (λ = 0.1, γ = 0.01): accuracy 90.75%, balanced accuracy
90.75%, macro F1 90.74%. 15 of 17 test subjects improve over the accelerometer
baseline; mean per-subject gain 9.1 points (95% CI 5.5 to 13.2).

| Class | Recall, accel baseline | Recall, selected |
|---|---:|---:|
| Walking | 69.6% | 86.2% |
| Jogging | 90.7% | 92.4% |
| Stairs | 87.5% | 94.1% |
| Sitting | 79.0% | 86.6% |
| Standing | 81.4% | 94.5% |

Compared with the gravity-aligned accelerometer model alone, the aligned
gyroscope mainly separates sitting from standing (sitting→standing errors
fall from 55 to 32, standing→sitting from 32 to 8), at the cost of some
jogging windows read as walking (jogging recall 98.6% → 92.4%).

\*Test accuracy for non-selected rows is listed for transparency and was not
used to choose anything.

## Placement explains which gyroscope features work

Per-axis gyroscope features add 4.4 points of CV balanced accuracy on UCI HAR
but remove 1.6 points on WISDM 507. Gravity-aligned gyroscope features do the
reverse: best on WISDM 507, about one point behind per-axis on UCI HAR.

The waist strap gives every UCI subject the same phone orientation, so a
rotation about a given phone axis means the same body motion for everyone. In a
pocket the axes point differently for each person, so only orientation-free
summaries transfer across subjects. The same pattern appeared earlier with
gravity-aligned accelerometer features, which helped WISDM and not UCI HAR.

## Caveats

- The UCI test subjects were examined during earlier development, and the
  aligned-gyroscope families were added after the first round. Results are
  exploratory.
- WISDM 507's five classes merge upstairs and downstairs, so its accuracy is
  not comparable with the 6-class WISDM v1.1 result.
- Windows from one subject are correlated; the subject bootstrap is the more
  honest uncertainty estimate.

## Reproduce

```bash
python3 analysis/evaluate_gyro_features.py     # UCI HAR, ~14 min
python3 analysis/evaluate_wisdm507_gyro.py     # WISDM 507, ~6 min (needs the dataset in Datasets/WISDM_507/)
python3 -m unittest discover -s tests
```

Outputs per dataset (`uci_har/`, `wisdm507/`): `summary.json`,
`configuration_search.csv` (every family × configuration), and
`selected_test_predictions.csv`.
