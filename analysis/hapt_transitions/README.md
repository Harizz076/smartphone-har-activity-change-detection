# Transition detection on continuous UCI HAPT streams

This is the project's change-detection experiment: detect *when* the
activity changes in a continuous phone recording, and compare a GLR change
detector against simple threshold baselines.

## Why HAPT

None of the other datasets has continuous recordings across activity changes.
UCI HAR is pre-cut into windows; WISDM v1.1 has 16 usable switches; WISDM 507
records each activity as a separate session (0 of 877 label switches have a
gap under 2 s). UCI HAPT (UCI dataset 341) is the continuous release of the
UCI HAR experiment: the same 30 subjects and waist-mounted phone, 61 unbroken
50 Hz recordings with accelerometer (g) and gyroscope (rad/s), and labelled
start/end samples for six basic activities and six postural transitions.

Data audit (`glrt/hapt.py` validates these on load):

- accelerometer and gyroscope lengths match in all 61 recordings;
- labels are 1-based and inclusive, never overlap, and never pass the end of
  the signal; 642 neighbouring segments touch, 511 have an unlabelled gap;
- 358 postural transitions (58–62 per type), 1.5–9.9 s long (median 3.6 s);
- 365 changes between two different basic activities, always separated by an
  unlabelled gap.

## Ground truth

Labels are used only for scoring.

- **Postural events** (358): each transition segment, spanning its labelled
  interval.
- **Locomotion events** (365): each change between two different basic
  activities (for example walking → upstairs), spanning the unlabelled gap
  between them.
- **Ignore regions**: all other unlabelled time (recording edges, gaps between
  two bouts of the same activity, gaps next to a transition). Alarms there are
  neither hits nor false alarms.
- **False alarms per minute** use labelled basic-activity time as the
  denominator.

An alarm hits an event when its *estimated change time* lies within the event
interval widened by 2 s. Each event takes at most one alarm, so repeated alarms
cannot inflate recall. Delay is trigger time minus event onset.

## Features

One vector per 1 s window, every 0.5 s.

| Set | Features |
|---|---|
| Accelerometer (5) | axis means (posture), log std of \|a\|, log RMS of the first difference of \|a\| |
| + gyroscope (9) | the above, plus gyroscope axis means (net rotation) and log RMS of \|ω\| |

## Detectors

All three are causal and never see labels.

- **GLR** (`glrt/mean_shift_glr.py`): for the last N vectors, test one mean
  against a mean change at split k, with a fixed common covariance S:

  g(k) = k(N−k)/N · (m₁ − m₂)ᵀ S⁻¹ (m₁ − m₂),  G = max over k of g(k).

  For a scalar this is Kay's Eq. 12.11 (unit-tested). S is the pooled
  covariance of training vectors around their own activity-bout mean, with a
  ridge of 10⁻³ × mean variance, so this is a plug-in GLRT. Minimum segment
  1.5 s per side. Horizon N ∈ {4, 6, 10} s.
- **Two-block**: Mahalanobis distance (same S) between two adjacent equal
  blocks, split fixed in the middle. Block ∈ {1, 2, 4} s.
- **Energy**: change in mean motion energy between adjacent blocks, scaled by
  its training within-activity spread. Energy is log std of \|a\| (plus log
  RMS of \|ω\| in the gyroscope set). Block ∈ {1, 2, 4} s.

An alarm fires on each upward threshold crossing, at most once every 4 s.

## Protocol

Training users: the 21 UCI HAR training subjects. Test users: 2, 4, 9, 10, 12,
13, 18, 20, 24 (108 postural + 108 locomotion events, 72.1 stable minutes).
The covariance, energy scale, window length, and threshold are all chosen on
training users; the threshold maximizing pooled training F1 is frozen and
applied once to the test users. The chi-square threshold from Kay is not used:
maximizing over k and overlapping horizons change the null distribution, so
thresholds are calibrated empirically.

## Results (test users, frozen training thresholds)

| Features | Detector | Window | Precision | Recall | F1 | FA/min | Median delay |
|---|---|---:|---:|---:|---:|---:|---:|
| Accel | GLR | 10 s | 0.726 | 0.907 | 0.807 | 1.03 | 1.6 s |
| Accel | Two-block | 1 s | 0.838 | 0.815 | 0.826 | 0.47 | 1.5 s |
| Accel | Energy | 1 s | 0.675 | 0.838 | 0.748 | 1.21 | 1.4 s |
| **Accel + gyro** | **GLR** | **4 s** | **0.855** | **0.958** | **0.904** | **0.49** | **1.6 s** |
| Accel + gyro | Two-block | 1 s | 0.860 | 0.907 | 0.883 | 0.44 | 1.3 s |
| Accel + gyro | Energy | 1 s | 0.808 | 0.565 | 0.665 | 0.40 | 0.9 s |

Recall by event type at the same thresholds:

| Features | Detector | Postural | Locomotion | Stand → lie |
|---|---|---:|---:|---:|
| Accel | GLR | 84.3% | 97.2% | 44% |
| Accel | Two-block | 99.1% | 63.9% | 100% |
| Accel + gyro | GLR | 99.1% | 92.6% | 100% |
| Accel + gyro | Two-block | 99.1% | 82.4% | 100% |

Recall at matched false-alarm budgets (threshold set on training users to meet
the budget, then applied to test users; achieved test FA/min in brackets):

| Budget (FA/min) | Accel GLR | Accel two-block | Gyro GLR | Gyro two-block |
|---|---:|---:|---:|---:|
| 0.25 | 54.6% (0.21) | 61.6% (0.17) | 78.7% (0.21) | 83.8% (0.25) |
| 0.5 | 71.3% (0.47) | 71.8% (0.32) | 95.4% (0.46) | 90.7% (0.44) |
| 1.0 | 84.7% (1.32) | 89.4% (0.83) | 97.2% (1.08) | 99.1% (0.87) |

Per-user F1 (subject bootstrap, 10,000 resamples):

- gyroscope GLR vs accelerometer GLR: +0.097, 95% CI 0.060 to 0.138,
  9 of 9 users better;
- gyroscope GLR vs gyroscope two-block: +0.024, 95% CI −0.005 to 0.056,
  6 of 9 users better.

Median delay for the gyroscope GLR is 1.6 s after event onset (interquartile
range 1.2–2.1 s); one detection was early. Transitions last 3.6 s on median, so
most are flagged before they finish.

## What this shows

1. **The gyroscope is the largest improvement.** Every user's F1 rises and false
   alarms nearly halve (1.03 → 0.49 per minute). Posture changes involve trunk
   rotation, which the gyroscope sees directly: stand → lie recall goes from
   44% to 100%.
2. **GLR and the fixed two-block test are close.** With the gyroscope, GLR has
   the best F1, but the per-user advantage over two-block is not statistically
   clear, and at matched false-alarm budgets each wins at some budgets. GLR's
   searched split helps on locomotion changes (92.6% vs 82.4%), which are more
   gradual than posture changes.
3. **The GLR is fragile at low thresholds.** With a long horizon, the score stays
   high for several seconds after a change; at loose thresholds the first
   crossing starts the 4 s refractory period at the wrong split and real events
   are lost. Accelerometer GLR recall collapses beyond about 1.1 FA/min
   (`operating_curves.png`). The 4 s gyroscope GLR degrades gently. The
   two-block baseline is the most robust.
4. **Energy alone is not enough.** It cannot see posture changes that keep motion
   energy low, and adding gyroscope energy lowers its locomotion recall to 33%.

## Caveats

- The accelerometer-only operating points moved by about 0.02 F1 when the
  threshold grid was widened (the gyroscope rows did not change). Treat
  differences of that size between accelerometer-only detectors as noise.
- Window lengths and the 4 s refractory period are engineering choices; only
  window length was tuned.
- Features overlap by 50% and labels come from one lab protocol (scripted
  activity order). This is not free-living data.
- With 9 test users, the per-user confidence intervals are wide.

## Figures

- `operating_curves.png` / `.pdf`: test recall against FA/min for every
  detector; dots mark the frozen thresholds.
- `example_trace.png` / `.pdf`: one held-out recording with acceleration,
  gyroscope magnitude, GLR score, threshold, true events (blue: postural,
  grey: locomotion), and alarms (red, at the estimated change time).

## Reproduce

```bash
# needs Datasets/UCI_HAPT/ from https://archive.ics.uci.edu/dataset/341
python3 analysis/evaluate_hapt_transitions.py          # ~20 s
MPLCONFIGDIR=/tmp/mpl uv run --isolated --no-project --python 3.13 \
  --with 'matplotlib==3.11.2' --with 'numpy==2.5.4' \
  python analysis/plot_hapt_transitions.py
python3 -m unittest discover -s tests
```
