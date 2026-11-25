#!/usr/bin/env python3
"""Transition detection on continuous UCI HAPT streams.

Detectors (all label-free, causal):

* GLR: mean-shift scan GLR with a plug-in within-activity covariance
  (``glrt.mean_shift_glr.glr_mean_shift``), horizon in {4, 6, 10} s.
* Two-block: Mahalanobis distance between two adjacent equal blocks with the
  split fixed in the middle, block in {1, 2, 4} s.
* Energy: change in mean motion energy between adjacent blocks, block in
  {1, 2, 4} s. Energy is log std of |a| (accelerometer set) or the mean of the
  standardized log std of |a| and log RMS of |w| (accelerometer + gyro set).

Each runs on two feature sets: accelerometer only (5 features) and
accelerometer + gyroscope (9 features).

Protocol: the within-activity covariance, energy scale, window length, and
threshold are all chosen on the 21 training users. The threshold maximizing
pooled training F1 is frozen and applied once to the 9 test users (the UCI HAR
test users). Recall at fixed false-alarm budgets uses thresholds set on the
training users to meet each budget.

Matching: an alarm hits an event when its estimated change time falls within
the event interval widened by TOLERANCE_S; one alarm per event; alarms in
ignore regions are neither hits nor false alarms.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from glrt.hapt import (  # noqa: E402
    HOP,
    RATE_HZ,
    TEST_USERS,
    change_time,
    events_and_regions,
    feature_stream,
    load_recordings,
    stable_vector_runs,
    trigger_time,
)
from glrt.mean_shift_glr import (  # noqa: E402
    ScoreTrace,
    energy_difference,
    glr_mean_shift,
    match_events,
    pooled_within_covariance,
    two_block_distance,
)

OUTPUT = ROOT / "analysis/hapt_transitions"
TOLERANCE_S = 2.0
REFRACTORY_STEPS = int(4.0 * RATE_HZ / HOP)  # 4 s
MINIMUM_SEGMENT = 3                          # 1.5 s per side
RIDGE = 1e-3
GLR_HORIZONS = (8, 12, 20)                   # 4, 6, 10 s
BLOCKS = (2, 4, 8)                           # 1, 2, 4 s
BUDGETS = (0.25, 0.5, 1.0, 2.0)              # false alarms per minute
THRESHOLD_POINTS = 120


@dataclass
class Stream:
    recording: object
    test: bool
    events: list
    ignore: list
    stable_minutes: float
    features: dict


def fast_alarms(trace: ScoreTrace, threshold: float) -> list[tuple[float, float]]:
    """Vectorized version of ``mean_shift_glr.alarms`` returning times in seconds."""
    above = trace.score > threshold
    rising = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    output, last = [], -10**12
    for position in rising:
        step = int(trace.step[position])
        if step - last >= REFRACTORY_STEPS:
            output.append((float(trigger_time(step)), float(change_time(trace.change[position]))))
            last = step
    return output


def evaluate_threshold(traces, streams, threshold):
    hits = false_alarms = events = 0
    minutes = 0.0
    for trace, stream in zip(traces, streams):
        result = match_events(fast_alarms(trace, threshold), [(e.onset_s, e.end_s) for e in stream.events],
                              TOLERANCE_S, stream.ignore)
        hits += result.true_positives
        false_alarms += result.false_alarms
        events += len(stream.events)
        minutes += stream.stable_minutes
    precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
    recall = hits / events if events else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "false_alarms_per_min": false_alarms / minutes, "hits": hits,
            "false_alarms": false_alarms, "events": events}


def detailed(traces, streams, threshold):
    """Per-kind recall, per-transition recall, delays, and per-user F1."""
    by_kind, by_label, delays, users = {}, {}, [], {}
    for trace, stream in zip(traces, streams):
        result = match_events(fast_alarms(trace, threshold), [(e.onset_s, e.end_s) for e in stream.events],
                              TOLERANCE_S, stream.ignore)
        matched = set(result.matched_events)
        delays.extend(result.delays)
        for index, event in enumerate(stream.events):
            for table, key in ((by_kind, event.kind), (by_label, event.label if event.kind == "postural" else "locomotion")):
                total, hit = table.get(key, (0, 0))
                table[key] = (total + 1, hit + (index in matched))
        user = users.setdefault(stream.recording.user, [0, 0, 0])
        user[0] += result.true_positives
        user[1] += result.false_alarms
        user[2] += len(stream.events)
    user_f1 = {}
    for user, (tp, fa, n) in sorted(users.items()):
        p = tp / (tp + fa) if tp + fa else 0.0
        r = tp / n if n else 0.0
        user_f1[user] = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "recall_by_kind": {k: hit / total for k, (total, hit) in by_kind.items()},
        "recall_by_transition": {k: hit / total for k, (total, hit) in sorted(by_label.items())},
        "delay_s_median": median(delays) if delays else None,
        "delay_s_mean": float(np.mean(delays)) if delays else None,
        "delay_s_quartiles": [float(q) for q in np.percentile(delays, [25, 75])] if delays else None,
        "early_detections": int(sum(d < 0 for d in delays)),
        "user_f1": user_f1,
    }


def build_streams() -> list[Stream]:
    streams = []
    for recording in load_recordings():
        events, ignore, minutes = events_and_regions(recording)
        streams.append(Stream(recording, recording.user in TEST_USERS, events, ignore, minutes,
                              {"accel": feature_stream(recording, False),
                               "accel_gyro": feature_stream(recording, True)}))
    return streams


def detector_traces(streams, feature_set, detector, parameter):
    """Fit training-only quantities, then score every stream."""
    train = [s for s in streams if not s.test]
    runs = [run for s in train for run in stable_vector_runs(s.recording, s.features[feature_set])]
    covariance = pooled_within_covariance(runs, RIDGE)
    precision = np.linalg.inv(covariance)
    if detector == "energy":
        stable = np.vstack(runs)
        if feature_set == "accel":
            columns = [3]
        else:
            columns = [3, 8]
        centre = stable[:, columns].mean(axis=0)
        spread = stable[:, columns].std(axis=0)

        def energy(features):
            return ((features[:, columns] - centre) / spread).mean(axis=1)

        within = np.concatenate([energy(run) - energy(run).mean() for run in runs])
        scale = float(within.std())
    traces = []
    for stream in streams:
        z = stream.features[feature_set]
        if detector == "glr":
            traces.append(glr_mean_shift(z, precision, parameter, MINIMUM_SEGMENT))
        elif detector == "two_block":
            traces.append(two_block_distance(z, precision, parameter))
        else:
            traces.append(energy_difference(energy(z), scale, parameter))
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    streams = build_streams()
    train_idx = [i for i, s in enumerate(streams) if not s.test]
    test_idx = [i for i, s in enumerate(streams) if s.test]
    train_streams = [streams[i] for i in train_idx]
    test_streams = [streams[i] for i in test_idx]
    event_counts = {split: {"postural": sum(e.kind == "postural" for s in group for e in s.events),
                            "locomotion": sum(e.kind == "locomotion" for s in group for e in s.events),
                            "stable_minutes": sum(s.stable_minutes for s in group)}
                    for split, group in (("train", train_streams), ("test", test_streams))}
    print(event_counts)

    sweep_rows, summary_rows = [], []
    for feature_set in ("accel", "accel_gyro"):
        for detector, parameters in (("glr", GLR_HORIZONS), ("two_block", BLOCKS), ("energy", BLOCKS)):
            best = None
            for parameter in parameters:
                traces = detector_traces(streams, feature_set, detector, parameter)
                train_traces = [traces[i] for i in train_idx]
                test_traces = [traces[i] for i in test_idx]
                pooled = np.concatenate([t.score for t in train_traces])
                thresholds = np.unique(np.quantile(pooled, np.linspace(0.2, 0.9995, THRESHOLD_POINTS)))
                train_curve = [evaluate_threshold(train_traces, train_streams, h) for h in thresholds]
                for point in train_curve:
                    sweep_rows.append({"feature_set": feature_set, "detector": detector,
                                       "parameter_s": parameter * HOP / RATE_HZ, "split": "train", **point})
                choice = max(train_curve, key=lambda point: (point["f1"], -point["threshold"]))
                if best is None or choice["f1"] > best[0]["f1"]:
                    best = (choice, parameter, train_curve, train_traces, test_traces, thresholds)
            choice, parameter, train_curve, train_traces, test_traces, thresholds = best
            test_curve = [evaluate_threshold(test_traces, test_streams, h) for h in thresholds]
            for point in test_curve:
                sweep_rows.append({"feature_set": feature_set, "detector": detector,
                                   "parameter_s": parameter * HOP / RATE_HZ, "split": "test", **point})
            test_point = evaluate_threshold(test_traces, test_streams, choice["threshold"])
            budgets = {}
            for budget in BUDGETS:
                feasible = [p for p in train_curve if p["false_alarms_per_min"] <= budget]
                if not feasible:
                    budgets[str(budget)] = None
                    continue
                pick = min(feasible, key=lambda p: p["threshold"])
                budgets[str(budget)] = evaluate_threshold(test_traces, test_streams, pick["threshold"])
            row = {
                "feature_set": feature_set, "detector": detector,
                "window_s": parameter * HOP / RATE_HZ,
                "threshold": choice["threshold"],
                "train": choice, "test": test_point,
                "test_details": detailed(test_traces, test_streams, choice["threshold"]),
                "test_at_train_budget": budgets,
            }
            summary_rows.append(row)
            print(f"{feature_set:10s} {detector:9s} window={row['window_s']:.1f}s "
                  f"train F1={choice['f1']:.3f} | test P={test_point['precision']:.3f} "
                  f"R={test_point['recall']:.3f} F1={test_point['f1']:.3f} "
                  f"FA/min={test_point['false_alarms_per_min']:.2f} "
                  f"delay={row['test_details']['delay_s_median']}")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps({
        "protocol": {"tolerance_s": TOLERANCE_S, "refractory_s": REFRACTORY_STEPS * HOP / RATE_HZ,
                     "feature_window_s": 1.0, "hop_s": HOP / RATE_HZ,
                     "minimum_segment_s": MINIMUM_SEGMENT * HOP / RATE_HZ, "ridge": RIDGE,
                     "test_users": sorted(TEST_USERS),
                     "selection": "window length and threshold maximize pooled training F1"},
        "event_counts": event_counts,
        "detectors": summary_rows,
    }, indent=2), encoding="utf-8")
    with (args.output / "threshold_sweeps.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sweep_rows)


if __name__ == "__main__":
    main()
