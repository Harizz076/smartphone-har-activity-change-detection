#!/usr/bin/env python3
"""Continuous UCI HAPT streams (UCI dataset 341) for transition detection.

Each experiment is one unbroken 50 Hz recording from a waist-mounted phone:
acceleration in g and angular velocity in rad/s. ``RawData/labels.txt`` gives
1-based, inclusive sample ranges for six basic activities (1-6) and six
postural transitions (7-12). Labels never overlap; unlabelled gaps occur
between some segments.

Ground-truth events (labels are used only for scoring, never as detector input):

* every postural-transition segment is one event spanning its labelled interval;
* every change between two *different* basic activities is one event spanning
  the unlabelled gap between them (in HAPT these never touch).

Unlabelled time outside events (recording edges, gaps between two bouts of the
same activity, gaps next to a transition) is an ignore region. False alarms are
counted per minute of labelled basic activity.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE_HZ = 50.0
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "Datasets/UCI_HAPT"
TEST_USERS = frozenset({2, 4, 9, 10, 12, 13, 18, 20, 24})  # same as UCI HAR
TRANSITION_NAMES = {7: "STAND_TO_SIT", 8: "SIT_TO_STAND", 9: "SIT_TO_LIE",
                    10: "LIE_TO_SIT", 11: "STAND_TO_LIE", 12: "LIE_TO_STAND"}


@dataclass(frozen=True)
class Segment:
    activity: int
    start: int  # 0-based, inclusive
    end: int    # 0-based, inclusive


@dataclass(frozen=True)
class Event:
    kind: str          # "postural" or "locomotion"
    label: str         # transition name, or "A->B"
    onset_s: float
    end_s: float


@dataclass
class Recording:
    experiment: int
    user: int
    accel: np.ndarray  # (samples, 3), g
    gyro: np.ndarray   # (samples, 3), rad/s
    segments: list[Segment]

    @property
    def duration_s(self) -> float:
        return len(self.accel) / RATE_HZ


def load_recordings(root: Path = DEFAULT_ROOT) -> list[Recording]:
    rows = np.loadtxt(root / "RawData/labels.txt", dtype=int, ndmin=2)
    recordings = []
    for experiment in sorted(set(rows[:, 0])):
        mine = rows[rows[:, 0] == experiment]
        user = int(mine[0, 1])
        name = f"exp{experiment:02d}_user{user:02d}.txt"
        accel = np.loadtxt(root / "RawData" / f"acc_{name}")
        gyro = np.loadtxt(root / "RawData" / f"gyro_{name}")
        if accel.shape != gyro.shape:
            raise ValueError(f"experiment {experiment}: accelerometer and gyroscope differ in length")
        segments = sorted((Segment(int(a), int(s) - 1, int(e) - 1) for _, _, a, s, e in mine),
                          key=lambda segment: segment.start)
        for left, right in zip(segments, segments[1:]):
            if right.start <= left.end:
                raise ValueError(f"experiment {experiment}: overlapping labels")
        if segments[-1].end >= len(accel):
            raise ValueError(f"experiment {experiment}: label past end of signal")
        recordings.append(Recording(int(experiment), user, accel, gyro, segments))
    return recordings


def events_and_regions(recording: Recording) -> tuple[list[Event], list[tuple[float, float]], float]:
    """Return ground-truth events, ignore regions (seconds), and stable minutes."""
    to_s = 1.0 / RATE_HZ
    segments = recording.segments
    events: list[Event] = []
    covered: list[tuple[int, int]] = [(s.start, s.end) for s in segments]
    for segment in segments:
        if segment.activity in TRANSITION_NAMES:
            events.append(Event("postural", TRANSITION_NAMES[segment.activity],
                                segment.start * to_s, (segment.end + 1) * to_s))
    for left, right in zip(segments, segments[1:]):
        if left.activity < 7 and right.activity < 7 and left.activity != right.activity:
            events.append(Event("locomotion", f"{left.activity}->{right.activity}",
                                (left.end + 1) * to_s, right.start * to_s))
            covered.append((left.end + 1, right.start - 1))
    covered.sort()
    ignore: list[tuple[float, float]] = []
    cursor = 0
    for start, end in covered:
        if start > cursor:
            ignore.append((cursor * to_s, start * to_s))
        cursor = max(cursor, end + 1)
    if cursor < len(recording.accel):
        ignore.append((cursor * to_s, len(recording.accel) * to_s))
    stable_minutes = sum(s.end - s.start + 1 for s in segments if s.activity < 7) * to_s / 60
    events.sort(key=lambda event: event.onset_s)
    return events, ignore, stable_minutes


WINDOW = 50  # 1 s
HOP = 25     # 0.5 s

ACCEL_FEATURES = ("acc_mean_x", "acc_mean_y", "acc_mean_z",
                  "acc_log_std_magnitude", "acc_log_rms_jerk_magnitude")
GYRO_FEATURES = ("gyro_mean_x", "gyro_mean_y", "gyro_mean_z", "gyro_log_rms_magnitude")


def feature_stream(recording: Recording, use_gyro: bool) -> np.ndarray:
    """One feature vector per 1 s window, every 0.5 s.

    Accelerometer: axis means (posture), log std of |a| (motion energy), and
    log RMS of the first difference of |a| (jerk). Gyroscope (optional): axis
    means (net rotation, large during a posture change) and log RMS of |w|.
    """
    count = (len(recording.accel) - WINDOW) // HOP + 1
    starts = np.arange(count) * HOP
    index = starts[:, None] + np.arange(WINDOW)[None, :]
    accel = recording.accel[index]                     # (count, WINDOW, 3)
    magnitude = np.linalg.norm(accel, axis=2)
    jerk = np.diff(magnitude, axis=1)
    columns = [accel.mean(axis=1),
               np.log(magnitude.std(axis=1) + 1e-4)[:, None],
               np.log(np.sqrt((jerk ** 2).mean(axis=1)) + 1e-4)[:, None]]
    if use_gyro:
        gyro = recording.gyro[index]
        columns += [gyro.mean(axis=1),
                    np.log(np.sqrt((gyro ** 2).sum(axis=2).mean(axis=1)) + 1e-4)[:, None]]
    return np.hstack(columns)


def vector_times(count: int) -> np.ndarray:
    """Centre time (s) of each feature window."""
    return (np.arange(count) * HOP + WINDOW / 2) / RATE_HZ


def trigger_time(step: np.ndarray | int) -> np.ndarray | float:
    """Time (s) at which a decision using vectors up to ``step`` is available."""
    return (np.asarray(step) * HOP + WINDOW) / RATE_HZ


def change_time(change: np.ndarray | int) -> np.ndarray | float:
    """Estimated change time: midway between centres of vectors change-1 and change."""
    return (np.asarray(change) * HOP + WINDOW / 2 - HOP / 2) / RATE_HZ


def stable_vector_runs(recording: Recording, features: np.ndarray) -> list[np.ndarray]:
    """Feature vectors whose window lies wholly inside one basic-activity segment."""
    starts = np.arange(len(features)) * HOP
    runs = []
    for segment in recording.segments:
        if segment.activity >= 7:
            continue
        inside = (starts >= segment.start) & (starts + WINDOW - 1 <= segment.end)
        if inside.sum() > 1:
            runs.append(features[inside])
    return runs
