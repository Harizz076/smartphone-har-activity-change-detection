#!/usr/bin/env python3
"""Load phone accelerometer + gyroscope windows from WISDM (UCI dataset 507).

Only the five whole-body activities are used: walking, jogging, stairs,
sitting, standing. The phone was carried in a pocket, so the 13 hand-oriented
activities are excluded.

Preprocessing, per subject and activity:

1. Drop rows with a repeated timestamp (subject 1629's files contain each
   session twice) and sort by time.
2. Phones sampled at roughly 20, 25, or 50 Hz despite a 20 Hz request, so both
   streams are linearly interpolated onto one 20 Hz grid covering the interval
   where accelerometer and gyroscope overlap. This also aligns them.
3. The grid is cut into non-overlapping 10 s (200-sample) windows. A window is
   dropped if either raw stream has a gap longer than ``MAX_GAP_S`` inside it,
   so no window interpolates across missing data.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

ACTIVITY_CODES = {"A": "Walking", "B": "Jogging", "C": "Stairs", "D": "Sitting", "E": "Standing"}
ACTIVITIES = tuple(ACTIVITY_CODES.values())
SUBJECTS = tuple(range(1600, 1651))
TEST_SUBJECTS = frozenset(subject for subject in SUBJECTS if subject % 3 == 0)
RATE_HZ = 20.0
WINDOW = 200
MAX_GAP_S = 0.25
DEFAULT_ROOT = (Path(__file__).resolve().parent.parent / "Datasets/WISDM_507"
                / "wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset"
                / "wisdm-dataset/raw/phone")

Sample = tuple[float, float, float]
Stream = list[tuple[float, float, float, float]]  # (seconds, x, y, z)


@dataclass
class Window:
    subject: int
    activity: str
    accel: tuple[Sample, ...]
    gyro: tuple[Sample, ...]


@dataclass
class LoadReport:
    windows_kept: int = 0
    windows_dropped_for_gaps: int = 0
    duplicate_rows_removed: int = 0
    malformed_rows: int = 0
    missing_recordings: list[tuple[int, str]] = field(default_factory=list)


def read_streams(path: Path, report: LoadReport) -> dict[str, Stream]:
    """Return de-duplicated, time-sorted streams keyed by activity code."""
    seen: dict[str, dict[int, tuple[float, float, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.strip().rstrip(";").split(",")
        if len(fields) != 6:
            report.malformed_rows += 1
            continue
        if fields[1] not in ACTIVITY_CODES:
            continue
        try:
            stamp = int(fields[2])
            values = (float(fields[3]), float(fields[4]), float(fields[5]))
        except ValueError:
            report.malformed_rows += 1
            continue
        rows = seen.setdefault(fields[1], {})
        if stamp in rows:
            report.duplicate_rows_removed += 1
            continue
        rows[stamp] = values
    return {code: [(stamp / 1e9, *rows[stamp]) for stamp in sorted(rows)]
            for code, rows in seen.items()}


def interpolate(stream: Stream, times: list[float]) -> list[Sample]:
    """Linear interpolation of a time-sorted stream at sorted query times."""
    stamps = [row[0] for row in stream]
    output = []
    for time in times:
        right = min(max(bisect_right(stamps, time), 1), len(stamps) - 1)
        left = right - 1
        span = stamps[right] - stamps[left]
        weight = 0.0 if span <= 0 else (time - stamps[left]) / span
        weight = min(max(weight, 0.0), 1.0)
        output.append(tuple(stream[left][axis] + weight * (stream[right][axis] - stream[left][axis])
                            for axis in (1, 2, 3)))
    return output


def max_gap(stream: Stream, start: float, end: float) -> float:
    """Largest spacing between raw samples that bracket [start, end]."""
    stamps = [row[0] for row in stream]
    first = max(bisect_right(stamps, start) - 1, 0)
    last = min(bisect_right(stamps, end), len(stamps) - 1)
    segment = stamps[first:last + 1]
    return max((b - a for a, b in zip(segment, segment[1:])), default=float("inf"))


def windows_for_recording(subject: int, code: str, accel: Stream, gyro: Stream,
                          report: LoadReport) -> list[Window]:
    start = max(accel[0][0], gyro[0][0])
    end = min(accel[-1][0], gyro[-1][0])
    step = 1.0 / RATE_HZ
    count = int((end - start) / step) + 1
    times = [start + index * step for index in range(count)]
    accel_grid = interpolate(accel, times)
    gyro_grid = interpolate(gyro, times)
    windows = []
    for offset in range(0, count - WINDOW + 1, WINDOW):
        window_start, window_end = times[offset], times[offset + WINDOW - 1]
        if max(max_gap(accel, window_start, window_end),
               max_gap(gyro, window_start, window_end)) > MAX_GAP_S:
            report.windows_dropped_for_gaps += 1
            continue
        windows.append(Window(subject, ACTIVITY_CODES[code],
                              tuple(accel_grid[offset:offset + WINDOW]),
                              tuple(gyro_grid[offset:offset + WINDOW])))
    return windows


def load_windows(root: Path = DEFAULT_ROOT) -> tuple[list[Window], LoadReport]:
    report = LoadReport()
    windows: list[Window] = []
    for subject in SUBJECTS:
        accel = read_streams(root / f"accel/data_{subject}_accel_phone.txt", report)
        gyro = read_streams(root / f"gyro/data_{subject}_gyro_phone.txt", report)
        for code in ACTIVITY_CODES:
            if len(accel.get(code, [])) < 2 or len(gyro.get(code, [])) < 2:
                report.missing_recordings.append((subject, ACTIVITY_CODES[code]))
                continue
            windows.extend(windows_for_recording(subject, code, accel[code], gyro[code], report))
    report.windows_kept = len(windows)
    return windows, report
