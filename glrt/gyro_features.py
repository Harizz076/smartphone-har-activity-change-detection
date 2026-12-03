#!/usr/bin/env python3
"""Gyroscope features for UCI HAR and WISDM 507 phone windows.

UCI HAR ships body angular velocity (rad/s) for every 128-sample window,
aligned row-for-row with the accelerometer windows. WISDM 507 gyroscope
windows come from ``glrt.wisdm507``. WISDM v1.1 has no gyroscope.

Two feature types are provided: per-axis statistics (``gyro_features``) and
orientation-invariant statistics in the gravity frame (``aligned_gyro_features``).
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean
from typing import Sequence

from glrt.gravity_features import _log_power, _scalar_spectrum
from glrt.six_class_glrt import FEATURE_NAMES, extract_features

Window = tuple[tuple[float, float, float], ...]

# Same statistics as the accelerometer features, computed on angular velocity.
# Index 0-2 of extract_features are axis means; for a gyroscope these mostly
# reflect bias and slow drift, so they are kept in a separate family.
GYRO_MEAN_NAMES = tuple(f"gyro_{name}" for name in FEATURE_NAMES[:3])
GYRO_DYNAMIC_NAMES = tuple(f"gyro_{name}" for name in FEATURE_NAMES[3:])


ALIGNED_GYRO_NAMES = (
    "gyro_log_magnitude_power",
    "gyro_log_about_gravity_power",
    "gyro_log_across_gravity_power",
    "gyro_log_about_gravity_jerk",
    "gyro_log_across_gravity_jerk",
    "gyro_magnitude_dominant_frequency_hz",
    "gyro_magnitude_spectral_entropy",
    "gyro_magnitude_log_band_power",
)


def read_uci_gyro(root: Path, partition: str) -> list[Window]:
    """Return gyroscope windows in the same order as ``read_uci_partition``."""
    signal_dir = root / partition / "Inertial Signals"
    axes: list[list[list[float]]] = []
    for axis in ("x", "y", "z"):
        path = signal_dir / f"body_gyro_{axis}_{partition}.txt"
        with path.open(encoding="utf-8") as handle:
            axes.append([[float(value) for value in line.split()]
                         for line in handle if line.strip()])
    if not len(axes[0]) == len(axes[1]) == len(axes[2]):
        raise ValueError("UCI gyroscope axes are not aligned")
    return [tuple(zip(axes[0][row], axes[1][row], axes[2][row]))
            for row in range(len(axes[0]))]


def gyro_features(samples: Sequence[tuple[float, float, float]],
                  sample_rate: float, include_means: bool = False) -> tuple[float, ...]:
    """Gyroscope log variances, correlations, jerk energies, and spectrum.

    With ``include_means`` the three axis means are prepended.
    """
    vector = extract_features(samples, sample_rate)
    return vector if include_means else vector[3:]


def aligned_gyro_features(accel: Sequence[tuple[float, float, float]],
                          gyro: Sequence[tuple[float, float, float]],
                          sample_rate: float) -> tuple[float, ...]:
    """Gyroscope summaries that do not depend on how the phone is oriented.

    The accelerometer window mean estimates the gravity direction g. Angular
    velocity is split into the component about g (turning) and the norm of the
    remainder (tilting/swinging). Both, and the total magnitude, are invariant
    to rotating the phone about g; the magnitude is invariant to any rotation.
    """
    if len(accel) != len(gyro) or len(gyro) < 3:
        raise ValueError("Accelerometer and gyroscope windows must align and have >= 3 samples")
    mean = [fmean(sample[axis] for sample in accel) for axis in range(3)]
    norm = math.sqrt(sum(value * value for value in mean))
    unit = (0.0, 0.0, 1.0) if norm <= 1e-12 else tuple(value / norm for value in mean)
    about, across, magnitude = [], [], []
    for sample in gyro:
        projection = sum(value * direction for value, direction in zip(sample, unit))
        total = sum(value * value for value in sample)
        about.append(projection)
        across.append(math.sqrt(max(total - projection * projection, 0.0)))
        magnitude.append(math.sqrt(total))

    def jerk(values: list[float]) -> list[float]:
        return [current - previous for previous, current in zip(values, values[1:])]

    vector = (
        _log_power(magnitude),
        _log_power(about),
        _log_power(across),
        _log_power(jerk(about)),
        _log_power(jerk(across)),
        *_scalar_spectrum(magnitude, sample_rate),
    )
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Aligned gyroscope features are not finite")
    return vector
