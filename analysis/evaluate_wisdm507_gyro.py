#!/usr/bin/env python3
"""Five-class GLRT on WISDM 507 phone data, with and without gyroscope features.

Classes: walking, jogging, stairs, sitting, standing. Subjects with an ID
divisible by 3 (17 of 51) are held out, mirroring the WISDM v1.1 split rule.

Feature families compared under the same RDA grid and subject-disjoint
training folds as the UCI HAR experiment:

* original: 15 accelerometer features
* gravity: 24 gravity-aligned accelerometer features
* gyro: original + 12 gyroscope dynamics features
* gravity_gyro: gravity + 12 gyroscope dynamics features
* aligned_gyro: original + 8 orientation-invariant gyroscope features
* gravity_aligned_gyro: gravity + 8 orientation-invariant gyroscope features

The two aligned-gyro families were added in a second round, after the first
four had been run; selection still used training folds only.

The baseline is the best accelerometer-only configuration on the training
folds. Held-out labels are not used for any selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evaluate_gyro_features import search_and_report  # noqa: E402
from analysis.optimize_six_class_glrt import Dataset  # noqa: E402
from glrt.gravity_features import GRAVITY_FEATURE_NAMES, extract_gravity_features  # noqa: E402
from glrt.gyro_features import (  # noqa: E402
    ALIGNED_GYRO_NAMES,
    GYRO_DYNAMIC_NAMES,
    aligned_gyro_features,
    gyro_features,
)  # noqa: E402
from glrt.six_class_glrt import FEATURE_NAMES, extract_features  # noqa: E402
from glrt.wisdm507 import ACTIVITIES, RATE_HZ, TEST_SUBJECTS, load_windows  # noqa: E402

OUTPUT = ROOT / "analysis/gyro_features/wisdm507"


def build_families() -> tuple[dict[str, tuple[list[str], Dataset]], dict]:
    windows, report = load_windows()
    features = {"original": [], "gravity": [], "gyro": [], "gravity_gyro": [],
                "aligned_gyro": [], "gravity_aligned_gyro": []}
    for window in windows:
        base = extract_features(window.accel, RATE_HZ)
        gravity = extract_gravity_features(window.accel, RATE_HZ)
        gyro = gyro_features(window.gyro, RATE_HZ)
        features["original"].append(base)
        features["gravity"].append(gravity)
        features["gyro"].append(base + gyro)
        features["gravity_gyro"].append(gravity + gyro)
        aligned = aligned_gyro_features(window.accel, window.gyro, RATE_HZ)
        features["aligned_gyro"].append(base + aligned)
        features["gravity_aligned_gyro"].append(gravity + aligned)
    names = {
        "original": list(FEATURE_NAMES),
        "gravity": list(FEATURE_NAMES) + list(GRAVITY_FEATURE_NAMES),
        "gyro": list(FEATURE_NAMES) + list(GYRO_DYNAMIC_NAMES),
        "gravity_gyro": list(FEATURE_NAMES) + list(GRAVITY_FEATURE_NAMES) + list(GYRO_DYNAMIC_NAMES),
        "aligned_gyro": list(FEATURE_NAMES) + list(ALIGNED_GYRO_NAMES),
        "gravity_aligned_gyro": list(FEATURE_NAMES) + list(GRAVITY_FEATURE_NAMES) + list(ALIGNED_GYRO_NAMES),
    }
    train = [i for i, w in enumerate(windows) if w.subject not in TEST_SUBJECTS]
    test = [i for i, w in enumerate(windows) if w.subject in TEST_SUBJECTS]

    def pick(values, indices):
        return tuple(values[i] for i in indices)

    labels = [w.activity for w in windows]
    groups = [w.subject for w in windows]
    families = {
        family: (names[family], Dataset(
            "WISDM 507", ACTIVITIES,
            pick(features[family], train), pick(labels, train), pick(groups, train),
            pick(features[family], test), pick(labels, test), pick(groups, test),
        ))
        for family in names
    }
    load_summary = {
        "windows_kept": report.windows_kept,
        "windows_dropped_for_gaps": report.windows_dropped_for_gaps,
        "duplicate_rows_removed": report.duplicate_rows_removed,
        "malformed_rows": report.malformed_rows,
        "missing_recordings": report.missing_recordings,
        "train_windows": len(train), "test_windows": len(test),
        "test_subjects": sorted(TEST_SUBJECTS),
    }
    return families, load_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    families, load_summary = build_families()
    print(load_summary)
    summary = search_and_report(families, ("original", None), args.output)
    summary["preprocessing"] = load_summary
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
