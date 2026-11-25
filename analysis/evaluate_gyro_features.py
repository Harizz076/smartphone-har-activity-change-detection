#!/usr/bin/env python3
"""Test whether UCI HAR gyroscope features improve the six-class GLRT.

Four feature families are compared under the same RDA grid and the same
subject-disjoint training folds used by the earlier experiments:

* original: 15 accelerometer features (current UCI HAR model)
* gyro: original + 12 gyroscope dynamics features
* gyro_means: original + 15 gyroscope features including axis means
* gravity_gyro: 24 gravity-aligned accelerometer features + 12 gyroscope features
* aligned_gyro: original + 8 orientation-invariant gyroscope features
* gravity_aligned_gyro: gravity-aligned + 8 orientation-invariant gyroscope features

The two aligned-gyro families were added in a second round, after the first
four had been run; selection still used training folds only.

The configuration with the best training-fold balanced accuracy (ties: macro
F1, then accuracy) is selected. Held-out subjects are scored afterwards; their
labels play no part in selection. Test scores for the non-selected families
are written for transparency only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evaluate_rda_glrt import (  # noqa: E402
    GAMMAS,
    LAMBDAS,
    Configuration,
    bootstrap_mean_delta,
    cross_validate,
    fit_test,
    rank_key,
    subject_accuracies,
)
from analysis.optimize_six_class_glrt import Dataset, group_folds  # noqa: E402
from glrt.gravity_features import GRAVITY_FEATURE_NAMES, extract_gravity_features  # noqa: E402
from glrt.gyro_features import (  # noqa: E402
    ALIGNED_GYRO_NAMES,
    GYRO_DYNAMIC_NAMES,
    aligned_gyro_features,
    GYRO_MEAN_NAMES,
    gyro_features,
    read_uci_gyro,
)
from glrt.six_class_glrt import (  # noqa: E402
    FEATURE_NAMES,
    UCI_ACTIVITIES,
    extract_features,
    read_uci_partition,
)

DATA = ROOT / "Datasets/human+activity+recognition+using+smartphones/UCI HAR Dataset"
OUTPUT = ROOT / "analysis/gyro_features/uci_har"
RATE = 50.0
REFERENCE = ("original", Configuration(0.0, 0.03))  # current UCI HAR final model


def build_families() -> dict[str, tuple[list[str], Dataset]]:
    parts = {}
    for partition in ("train", "test"):
        acc, labels = read_uci_partition(DATA, partition)
        gyro = read_uci_gyro(DATA, partition)
        if len(gyro) != len(acc):
            raise ValueError(f"{partition}: gyroscope and accelerometer windows differ")
        groups = tuple(int(value) for value in
                       (DATA / partition / f"subject_{partition}.txt").read_text().split())
        base = [extract_features(window, RATE) for window in acc]
        gravity = [extract_gravity_features(window, RATE) for window in acc]
        gyro_full = [gyro_features(window, RATE, include_means=True) for window in gyro]
        aligned = [aligned_gyro_features(a, g, RATE) for a, g in zip(acc, gyro)]
        parts[partition] = {
            "labels": tuple(labels), "groups": groups,
            "original": base,
            "gyro": [a + g[3:] for a, g in zip(base, gyro_full)],
            "gyro_means": [a + g for a, g in zip(base, gyro_full)],
            "gravity_gyro": [a + g[3:] for a, g in zip(gravity, gyro_full)],
            "aligned_gyro": [a + g for a, g in zip(base, aligned)],
            "gravity_aligned_gyro": [a + g for a, g in zip(gravity, aligned)],
        }
    names = {
        "original": list(FEATURE_NAMES),
        "gyro": list(FEATURE_NAMES) + list(GYRO_DYNAMIC_NAMES),
        "gyro_means": list(FEATURE_NAMES) + list(GYRO_MEAN_NAMES) + list(GYRO_DYNAMIC_NAMES),
        "gravity_gyro": list(FEATURE_NAMES) + list(GRAVITY_FEATURE_NAMES) + list(GYRO_DYNAMIC_NAMES),
        "aligned_gyro": list(FEATURE_NAMES) + list(ALIGNED_GYRO_NAMES),
        "gravity_aligned_gyro": list(FEATURE_NAMES) + list(GRAVITY_FEATURE_NAMES) + list(ALIGNED_GYRO_NAMES),
    }
    train, test = parts["train"], parts["test"]
    return {
        family: (names[family], Dataset(
            "UCI HAR", UCI_ACTIVITIES,
            tuple(tuple(v) for v in train[family]), train["labels"], train["groups"],
            tuple(tuple(v) for v in test[family]), test["labels"], test["groups"],
        ))
        for family in names
    }


def per_class_recall(metrics: dict) -> dict[str, float]:
    return {label: row["recall"] for label, row in metrics["per_class"].items()}


def search_and_report(families: dict[str, tuple[list[str], Dataset]],
                      reference: tuple[str, Configuration | None], output: Path) -> dict:
    """Select the best family/RDA configuration on training folds, then test once.

    ``reference`` names the baseline family and its configuration. A ``None``
    configuration means "the baseline family's own best training-fold setting".
    """
    reference_data = families[reference[0]][1]
    class_order = reference_data.class_order
    assignment, _ = group_folds(reference_data.train_groups,
                                reference_data.train_labels, class_order)

    rows, best_by_family = [], {}
    for family, (_, dataset) in families.items():
        for mixing in LAMBDAS:
            for gamma in GAMMAS:
                result = cross_validate(dataset, assignment, Configuration(mixing, gamma))
                metrics = result["metrics"]
                rows.append({
                    "family": family, "lambda": mixing, "gamma": gamma,
                    "cv_accuracy": metrics["accuracy"],
                    "cv_balanced_accuracy": metrics["balanced_accuracy"],
                    "cv_macro_f1": metrics["macro_f1"],
                })
                if family not in best_by_family or rank_key(result) > rank_key(best_by_family[family]):
                    best_by_family[family] = result
        best = best_by_family[family]
        print(f"{family:13s} best CV balanced={best['metrics']['balanced_accuracy']:.2%} "
              f"(lambda={best['config'].covariance_mixing}, gamma={best['config'].eigenvalue_shrinkage})")

    selected_family = max(best_by_family, key=lambda name: rank_key(best_by_family[name]))
    selected_config = best_by_family[selected_family]["config"]

    reference_config = reference[1] or best_by_family[reference[0]]["config"]
    reference_test = fit_test(reference_data, reference_config)
    family_tests = {name: fit_test(families[name][1], best_by_family[name]["config"])
                    for name in families}
    selected = family_tests[selected_family]

    test_data = families[selected_family][1]
    before = subject_accuracies(reference_data, reference_test["predictions"])
    after = subject_accuracies(test_data, selected["predictions"])
    deltas = {subject: after[subject] - before[subject] for subject in before}

    summary = {
        "dataset": reference_data.name,
        "status": "exploratory_post_development_evaluation",
        "selection_protocol": "best training-fold balanced accuracy over all families and RDA grid",
        "selected_family": selected_family,
        "selected_lambda": selected_config.covariance_mixing,
        "selected_gamma": selected_config.eigenvalue_shrinkage,
        "selected_feature_names": families[selected_family][0],
        "selected_cv_metrics": best_by_family[selected_family]["metrics"],
        "selected_test_metrics": selected["metrics"],
        "reference": {"family": reference[0], "lambda": reference_config.covariance_mixing,
                      "gamma": reference_config.eigenvalue_shrinkage,
                      "test_metrics": reference_test["metrics"]},
        "per_family_best": {
            name: {
                "feature_count": len(families[name][0]),
                "lambda": best_by_family[name]["config"].covariance_mixing,
                "gamma": best_by_family[name]["config"].eigenvalue_shrinkage,
                "cv_balanced_accuracy": best_by_family[name]["metrics"]["balanced_accuracy"],
                "test_accuracy_not_used_for_selection": family_tests[name]["metrics"]["accuracy"],
                "test_balanced_accuracy_not_used_for_selection":
                    family_tests[name]["metrics"]["balanced_accuracy"],
                "test_recall_not_used_for_selection": per_class_recall(family_tests[name]["metrics"]),
                "test_confusion_not_used_for_selection": family_tests[name]["metrics"]["confusion_matrix"],
            }
            for name in families
        },
        "test_recall_reference": per_class_recall(reference_test["metrics"]),
        "test_recall_selected": per_class_recall(selected["metrics"]),
        "subject_accuracy_reference": before,
        "subject_accuracy_selected": after,
        "subject_mean_delta": sum(deltas.values()) / len(deltas),
        "subject_mean_delta_bootstrap_95ci": bootstrap_mean_delta(deltas),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "configuration_search.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "selected_test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["window", "subject", "actual", "predicted", "correct"])
        for index, (subject, actual, predicted) in enumerate(
                zip(test_data.test_groups, test_data.test_labels, selected["predictions"])):
            writer.writerow([index, subject, actual, predicted, actual == predicted])
    print(f"selected={selected_family}; test accuracy {selected['metrics']['accuracy']:.2%} "
          f"(reference {reference_test['metrics']['accuracy']:.2%}); "
          f"balanced {selected['metrics']['balanced_accuracy']:.2%}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    search_and_report(build_families(), REFERENCE, args.output)


if __name__ == "__main__":
    main()
