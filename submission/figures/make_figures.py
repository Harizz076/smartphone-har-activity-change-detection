#!/usr/bin/env python3
"""Generate every analytical figure used in the final report and slide deck."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


OUT = Path(__file__).resolve().parent / "generated"
BLUE = "#195AA6"
RED = "#BE1E2D"
GRAY = "#C7C9CC"
INK = "#20252B"
GRID = "#E6E8EB"
WHITE = "#FFFFFF"


STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#A8ADB3",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", dpi=300)
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


def load_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def gyro_recall_change() -> None:
    """Per-class test recall without and with gyroscope features (dumbbell plot).

    UCI HAR: 15 accelerometer features vs + per-axis gyroscope (selected model).
    WISDM 507: gravity-aligned accelerometer vs + gravity-aligned gyroscope
    (selected model), so the comparison isolates the gyroscope.
    """
    uci = load_json("analysis/gyro_features/uci_har/summary.json")
    w507 = load_json("analysis/gyro_features/wisdm507/summary.json")
    panels = [
        ("UCI HAR, phone at waist",
         uci["per_family_best"]["original"]["test_recall_not_used_for_selection"],
         uci["test_recall_selected"],
         {"WALKING": "Walking", "WALKING_UPSTAIRS": "Upstairs", "WALKING_DOWNSTAIRS": "Downstairs",
          "SITTING": "Sitting", "STANDING": "Standing", "LAYING": "Lying"}),
        ("WISDM 507, phone in pocket",
         w507["per_family_best"]["gravity"]["test_recall_not_used_for_selection"],
         w507["test_recall_selected"],
         {"Walking": "Walking", "Jogging": "Jogging", "Stairs": "Stairs",
          "Sitting": "Sitting", "Standing": "Standing"}),
    ]
    before_color, after_color = "#7FA6D6", BLUE
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), sharex=True, layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1]})
        for axis, (title, before, after, names) in zip(axes, panels):
            keys = list(names)[::-1]
            y = np.arange(len(keys))
            old = np.array([100 * before[k] for k in keys])
            new = np.array([100 * after[k] for k in keys])
            axis.hlines(y, np.minimum(old, new), np.maximum(old, new), color="#C9D6E8", linewidth=2.0, zorder=1)
            axis.scatter(old, y, s=36, color=before_color, edgecolor=WHITE, linewidth=1.0, zorder=2,
                         label="without gyroscope")
            axis.scatter(new, y, s=36, color=after_color, edgecolor=WHITE, linewidth=1.0, zorder=3,
                         label="with gyroscope")
            axis.set_yticks(y, [names[k] for k in keys])
            axis.set_xlim(55, 101)
            axis.set_xlabel("Test recall (%)")
            axis.set_title(title, loc="left")
            axis.grid(axis="x", color=GRID, linewidth=0.55)
            axis.set_axisbelow(True)
            axis.tick_params(axis="y", length=0)
        axes[1].legend(frameon=False, loc="lower left", handletextpad=0.2)
        save_figure(fig, "gyro_recall_change")


def confusion_matrices() -> None:
    uci = load_json("analysis/gyro_features/uci_har/summary.json")["selected_test_metrics"]
    wisdm = load_json("glrt/results/improved/wisdm_metrics.json")
    w507 = load_json("analysis/gyro_features/wisdm507/summary.json")["selected_test_metrics"]
    panels = [
        ("UCI HAR, + gyro", uci, ["Walk", "Up", "Down", "Sit", "Stand", "Lay"]),
        ("WISDM v1.1, gravity + RDA", wisdm, ["Walk", "Jog", "Up", "Down", "Sit", "Stand"]),
        ("WISDM 507, gravity + gyro", w507, ["Walk", "Jog", "Stairs", "Sit", "Stand"]),
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("signature_blue", [WHITE, "#DCE6F3", BLUE])
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), layout="constrained")
        for axis, (name, metrics, labels) in zip(axes, panels):
            matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
            normalized = matrix / matrix.sum(axis=1, keepdims=True)
            image = axis.imshow(normalized * 100, vmin=0, vmax=100, cmap=cmap,
                                interpolation="nearest", aspect="equal")
            size = len(labels)
            axis.set_xticks(range(size), labels, rotation=40, ha="right", fontsize=6.5)
            axis.set_yticks(range(size), labels, fontsize=6.5)
            axis.set_xlabel("Predicted", fontsize=7.5)
            axis.set_title(name, fontsize=8)
            for row in range(size):
                for column in range(size):
                    value = normalized[row, column] * 100
                    axis.text(column, row, f"{value:.0f}", ha="center", va="center",
                              color=WHITE if value >= 55 else INK, fontsize=6)
        axes[0].set_ylabel("True activity", fontsize=7.5)
        colorbar = fig.colorbar(image, ax=axes, shrink=0.75, pad=0.02)
        colorbar.set_label("Row-normalized rate (%)", fontsize=7)
        save_figure(fig, "confusion_matrices")


def hapt_figures() -> None:
    from analysis.plot_hapt_transitions import example_trace, operating_curves
    summary = load_json("analysis/hapt_transitions/summary.json")
    OUT.mkdir(parents=True, exist_ok=True)
    operating_curves(summary, OUT, "hapt_operating_curves", height=2.55)
    example_trace(summary, OUT, "hapt_example_trace", height=3.5)


def main() -> None:
    gyro_recall_change()
    confusion_matrices()
    hapt_figures()
    manifest = {
        "palette": {"blue": BLUE, "red": RED, "gray": GRAY},
        "outputs": [
            "gyro_recall_change", "confusion_matrices",
            "hapt_operating_curves", "hapt_example_trace",
        ],
        "formats": ["pdf", "png"],
        "notes": "All figures use held-out results stored in the repository. Confusion matrices are normalized within true class. The HAPT example trace reads raw recordings from Datasets/UCI_HAPT.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
