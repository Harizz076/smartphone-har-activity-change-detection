#!/usr/bin/env python3
"""Figures for the HAPT transition experiment.

1. Test-user recall against false alarms per minute for every detector, as
   the threshold sweeps (window length fixed at each detector's training
   choice). Dots mark the frozen training-F1 thresholds.
2. One held-out recording: acceleration, gyroscope magnitude, and the GLR
   score with the frozen threshold, true events, and alarms.

Run after ``evaluate_hapt_transitions.py``. Needs matplotlib.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evaluate_hapt_transitions import OUTPUT, detector_traces, fast_alarms, build_streams  # noqa: E402
from glrt.hapt import RATE_HZ, trigger_time  # noqa: E402

BLUE, RED, GRAY, INK = "#195AA6", "#BE1E2D", "#6E7781", "#20252B"
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#A8ADB3", "axes.linewidth": 0.7, "xtick.labelsize": 7.5,
         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42}
COLORS = {"glr": BLUE, "two_block": RED, "energy": GRAY}
NAMES = {"glr": "GLR", "two_block": "Two-block", "energy": "Energy"}


def operating_curves(summary: dict, out: Path = OUTPUT, stem: str = "operating_curves",
                     height: float = 2.9) -> None:
    rows = list(csv.DictReader((OUTPUT / "threshold_sweeps.csv").open(encoding="utf-8")))
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, height), sharey=True, layout="constrained")
        for axis, feature_set, title in zip(axes, ("accel", "accel_gyro"),
                                            ("Accelerometer", "Accelerometer + gyroscope")):
            for detector in ("glr", "two_block", "energy"):
                points = sorted(((float(r["false_alarms_per_min"]), float(r["recall"]))
                                 for r in rows if r["split"] == "test" and r["feature_set"] == feature_set
                                 and r["detector"] == detector))
                axis.plot([p[0] for p in points], [100 * p[1] for p in points],
                          color=COLORS[detector], linewidth=1.4, label=NAMES[detector])
                chosen = next(r for r in summary["detectors"]
                              if r["feature_set"] == feature_set and r["detector"] == detector)["test"]
                axis.plot(chosen["false_alarms_per_min"], 100 * chosen["recall"], "o",
                          color=COLORS[detector], markersize=4.5)
            axis.set_xlim(0, 3)
            axis.set_ylim(40, 101)
            axis.set_xlabel("False alarms per minute (test users)")
            axis.set_title(title)
            axis.grid(True, color="#E6E8EB", linewidth=0.55)
        axes[0].set_ylabel("Event recall (%)")
        axes[0].legend(frameon=False, loc="lower right")
        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=300)
        plt.close(fig)


def example_trace(summary: dict, out: Path = OUTPUT, stem: str = "example_trace",
                  height: float = 4.4) -> None:
    streams = build_streams()
    chosen = next(r for r in summary["detectors"]
                  if r["feature_set"] == "accel_gyro" and r["detector"] == "glr")
    horizon = int(round(chosen["window_s"] * RATE_HZ / 25))
    traces = detector_traces(streams, "accel_gyro", "glr", horizon)
    index = next(i for i, s in enumerate(streams) if s.test)
    stream, trace = streams[index], traces[index]
    recording = stream.recording
    time = np.arange(len(recording.accel)) / RATE_HZ
    limit = min(time[-1], 330.0)
    alarm_list = fast_alarms(trace, chosen["threshold"])
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(7.16, height), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [1.2, 0.8, 1.0]})
        for axis_index, color, name in zip(range(3), (BLUE, RED, GRAY), "xyz"):
            axes[0].plot(time, recording.accel[:, axis_index], color=color, linewidth=0.5, label=name)
        axes[0].set_ylabel("Acceleration (g)")
        axes[0].legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0))
        axes[1].plot(time, np.linalg.norm(recording.gyro, axis=1), color=INK, linewidth=0.5)
        axes[1].set_ylabel("|ω| (rad/s)")
        axes[2].plot(trigger_time(trace.step), trace.score, color=BLUE, linewidth=0.9)
        axes[2].axhline(chosen["threshold"], color=INK, linestyle="--", linewidth=0.8)
        axes[2].set_yscale("log")
        axes[2].set_ylabel("GLR score G")
        axes[2].set_xlabel(f"Time (s), experiment {recording.experiment}, user {recording.user}")
        for event in stream.events:
            for axis in axes:
                axis.axvspan(event.onset_s, event.end_s, color="#DCE6F3" if event.kind == "postural"
                             else "#F2F3F4", zorder=0)
        for trigger, change in alarm_list:
            axes[2].axvline(change, color=RED, linewidth=0.8)
        axes[2].set_xlim(0, limit)
        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    operating_curves(summary)
    example_trace(summary)


if __name__ == "__main__":
    main()
