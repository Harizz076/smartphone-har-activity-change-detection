#!/usr/bin/env python3
"""Causal change detectors for sequences of feature vectors.

All detectors are label-free: they see only the feature sequence. Labels are
used later, by ``match_events``, to score the alarms.

GLR detector (Kay, Detection Theory, Ch. 12, Eq. 12.11, extended to vectors):
within a trailing horizon of N vectors, H0 says all share one mean; H1(k) says
the first k and the last N-k have different means. With a known common
covariance S, maximizing the likelihood over the unknown means gives

    g(k) = k (N - k) / N * (m1 - m2)^T S^{-1} (m1 - m2),

on the 2 log-likelihood-ratio scale. The detector reports G = max_k g(k) and
the maximizing split. S is estimated from training data and plugged in, so
this is a plug-in GLRT. Because of the maximization over k and the overlap
between successive horizons, G has no usable textbook null distribution; the
threshold is calibrated empirically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ScoreTrace:
    """One score per evaluation step.

    ``step`` is the index of the newest feature vector the score could see;
    ``change`` is the index of the first vector after the estimated change.
    """
    step: np.ndarray
    score: np.ndarray
    change: np.ndarray


def pooled_within_covariance(segments: Sequence[np.ndarray], ridge: float) -> np.ndarray:
    """Covariance of feature vectors around their own segment mean, pooled.

    Each segment should be one stable activity bout. Removing each segment's
    mean leaves within-regime variability, which is what S models in H0 and H1.
    ``ridge`` (relative to the mean variance) keeps the estimate invertible.
    """
    residuals = [segment - segment.mean(axis=0) for segment in segments if len(segment) > 1]
    if not residuals:
        raise ValueError("Need at least one segment with two or more vectors")
    stacked = np.vstack(residuals)
    dof = len(stacked) - len(residuals)
    covariance = stacked.T @ stacked / max(dof, 1)
    scale = float(np.trace(covariance)) / covariance.shape[0]
    covariance = covariance + ridge * max(scale, 1e-12) * np.eye(covariance.shape[0])
    np.linalg.cholesky(covariance)  # raises if not positive definite
    return covariance


def glr_mean_shift(features: np.ndarray, precision: np.ndarray, horizon: int,
                   minimum_segment: int) -> ScoreTrace:
    """Scan GLR for a mean change inside every trailing horizon."""
    z = np.asarray(features, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("features must be a finite (T, d) array")
    if horizon <= 2 * minimum_segment or minimum_segment < 1:
        raise ValueError("horizon must exceed twice the minimum segment length")
    count = len(z)
    if count < horizon:
        empty = np.array([], dtype=int)
        return ScoreTrace(empty, np.array([], dtype=float), empty)
    cumulative = np.vstack((np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)))
    splits = np.arange(minimum_segment, horizon - minimum_segment + 1)
    starts = np.arange(0, count - horizon + 1)
    # left mean: z[s : s+k], right mean: z[s+k : s+N]
    left_sum = cumulative[starts[:, None] + splits[None, :]] - cumulative[starts][:, None, :]
    total = cumulative[starts + horizon] - cumulative[starts]
    right_sum = total[:, None, :] - left_sum
    difference = left_sum / splits[None, :, None] - right_sum / (horizon - splits)[None, :, None]
    quadratic = np.einsum("tkd,de,tke->tk", difference, precision, difference)
    profile = (splits * (horizon - splits) / horizon)[None, :] * quadratic
    best = profile.argmax(axis=1)
    return ScoreTrace(starts + horizon - 1, profile[np.arange(len(starts)), best],
                      starts + splits[best])


def two_block_distance(features: np.ndarray, precision: np.ndarray, block: int) -> ScoreTrace:
    """Baseline B: Mahalanobis distance between two adjacent equal blocks.

    The split is fixed at the middle of the 2*block window; no search over k.
    """
    z = np.asarray(features, dtype=float)
    count = len(z)
    if count < 2 * block:
        empty = np.array([], dtype=int)
        return ScoreTrace(empty, np.array([], dtype=float), empty)
    cumulative = np.vstack((np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)))
    starts = np.arange(0, count - 2 * block + 1)
    previous = (cumulative[starts + block] - cumulative[starts]) / block
    recent = (cumulative[starts + 2 * block] - cumulative[starts + block]) / block
    difference = recent - previous
    distance = np.sqrt(np.einsum("td,de,te->t", difference, precision, difference))
    return ScoreTrace(starts + 2 * block - 1, distance, starts + block)


def energy_difference(energy: np.ndarray, scale: float, block: int) -> ScoreTrace:
    """Baseline A: change in mean motion energy between adjacent blocks.

    ``energy`` is one scalar per feature vector (e.g. log RMS of acceleration
    magnitude); ``scale`` is its training-set within-activity spread.
    """
    values = np.asarray(energy, dtype=float)
    count = len(values)
    if count < 2 * block:
        empty = np.array([], dtype=int)
        return ScoreTrace(empty, np.array([], dtype=float), empty)
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    starts = np.arange(0, count - 2 * block + 1)
    previous = (cumulative[starts + block] - cumulative[starts]) / block
    recent = (cumulative[starts + 2 * block] - cumulative[starts + block]) / block
    return ScoreTrace(starts + 2 * block - 1, np.abs(recent - previous) / scale, starts + block)


def alarms(trace: ScoreTrace, threshold: float, refractory: int) -> list[tuple[int, int, float]]:
    """Rising-edge threshold crossings, at most one per ``refractory`` steps.

    Returns (trigger step, estimated change index, score) tuples. Uses only the
    score trace, never labels.
    """
    output: list[tuple[int, int, float]] = []
    above_before = False
    last = -10**12
    for step, score, change in zip(trace.step, trace.score, trace.change):
        above = bool(score > threshold)
        if above and not above_before and step - last >= refractory:
            output.append((int(step), int(change), float(score)))
            last = int(step)
        above_before = above
    return output


@dataclass(frozen=True)
class MatchResult:
    true_positives: int
    false_alarms: int
    missed: int
    ignored: int
    delays: list[float]          # trigger time minus event onset, seconds
    matched_events: list[int]


def match_events(alarm_times: Sequence[tuple[float, float]],
                 events: Sequence[tuple[float, float]],
                 tolerance: float,
                 ignore: Sequence[tuple[float, float]] = ()) -> MatchResult:
    """One-to-one matching of alarms to annotated change intervals.

    ``alarm_times`` holds (trigger time, estimated change time). An alarm can
    match an event when its estimated change time lies in
    [onset - tolerance, end + tolerance]. Each event takes at most one alarm
    (the earliest eligible one), so repeated alarms cannot inflate recall.
    Unmatched alarms whose change time falls in an ``ignore`` interval
    (unannotated stretches) are neither hits nor false alarms; every other
    unmatched alarm is a false alarm.
    """
    used = [False] * len(events)
    delays: list[float] = []
    matched: list[int] = []
    false_alarms = ignored = 0
    for trigger, change in sorted(alarm_times):
        candidates = [index for index, (onset, end) in enumerate(events)
                      if not used[index] and onset - tolerance <= change <= end + tolerance]
        if candidates:
            index = min(candidates, key=lambda i: abs(change - events[i][0]))
            used[index] = True
            matched.append(index)
            delays.append(trigger - events[index][0])
        elif any(start <= change <= end for start, end in ignore):
            ignored += 1
        else:
            false_alarms += 1
    hits = sum(used)
    return MatchResult(hits, false_alarms, len(events) - hits, ignored, delays, matched)
