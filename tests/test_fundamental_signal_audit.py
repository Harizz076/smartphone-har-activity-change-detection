#!/usr/bin/env python3
"""Tests for the mathematical core of the raw-signal audit."""
from __future__ import annotations

import math
import unittest

from analysis.fundamental_signal_audit import mean_shift_glr


class FixedBoundaryGlrtTests(unittest.TestCase):
    def test_matches_gaussian_unknown_variance_likelihood_ratio(self) -> None:
        left = [0.0, 1.0]
        right = [2.0, 4.0]
        overall = sum(left + right) / 4
        sse0 = sum((value - overall) ** 2 for value in left + right)
        sse1 = sum((value - 0.5) ** 2 for value in left)
        sse1 += sum((value - 3.0) ** 2 for value in right)
        expected = 4 * math.log(sse0 / sse1)
        score, effect = mean_shift_glr(left, right)
        self.assertAlmostEqual(score, expected, places=12)
        self.assertGreater(effect, 0.0)

    def test_no_mean_change_has_zero_score(self) -> None:
        score, effect = mean_shift_glr([0.0, 2.0], [0.0, 2.0])
        self.assertAlmostEqual(score, 0.0, places=12)
        self.assertAlmostEqual(effect, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
