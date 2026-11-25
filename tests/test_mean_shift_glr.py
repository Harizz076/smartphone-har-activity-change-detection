import unittest

import numpy as np

from glrt.mean_shift_glr import (
    ScoreTrace,
    alarms,
    energy_difference,
    glr_mean_shift,
    match_events,
    pooled_within_covariance,
    two_block_distance,
)


def brute_force_glr(window: np.ndarray, precision: np.ndarray, minimum: int):
    n = len(window)
    best = (-1.0, -1)
    for k in range(minimum, n - minimum + 1):
        d = window[:k].mean(axis=0) - window[k:].mean(axis=0)
        g = k * (n - k) / n * d @ precision @ d
        best = max(best, (g, k))
    return best


class GlrTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_matches_brute_force(self):
        z = self.rng.normal(size=(40, 3))
        precision = np.linalg.inv(np.cov(z.T) + 0.1 * np.eye(3))
        trace = glr_mean_shift(z, precision, horizon=12, minimum_segment=3)
        for position, step in enumerate(trace.step):
            start = step - 11
            g, k = brute_force_glr(z[start:step + 1], precision, 3)
            self.assertAlmostEqual(trace.score[position], g, places=9)
            self.assertEqual(trace.change[position], start + k)

    def test_scalar_case_is_kay_eq_12_11(self):
        z = np.array([[0.0], [0.0], [0.0], [2.0], [2.0], [2.0]])
        trace = glr_mean_shift(z, np.array([[1.0 / 0.5]]), horizon=6, minimum_segment=2)
        # (mean1 - mean2)^2 / (sigma^2 (1/N1 + 1/N2)) = 4 / (0.5 * 2/3) = 12
        self.assertAlmostEqual(trace.score[0], 12.0)
        self.assertEqual(trace.change[0], 3)

    def test_locates_a_known_mean_shift(self):
        z = self.rng.normal(scale=0.3, size=(100, 2))
        z[60:] += [2.0, -1.0]
        trace = glr_mean_shift(z, np.eye(2) / 0.09, horizon=20, minimum_segment=3)
        peak = int(np.argmax(trace.score))
        self.assertLessEqual(abs(trace.change[peak] - 60), 1)
        quiet = trace.score[trace.step < 55]
        self.assertGreater(trace.score[peak], 10 * np.percentile(quiet, 95))

    def test_short_sequence_returns_empty(self):
        trace = glr_mean_shift(np.zeros((5, 2)), np.eye(2), horizon=10, minimum_segment=2)
        self.assertEqual(len(trace.score), 0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            glr_mean_shift(np.zeros((20, 2)), np.eye(2), horizon=6, minimum_segment=3)
        bad = np.zeros((20, 2))
        bad[3, 1] = np.nan
        with self.assertRaises(ValueError):
            glr_mean_shift(bad, np.eye(2), horizon=10, minimum_segment=3)

    def test_ridge_makes_singular_covariance_usable(self):
        segment = np.column_stack([np.arange(10.0), 2 * np.arange(10.0)])  # rank 1
        covariance = pooled_within_covariance([segment], ridge=1e-3)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))

    def test_pooled_covariance_ignores_segment_means(self):
        a = self.rng.normal(size=(500, 2))
        b = self.rng.normal(size=(500, 2)) + 100.0
        covariance = pooled_within_covariance([a, b], ridge=0.0)
        np.testing.assert_allclose(covariance, np.eye(2), atol=0.15)


class BaselineTests(unittest.TestCase):
    def test_two_block_split_is_fixed_at_the_middle(self):
        z = np.zeros((20, 1))
        z[10:] = 1.0
        trace = two_block_distance(z, np.eye(1), block=4)
        peak = int(np.argmax(trace.score))
        self.assertEqual(trace.change[peak], 10)
        self.assertAlmostEqual(trace.score[peak], 1.0)

    def test_energy_difference_scales(self):
        energy = np.r_[np.zeros(10), np.full(10, 3.0)]
        trace = energy_difference(energy, scale=1.5, block=5)
        self.assertAlmostEqual(trace.score.max(), 2.0)


class AlarmAndMatchingTests(unittest.TestCase):
    def test_rising_edges_with_refractory(self):
        trace = ScoreTrace(np.arange(10), np.array([0, 5, 5, 0, 5, 0, 0, 5, 0, 0.0]),
                           np.arange(10))
        self.assertEqual([a[0] for a in alarms(trace, 1.0, refractory=1)], [1, 4, 7])
        self.assertEqual([a[0] for a in alarms(trace, 1.0, refractory=5)], [1, 7])

    def test_one_alarm_per_event(self):
        events = [(10.0, 12.0), (30.0, 31.0)]
        alarm_times = [(11.0, 10.5), (12.0, 11.5), (50.0, 49.0)]
        result = match_events(alarm_times, events, tolerance=1.0)
        self.assertEqual((result.true_positives, result.false_alarms, result.missed),
                         (1, 2, 1))
        self.assertEqual(result.delays, [1.0])

    def test_ignored_regions_are_not_false_alarms(self):
        result = match_events([(5.0, 5.0)], [(20.0, 21.0)], tolerance=1.0,
                              ignore=[(4.0, 6.0)])
        self.assertEqual((result.false_alarms, result.ignored), (0, 1))


if __name__ == "__main__":
    unittest.main()
