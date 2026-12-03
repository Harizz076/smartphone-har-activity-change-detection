import unittest

import numpy as np

from glrt.hapt import (
    HOP,
    WINDOW,
    Recording,
    Segment,
    change_time,
    events_and_regions,
    feature_stream,
    stable_vector_runs,
    trigger_time,
)


def recording(segments, samples=2000):
    rng = np.random.default_rng(3)
    return Recording(1, 1, rng.normal(size=(samples, 3)), rng.normal(size=(samples, 3)),
                     [Segment(*s) for s in segments])


class EventTests(unittest.TestCase):
    def test_events_ignore_regions_and_stable_time(self):
        # standing 100-599, stand-to-sit 600-699 (touching), sitting 700-999,
        # gap 1000-1099, walking 1100-1499, gap 1500-1599, walking 1600-1899
        rec = recording([(5, 100, 599), (7, 600, 699), (4, 700, 999),
                         (1, 1100, 1499), (1, 1600, 1899)])
        events, ignore, minutes = events_and_regions(rec)
        self.assertEqual([(e.kind, e.label) for e in events],
                         [("postural", "STAND_TO_SIT"), ("locomotion", "4->1")])
        self.assertAlmostEqual(events[0].onset_s, 12.0)
        self.assertAlmostEqual(events[0].end_s, 14.0)
        self.assertAlmostEqual(events[1].onset_s, 20.0)   # gap between sitting and walking
        self.assertAlmostEqual(events[1].end_s, 22.0)
        # recording start, same-activity gap, recording end
        self.assertEqual(ignore, [(0.0, 2.0), (30.0, 32.0), (38.0, 40.0)])
        stable_samples = 500 + 300 + 400 + 300
        self.assertAlmostEqual(minutes, stable_samples / 50 / 60)


class FeatureTests(unittest.TestCase):
    def test_feature_shapes(self):
        rec = recording([(1, 0, 1999)])
        count = (2000 - WINDOW) // HOP + 1
        self.assertEqual(feature_stream(rec, False).shape, (count, 5))
        self.assertEqual(feature_stream(rec, True).shape, (count, 9))

    def test_posture_means_follow_the_signal(self):
        rec = recording([(5, 0, 999)], samples=1000)
        rec.accel[:] = [1.0, 0.0, 0.0]
        features = feature_stream(rec, False)
        np.testing.assert_allclose(features[:, :3], np.tile([1.0, 0.0, 0.0], (len(features), 1)))

    def test_stable_runs_exclude_windows_touching_a_transition(self):
        rec = recording([(5, 0, 499), (7, 500, 599), (4, 600, 1999)])
        runs = stable_vector_runs(rec, feature_stream(rec, False))
        # windows fully inside 0-499: starts 0..450 step 25 -> 19 vectors
        self.assertEqual(len(runs[0]), 19)

    def test_time_mapping(self):
        self.assertAlmostEqual(trigger_time(0), 1.0)      # first window ends at 1 s
        self.assertAlmostEqual(change_time(4), 2.25)      # between centres 2.0 and 2.5 s


if __name__ == "__main__":
    unittest.main()
