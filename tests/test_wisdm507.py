import math
import tempfile
import unittest
from pathlib import Path

from glrt.gyro_features import ALIGNED_GYRO_NAMES, aligned_gyro_features
from glrt.wisdm507 import (
    LoadReport,
    MAX_GAP_S,
    WINDOW,
    interpolate,
    max_gap,
    read_streams,
    windows_for_recording,
)


def stream(rate_hz: float, seconds: float, start: float = 0.0):
    step = 1.0 / rate_hz
    return [(start + i * step, math.sin(i * step), math.cos(i * step), 9.8)
            for i in range(int(seconds * rate_hz) + 1)]


class InterpolationTests(unittest.TestCase):
    def test_linear_values_are_exact(self):
        data = [(0.0, 0.0, 0.0, 0.0), (1.0, 10.0, -10.0, 2.0)]
        self.assertEqual(interpolate(data, [0.25]), [(2.5, -2.5, 0.5)])

    def test_resampling_50hz_to_20hz_matches_the_signal(self):
        grid = [i / 20 for i in range(40)]
        values = interpolate(stream(50.0, 2.0), grid)
        for time, (x, y, _) in zip(grid, values):
            self.assertAlmostEqual(x, math.sin(time), places=3)
            self.assertAlmostEqual(y, math.cos(time), places=3)

    def test_max_gap_sees_missing_samples(self):
        data = stream(20.0, 2.0)
        gapped = data[:10] + data[20:]
        self.assertAlmostEqual(max_gap(data, 0.1, 1.5), 0.05, places=9)
        self.assertAlmostEqual(max_gap(gapped, 0.1, 1.5), 0.55, places=9)


class LoaderTests(unittest.TestCase):
    def test_duplicate_rows_are_dropped_and_rows_sorted(self):
        lines = ["1629,A,2000000000,1,2,3;", "1629,A,1000000000,4,5,6;",
                 "1629,A,2000000000,1,2,3;", "1629,F,1500000000,0,0,0;", ""]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.txt"
            path.write_text("\n".join(lines))
            report = LoadReport()
            streams = read_streams(path, report)
        self.assertEqual(report.duplicate_rows_removed, 1)
        self.assertEqual(list(streams), ["A"])  # hand activity F is excluded
        self.assertEqual([row[0] for row in streams["A"]], [1.0, 2.0])

    def test_windows_use_overlap_and_drop_gaps(self):
        accel = stream(50.0, 25.0)
        gyro = stream(25.0, 25.0, start=0.5)
        report = LoadReport()
        windows = windows_for_recording(1600, "A", accel, gyro, report)
        self.assertEqual(len(windows), 2)  # 24.5 s of overlap -> two 10 s windows
        self.assertTrue(all(len(w.accel) == len(w.gyro) == WINDOW for w in windows))

        gap_start = next(i for i, row in enumerate(gyro) if row[0] > 3.0)
        skip = int((MAX_GAP_S + 0.1) * 25)
        gapped = gyro[:gap_start] + gyro[gap_start + skip:]
        report = LoadReport()
        windows = windows_for_recording(1600, "A", accel, gapped, report)
        self.assertEqual(report.windows_dropped_for_gaps, 1)
        self.assertEqual(len(windows), 1)


class AlignedGyroTests(unittest.TestCase):
    def setUp(self):
        self.accel = [(0.1 * math.sin(i / 3), 0.2 * math.cos(i / 4), 9.8) for i in range(200)]
        self.gyro = [(0.3 * math.sin(i / 5), 0.2 * math.cos(i / 7), 0.1 * math.sin(i / 2))
                     for i in range(200)]

    def test_length_and_finite(self):
        values = aligned_gyro_features(self.accel, self.gyro, 20.0)
        self.assertEqual(len(values), len(ALIGNED_GYRO_NAMES))
        self.assertTrue(all(math.isfinite(v) for v in values))

    def test_invariant_to_phone_rotation(self):
        def turn(samples):  # 90 degree rotation of the phone about its z axis
            return [(-y, x, z) for x, y, z in samples]

        def flip(samples):  # phone upside down in the pocket
            return [(x, -y, -z) for x, y, z in samples]

        original = aligned_gyro_features(self.accel, self.gyro, 20.0)
        for transform in (turn, flip):
            rotated = aligned_gyro_features(transform(self.accel), transform(self.gyro), 20.0)
            for left, right in zip(original, rotated):
                self.assertAlmostEqual(left, right, places=9)

    def test_rejects_misaligned_windows(self):
        with self.assertRaises(ValueError):
            aligned_gyro_features(self.accel, self.gyro[:-1], 20.0)


if __name__ == "__main__":
    unittest.main()
