import math
import tempfile
import unittest
from pathlib import Path

from glrt.gyro_features import (
    GYRO_DYNAMIC_NAMES,
    GYRO_MEAN_NAMES,
    gyro_features,
    read_uci_gyro,
)


def rotation(index: int) -> tuple[float, float, float]:
    return (0.3 * math.sin(index / 4), 0.1 * math.cos(index / 6), 0.05 * math.sin(index / 9))


class GyroFeatureTests(unittest.TestCase):
    def test_lengths_and_finite_values(self):
        samples = tuple(rotation(index) for index in range(128))
        dynamic = gyro_features(samples, 50.0)
        full = gyro_features(samples, 50.0, include_means=True)
        self.assertEqual(len(dynamic), len(GYRO_DYNAMIC_NAMES))
        self.assertEqual(len(full), len(GYRO_MEAN_NAMES) + len(GYRO_DYNAMIC_NAMES))
        self.assertEqual(full[3:], dynamic)
        self.assertTrue(all(math.isfinite(value) for value in full))

    def test_constant_bias_does_not_change_dynamic_features(self):
        samples = tuple(rotation(index) for index in range(128))
        biased = tuple((x + 0.02, y - 0.01, z + 0.03) for x, y, z in samples)
        for left, right in zip(gyro_features(samples, 50.0), gyro_features(biased, 50.0)):
            self.assertAlmostEqual(left, right, places=9)

    def test_reader_pairs_axes_row_by_row(self):
        with tempfile.TemporaryDirectory() as directory:
            signals = Path(directory) / "train" / "Inertial Signals"
            signals.mkdir(parents=True)
            for offset, axis in enumerate("xyz"):
                rows = [" ".join(str(row * 10 + offset + column / 100) for column in range(4))
                        for row in range(2)]
                (signals / f"body_gyro_{axis}_train.txt").write_text("\n".join(rows) + "\n")
            windows = read_uci_gyro(Path(directory), "train")
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[1][2], (10.02, 11.02, 12.02))

    def test_reader_rejects_misaligned_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            signals = Path(directory) / "test" / "Inertial Signals"
            signals.mkdir(parents=True)
            for axis, rows in (("x", 2), ("y", 2), ("z", 1)):
                (signals / f"body_gyro_{axis}_test.txt").write_text("0 0 0\n" * rows)
            with self.assertRaises(ValueError):
                read_uci_gyro(Path(directory), "test")


if __name__ == "__main__":
    unittest.main()
