"""Standalone zero-dataset unit tests for finalized support-restricted CESS-BLR.

Runs out of the box on any fresh clone (`python -B -m unittest discover -s tests -p "test_*.py"`).
"""
import unittest
import numpy as np

from cess_blr import (
    overlap_add_clean,
    streaming_clean,
    strict_local_clean,
)
from cess_blr.detect import lowpass, lowpass_filtfilt


class StandaloneCoreVerification(unittest.TestCase):
    def _synthetic_blink_record(self, fs: float = 256.0, duration_s: float = 30.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        n = int(round(fs * duration_s))
        t = np.arange(n) / fs
        bg = (
            12.0 * np.sin(2 * np.pi * 9.5 * t + 0.3)
            + 7.0 * np.sin(2 * np.pi * 5.2 * t + 1.1)
            + 3.5 * rng.standard_normal(n)
        )
        art = np.zeros(n)
        for center in (3.5, 8.2, 13.7, 19.1, 24.8):
            u = (t - center) / np.where(t < center, 0.14, 0.28)
            m = np.abs(u) <= 1.0
            art[m] += 180.0 * 0.5 * (1.0 + np.cos(np.pi * u[m]))
        return bg, bg + art

    def test_cached_lowpass_matches_filtfilt(self):
        rng = np.random.default_rng(7)
        for fs in (200.0, 256.0):
            x = rng.standard_normal(int(10 * fs))
            y_fast = lowpass(x, fs, 12.0)
            y_ref = lowpass_filtfilt(x, fs, 12.0)
            np.testing.assert_allclose(y_fast, y_ref, rtol=0.0, atol=1e-13)

    def test_strict_local_support_and_clean_passthrough(self):
        bg, x = self._synthetic_blink_record(256.0, 30.0)
        y, diag = strict_local_clean(x, 256.0)
        mask = np.zeros(len(x), dtype=bool)
        for a, b in diag["write_intervals"]:
            mask[a:b] = True
        # Exact sample identity outside permitted interior write mask W
        self.assertTrue(np.array_equal(y[~mask], x[~mask]))
        # Substantial reconstruction error drop on blink mixture
        err_raw = np.linalg.norm(x - bg)
        err_clean = np.linalg.norm(y - bg)
        self.assertLess(err_clean, 0.35 * err_raw)
        # Constant vector passthrough
        const = np.full(2000, 5.25)
        yc, dc = strict_local_clean(const, 200.0)
        self.assertTrue(np.array_equal(yc, const))
        self.assertEqual(dc["write_intervals"], [])

    def test_polarity_scale_and_offset_equivariance(self):
        _, x = self._synthetic_blink_record(200.0, 20.0, seed=11)
        y, _ = strict_local_clean(x, 200.0)
        y_neg, _ = strict_local_clean(-x, 200.0)
        rel_neg = np.linalg.norm(y_neg + y) / np.linalg.norm(y)
        self.assertLess(rel_neg, 1e-10)
        y_scaled, _ = strict_local_clean(2.5 * x + 17.0, 200.0)
        rel_sc = np.linalg.norm(y_scaled - (2.5 * y + 17.0)) / np.linalg.norm(2.5 * y + 17.0)
        self.assertLess(rel_sc, 1e-10)

    def test_overlap_add_and_buffered_streaming(self):
        bg, x = self._synthetic_blink_record(200.0, 60.0, seed=19)
        y_ola = overlap_add_clean(x, 200.0, window_s=30.0, overlap_s=4.0)
        y_str, s_diag = streaming_clean(x, 200.0, buffer_s=30.0, hop_s=2.0, lookahead_s=2.0)
        self.assertEqual(y_ola.shape, x.shape)
        self.assertEqual(y_str.shape, x.shape)
        self.assertGreater(len(s_diag), 10)
        cc = float(np.corrcoef(y_ola, y_str)[0, 1])
        self.assertGreater(cc, 0.98)
        self.assertLess(np.linalg.norm(y_str - bg), 0.35 * np.linalg.norm(x - bg))


if __name__ == "__main__":
    unittest.main()
