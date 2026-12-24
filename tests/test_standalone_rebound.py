"""Research branch invariants, synthetic examples only."""
import unittest

import numpy as np
from scipy import signal

from cess_blr import adaptive_clean
from cess_blr.rebound import _peer_gain, rebound_clean


def mixture(fs):
    t = np.arange(fs * 30) / fs
    artifact = np.zeros(len(t))
    for c in np.arange(2., 29., 3.):
        u = (t - c) / np.where(t < c, .11, .22)
        artifact += 90 * (1 + np.cos(np.pi * np.clip(u, -1, 1)))
    sos = signal.butter(4, .5, fs=fs, btype="highpass", output="sos")
    background = 5 * np.sin(2 * np.pi * 9 * t) + np.random.default_rng(1).standard_normal(len(t)) * 3
    return signal.sosfiltfilt(sos, artifact) + background, background


class ReboundTest(unittest.TestCase):
    def test_donor_exclusion(self):
        good = np.full(5, .6)
        self.assertEqual(_peer_gain(good, 0), .6)
        good[0] = -1000.
        self.assertEqual(_peer_gain(good, 0), .6)
        self.assertEqual(_peer_gain(good[:4], 0), 0.)
        good[1:3] = -.6
        self.assertEqual(_peer_gain(good, 0), 0.)

    def test_few_events(self):
        for n in (500, 1820):
            x = mixture(200)[0][:n]
            y, d = rebound_clean(x, 200)
            self.assertFalse(d["rebound_events"])
            np.testing.assert_array_equal(y, adaptive_clean(x, 200)[0])

    def test_masks_and_known_lobes(self):
        for fs in (200, 256):
            x, s = mixture(fs)
            base, prev = adaptive_clean(x, fs)
            revised, d = rebound_clean(x, fs)
            self.assertTrue(d["rebound_events"])
            self.assertLess(np.linalg.norm(revised - s), np.linalg.norm(base - s))
            self.assertEqual(d["base_write_intervals"], prev["write_intervals"])
            added = np.zeros(len(x), bool)
            for row in d["rebound_events"]:
                a, b, p = row["start"], row["end"], row["peak"]
                self.assertGreaterEqual(row["peers"], 4)
                self.assertLessEqual(max(abs(p - a), abs(b - 1 - p)), round(.60 * fs))
                self.assertFalse(added[a:b].any())
                added[a + 1:b - 1] = True
            for a, b in prev["write_intervals"]:
                self.assertFalse(added[a:b].any())
            self.assertEqual(revised[~added].tobytes(), base[~added].tobytes())
            np.testing.assert_allclose(rebound_clean(-2 * x, fs)[0], -2 * revised, atol=1.e-8)


if __name__ == "__main__":
    unittest.main()
