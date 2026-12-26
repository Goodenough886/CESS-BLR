"""CA regression checks against synthetic inputs and the bundled 200 Hz archive."""
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import cess_blr_ca
from cess_blr_ca import controller as ca
import cess_blr

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/confidence_assessment/event_reliability"
MIXED = Path(os.environ.get("CESS_BLR_KLADOS_MIXED", ROOT.parent / "databasic/blinkeeg/mixed.npy"))
RATES = (200, 256)
TRAIN = (92, 40, 158, 147, 186, 244, 220, 234, 294, 214)
SYNTHETIC = [(kind, seed) for kind in ("mixed", "wide", "edge", "rescue")
             for seed in (1, 7, 9)] + [("pulses", 1), ("pulses", -1)]


@contextmanager
def archive():
    # Only these five modules are imported, never a development or data runner.
    names = ("features", "policy", "selective", "controller", "protected_events")
    previous = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(ARCHIVE))
    try:
        modules = tuple(importlib.import_module(k) for k in names)
        for name, mod in zip(names, modules, strict=True):
            assert Path(mod.__file__).resolve() == ARCHIVE / (name + ".py")
        yield modules
    finally:
        sys.path.remove(str(ARCHIVE))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def training_row(index):
    split = ROOT / "results/source_split.json"
    train = json.loads(split.read_text("utf-8-sig"))["internal"]["train"]
    assert tuple(train[:10]) == TRAIN and index in TRAIN and len(set(TRAIN)) == 10
    # No read-ahead, whole-array load, memory map, traversal or other row reads.
    with MIXED.open("rb", buffering=0) as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert not fortran and shape == (300, 2000) and dtype == np.dtype("<f8")
        size = shape[1] * dtype.itemsize
        f.seek(f.tell() + index * size)
        return np.frombuffer(f.read(size), dtype=dtype, count=shape[1]).copy()


def synth(fs, seconds, seed, kind="mixed"):
    """Alternating polarities, varied widths, weak candidates and edge peaks."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * fs)) / fs
    x = (rng.normal(0, .65, t.size) + .55 * np.sin(2 * np.pi * 9.4 * t)
         + .3 * np.sin(2 * np.pi * 2.15 * t))
    centers = np.linspace(1.25, seconds - 1.25, round(seconds / 3.4))
    if kind == "edge":
        centers[0], centers[-1] = .15, seconds - .17
    for j, c in enumerate(centers):
        amp = (8., 7., 6., 8., 5., 7., 2.2, 1.9, -6.)[j % 9]
        width = (.050, .056, .064, .060, .060, .060)[j % 6]
        if kind == "wide":
            width = (.028, .11, .165, .065)[j % 4]
            amp *= (-1) ** j
        if kind == "rescue":
            width = .060
            amp = (4., 4., 4., 4., 4., 2., 2., -2., -2.)[j % 9]
        x += amp * np.exp(-.5 * ((t - c) / np.where(t < c, width, 1.25 * width)) ** 2)
    return x


def pulses(fs):
    """A joint test of leave-one-out support and a nonbinary rescue."""
    t = np.arange(fs * 30) / fs
    x = np.sin(2 * np.pi * 9 * t)
    for p in range(2, 30, 4):
        x *= np.minimum(1., np.abs(t - p) / .65)
    for p in range(2, 30, 4):
        x += (3.3 if p == 10 else 9.) * np.exp(-.5 * ((t - p) / .058) ** 2)
    return x


def single(fs, seconds):
    t = np.arange(fs * seconds) / fs
    return ((.2 + .8 * (abs(t - seconds / 2) > 2.1)) * np.sin(2 * np.pi * 9 * t)
            + 10 * np.exp(-.5 * ((t - seconds / 2) / .055) ** 2))


def mask(x, bounds):
    allowed = np.zeros(len(x), bool)
    for a, b in bounds:
        assert 0 <= a < b <= len(x)
        assert not allowed[a:b].any()
        allowed[a:b] = True
    return allowed


def check_support(x, y, d, base):
    allowed = mask(x, d["write_intervals"])
    parent = mask(x, base["write_intervals"])
    assert np.all(~allowed | parent) and np.isfinite(y).all()
    assert np.array_equal(x[~allowed], y[~allowed])
    assert x[~allowed].tobytes() == y[~allowed].tobytes()
    assert d["base_processed_count"] == len(base["events"]) == len(d["audit"])
    assert d["processed_count"] == len(d["events"]) == sum(
        r["control_gain"] > 0 for r in d["audit"])
    assert d["base_write_intervals"] == base["write_intervals"]
    if d["controller_bypassed"]:
        return
    assert d["write_intervals"] == [(e["start"] + 1, e["end"] - 1) for e in d["events"]]
    for e in d["events"]:
        assert 0 < e["control_gain"] <= 1 and 0 <= e["confidence_score"] <= 1
        assert e["control_action"] and e["rejection_reason"] is None
    for r in d["audit"]:
        a, b = r["start"] + 1, r["end"] - 1
        assert np.all(allowed[a:b] == (r["control_gain"] > 0))
        if r["control_gain"] == 0:
            assert r["rejection_reason"] and np.array_equal(x[a:b], y[a:b])


def compare_rows(expected, actual):
    delta = 0.
    for ref, row in zip(expected, actual, strict=True):
        for key, value in ref.items():
            if isinstance(value, str):
                assert row[key] == value
            else:
                err = abs(float(row[key]) - float(value))
                assert err < 1e-12, (key, err)
                delta = max(delta, err)
    return delta


class StandaloneCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        limits = threadpool_limits(limits=1)
        cls.addClassCleanup(limits.restore_original_limits)
        context = archive()
        cls.archive = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)

    def test_public_exports(self):
        self.assertEqual(tuple(self.archive[-1].GROUPS), ca.GROUPS)
        for name in ("confidence_adaptive_clean", "confidence_adaptive_variants",
                     "measure_event_features", "overlap_add_ca_clean", "streaming_ca_clean"):
            self.assertIs(getattr(cess_blr, name), getattr(cess_blr_ca, name))

    def test_synthetic_legacy_200_hz(self):
        for kind, seed in SYNTHETIC:
            with self.subTest(kind=kind, seed=seed):
                x = seed * pulses(200) if kind == "pulses" else synth(200, 30, seed, kind)
                self.check_legacy(x)

    @unittest.skipUnless(MIXED.is_file(), "optional Klados training archive unavailable")
    def test_klados_legacy_200_hz(self):
        for index in TRAIN:
            with self.subTest(index=index):
                self.check_legacy(training_row(index))

    def check_legacy(self, x):
        features, policy, selective, controller, protected = self.archive
        before = x.copy()
        baseline, diag = controller.controlled_clean(x, method="A0")
        expected = features.measure(x, diag)
        actual = ca.measure_event_features(x, diag)
        assert all(a.keys() == b.keys() for a, b in zip(expected, actual, strict=True))
        df = compare_rows(expected, actual)
        rows = ca.score_and_route(actual)
        dp = compare_rows([policy.assess(f) for f in expected], rows)
        v2 = selective.decide(expected)
        dp = max(dp, compare_rows(v2, rows))
        for r, row in zip(v2, rows, strict=True):
            assert protected.action(r) == (row["action"], row["guard_gain"])
        reference = protected.variants(x)
        outputs = ca.confidence_adaptive_variants(x)
        assert tuple(outputs) == ca.GROUPS
        assert outputs["CESS-BLR-CA"] is outputs["Guard"]
        assert np.array_equal(outputs["A0"][0], baseline)
        assert df == dp == 0.
        for key, (y, d) in outputs.items():
            ref, rd = reference[key]
            assert np.array_equal(y, ref) and y.tobytes() == ref.tobytes()
            assert d["write_intervals"] == rd["write_intervals"] and d["controller"] == key
            assert d["processed_count"] == rd["processed_count"]
            if "audit" in rd:
                assert compare_rows(rd["audit"], d["audit"]) < 1e-12
            for old, new in zip(rd["events"], d["events"], strict=True):
                assert all(old[k] == new[k] for k in old)
            direct, dd = ca.confidence_adaptive_clean(x, method="CESS-BLR-CA" if key == "Guard" else key)
            assert np.array_equal(direct, ref) and dd["audit"] == d["audit"]
            # NoP2 refits without rescues. Its support is checked against that frozen fit.
            check_support(x, y, d, rd if key == "NoP2" else diag)
        assert np.array_equal(x, before)

    def test_streaming(self):
        for fs in RATES:
            with self.subTest(fs=fs):
                x = synth(fs, 43, 7)
                y, times = cess_blr.streaming_ca_clean(x, fs)
                ref, steps = cess_blr.streaming_clean(x, fs, fn=ca.confidence_adaptive_clean)
                self.assertGreater(len(times), 1)
                self.assertEqual(len(times), len(steps))
                self.assertFalse(np.array_equal(x, y))
                np.testing.assert_array_equal(y, ref)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "input.npy", Path(tmp) / "output.npy"
            for fs in RATES:
                x = synth(fs, 43, 19)
                np.save(src, x)
                for method, ref in (
                    ("confidence-adaptive", ca.confidence_adaptive_clean(x, fs)[0]),
                    ("confidence-adaptive-ola", ca.confidence_adaptive_overlap_add(x, fs)),
                ):
                    with self.subTest(fs=fs, method=method):
                        subprocess.run([sys.executable, "-B", str(ROOT / "clean_signal.py"),
                                        str(src), str(dst), "--fs", str(fs), "--method", method],
                                       check=True, cwd=tmp)
                        self.assertEqual(np.load(dst).tobytes(), ref.tobytes())
                        self.assertEqual(np.load(src).tobytes(), x.tobytes())

    def test_equivariance(self):
        cases = [(s, k) for s in (10, 30)
                 for k in ("single", "triplet", "mixed", "wide", "edge")]
        cases.append((30, "pulses"))
        for fs in RATES:
            for duration, kind in cases:
                with self.subTest(fs=fs, duration=duration, kind=kind):
                    if kind == "single":
                        x = single(fs, duration)
                    elif kind == "triplet":
                        t = np.arange(duration * fs) / fs
                        z = t - duration / 2
                        x = (.2 + .8 * (abs(z) > 2.4)) * np.sin(2 * np.pi * 9 * t)
                        for center in (-1., 0., 1.):
                            x += 15. * np.exp(-.5 * ((z - center) / .055) ** 2)
                    elif kind == "pulses":
                        x = pulses(fs)
                    else:
                        x = synth(fs, duration, 1, kind)
                    y, d = ca.confidence_adaptive_clean(x, fs, strict_validated_fs=True)
                    assert d["processed_count"] > 0 and not np.array_equal(y, x)
                    if kind == "pulses":
                        rescued = [r for r in d["audit"] if r["pass2"]]
                        assert len(rescued) == 1 and .25 < rescued[0]["control_gain"] < .50
                    if kind == "single":
                        assert len(d["audit"]) == 1 and d["audit"][0]["refs"] == 0
                    if kind == "triplet":
                        assert len(d["audit"]) == 3 and all(e["votes"] == 2 for e in d["audit"])
                    if kind == "edge":
                        assert sum(r["edge"] for r in d["audit"]) >= 1
                    fields = ("start", "end", "peak", "pass2", "control_action", "decision", "status2")
                    for c in (.25, 3.7, -1.):
                        z, dz = ca.confidence_adaptive_clean(c * x, fs)
                        residual = float(np.max(abs(z - c * y)) / np.sqrt(np.mean((c * x) ** 2)))
                        assert residual < 1.e-10, (fs, duration, kind, c, residual)
                        assert d["write_intervals"] == dz["write_intervals"]
                        dq = dg = 0.
                        for a, b in zip(d["audit"], dz["audit"], strict=True):
                            assert all(a[k] == b[k] for k in fields)
                            assert b["sign"] == a["sign"] * np.sign(c)
                            dq = max(dq, abs(float(a["confidence_score"]) - float(b["confidence_score"])))
                            dg = max(dg, abs(float(a["control_gain"]) - float(b["control_gain"])))
                        # A non-dyadic factor can change the last few bits of the archived IIR
                        # and continuous ramp. Never round estimates to hide those differences.
                        if c != 3.7 or kind in ("single", "triplet"):
                            assert dq == dg == 0.
                        assert dq < 1.e-12 and dg < 1.e-12

    def test_support_all_policies(self):
        for fs in RATES:
            for kind in ["mixed", "edge", "wide", "rescue", "pulses"]:
                with self.subTest(fs=fs, kind=kind):
                    x = pulses(fs) if kind == "pulses" else synth(fs, 30, 7, kind)
                    outputs = ca.confidence_adaptive_variants(x, fs)
                    base, diag = ca.strict_local_clean(x, fs)
                    assert np.array_equal(outputs["A0"][0], base)
                    for key, (y, d) in outputs.items():
                        check_support(x, y, d, d if key == "NoP2" else diag)
                        if key == "NoP2":
                            assert all(e["source"] != "pass2" for e in d["events"])
                            continue
                        for r in d["audit"]:
                            sl = slice(r["start"] + 1, r["end"] - 1)
                            g = r["control_gain"]
                            expected = base[sl] if g == 1. else x[sl] + g * (base[sl] - x[sl])
                            assert np.array_equal(y[sl], expected)

    def test_short_and_constant(self):
        for fs in RATES:
            for seconds in [2, 3, 10, 30]:
                with self.subTest(fs=fs, seconds=seconds):
                    for x in (np.zeros(fs * seconds), np.full(fs * seconds, -3.125),
                              single(fs, seconds)):
                        y, d = ca.confidence_adaptive_clean(x, fs)
                        ref, base = ca.strict_local_clean(x, fs)
                        check_support(x, y, d, base)
                        assert d["controller_bypassed"] == (seconds <= 3)
                        if seconds <= 3:
                            assert np.array_equal(y, ref) and d["write_intervals"] == base["write_intervals"]
                            assert all(e["confidence_score"] is None for e in d["events"])
                        if np.ptp(x) == 0:
                            assert not d["events"] and not d["audit"] and np.array_equal(y, x)

    def test_no_events_and_tiny_blocks(self):
        for fs in RATES:
            with self.subTest(fs=fs):
                for n in (0, 1, 15, 16, 17, fs * 10, fs * 30):
                    x = np.sin(2 * np.pi * 9 * np.arange(n) / fs)
                    if n:
                        x[0] = -0.
                    y, d = ca.confidence_adaptive_clean(x, fs)
                    assert y.tobytes() == x.tobytes() and not d["audit"] and not d["write_intervals"]
                    assert d["controller_bypassed"] == (n <= 3 * fs)
                    assert ca.confidence_adaptive_overlap_add(x, fs).tobytes() == x.tobytes()
                x = synth(fs, 10, 1)[:3 * fs + 1]
                assert not ca.confidence_adaptive_clean(x, fs)[1]["controller_bypassed"]

    def test_overlap_add(self):
        for fs in RATES:
            for seconds in [90, 180]:
                with self.subTest(fs=fs, seconds=seconds):
                    # Independently reconstruct the positive-weight touched set, including
                    # zero taper endpoints and the last, partially filled window.
                    x = synth(fs, seconds, 19)
                    win, ov = 30 * fs, 4 * fs
                    touched = np.zeros(len(x), bool)
                    support = np.zeros(len(x), bool)
                    acc = np.zeros_like(x)
                    total = np.zeros_like(x)
                    ramp = .5 * (1 - np.cos(np.pi * np.arange(ov) / ov))
                    for i in range(0, len(x), win - ov):
                        j = min(i + win, len(x))
                        seg = x[i:j]
                        z, d = ca.confidence_adaptive_clean(seg, fs)
                        weights = np.ones_like(seg)
                        if i:
                            weights[:ov] = ramp
                        if j < len(x):
                            weights[-ov:] = ramp[::-1]
                        acc[i:j] += weights * z
                        total[i:j] += weights
                        touched[i:j] |= (weights > 0) & (z != seg)
                        support[i:j] |= mask(seg, d["base_write_intervals"])
                        if j == len(x):
                            break
                    y = ca.confidence_adaptive_overlap_add(x, fs)
                    assert np.isfinite(y).all() and touched.any() and (~touched).any()
                    assert np.all(~touched | support)
                    assert np.array_equal(y[touched], (acc / total)[touched])
                    assert x[~touched].tobytes() == y[~touched].tobytes()
                    no_events = np.sin(2 * np.pi * 9 * np.arange(x.size) / fs)
                    assert ca.confidence_adaptive_overlap_add(no_events, fs).tobytes() == no_events.tobytes()

    def test_nonoverlapping_absolute_indices(self):
        for fs in RATES:
            with self.subTest(fs=fs):
                x = np.concatenate([pulses(fs), synth(fs, 30, 7, "rescue"), single(fs, 2)])
                y, d = ca.blockwise_events_and_clean(x, fs)
                assert len(d["blocks"]) == 3 and d["blocks"][-1]["controller_bypassed"]
                assert d["base_processed_count"] == len(d["audit"])
                assert d["processed_count"] == len(d["events"])
                for i, block in enumerate(d["blocks"]):
                    a, b = block["start"], block["end"]
                    z, local = ca.confidence_adaptive_clean(x[a:b], fs)
                    assert np.array_equal(y[a:b], z)
                    for key in ("events", "audit", "skipped"):
                        subset = [r for r in d[key] if r["block_index"] == i]
                        for r, q in zip(subset, local[key], strict=True):
                            assert all(r[k] == q[k] + a for k in ("start", "end", "peak"))
                assert np.array_equal(y, ca.confidence_adaptive_overlap_add(x, fs, overlap_s=0))
                allowed = mask(x, d["write_intervals"])
                assert np.array_equal(x[~allowed], y[~allowed])

    def test_grid_and_units(self):
        for fs in [64, 128, 200, 250, 256, 512, 2048]:
            with self.subTest(fs=fs):
                grid, bank = ca._templates(fs)
                h = round(.30 * fs)
                assert np.array_equal(grid, np.arange(-h, h + 1))
                assert bank.shape == (20, 2 * h + 1)
                assert np.allclose(np.linalg.norm(bank, axis=1), 1., rtol=0., atol=1e-14)
                x = single(fs, 10)
                y, d = ca.confidence_adaptive_clean(x, fs)
                assert np.isfinite(y).all() and d["audit"]
                for r in d["audit"]:
                    assert r["duration"] == (r["end"] - r["start"]) * (1000. / fs)
                    assert np.isclose(r["width"] * fs / 1000, round(r["width"] * fs / 1000))
                if fs not in RATES:
                    with self.assertRaises(ValueError):
                        ca.confidence_adaptive_clean(x, fs, strict_validated_fs=True)

    def test_archived_non_dyadic_roundoff(self):
        archive = self.archive
        # Same rounded inputs, same discrepancies in the original implementation.
        protected = archive[-1]
        x = synth(200, 30, 1, "wide")
        for signal in (x, 3.7 * x):
            y, d = ca.confidence_adaptive_clean(signal)
            ref, rd = protected.clean(signal)
            assert np.array_equal(y, ref)
            assert [(e["score"], e["guard_gain"]) for e in rd["audit"]] == [
                (e["confidence_score"], e["control_gain"]) for e in d["audit"]]

    def test_guard_boundaries(self):
        archive = self.archive
        for rescue, q, route, action, expected in [
            (0, np.nextafter(.43, 0.), "keep", "review_low_seed", 0.),
            (0, .43, "keep", "partial_seed", .50),
            (0, .505, "keep", "partial_seed", .75),
            (0, .58, "polarity_conflict", "full_seed", 1.),
            (1, .65, "keep", "partial_rescue", .25),
            (1, .775, "keep", "partial_rescue", .375),
            (1, .90, "keep", "partial_rescue", .50),
            (1, 1., "keep", "partial_rescue", .50),
            (1, .96, "polarity_conflict", "review_polarity_conflict", 0.),
        ]:
            with self.subTest(rescue=rescue, q=q, route=route, action=action, expected=expected):
                r = dict(pass2=rescue, score=q, status2=route)
                reason, gain = ca._guard_action(r)
                assert (reason, gain) == archive[-1].action(r)
                assert reason == action and abs(gain - expected) < 1e-15

    def test_route_precedence_and_gains(self):
        archive = self.archive
        seed = dict(sign=1, pass2=0, z=32., loc=10., slope=0., noise=.9,
                    gauss=1., rise=1., fall=1., width=120., edge=0, votes=3, loo=1., refs=3)
        rescue = dict(seed, pass2=1, z=8., votes=2, loo=.88)
        low = dict(seed, loc=3., z=3., slope=1., noise=2., width=300.,
                   gauss=.5, rise=0., fall=0., edge=1)
        opposite = dict(seed, sign=-1)

        def check(pool, f, v1, v2, action):
            features = [*pool, f]
            rows = ca.score_and_route(features)
            assert compare_rows(archive[2].decide(features), rows) == 0.
            r = rows[-1]
            assert (r["decision"], r["status2"], r["action"]) == (v1, v2, action)
            assert (action, r["guard_gain"]) == archive[-1].action(r)
            return r["gains"]

        pair = [seed, seed]
        g = check(pair, rescue, "keep", "keep", "partial_rescue")
        assert g["Gain"] == g["Full"] == g["V2"] == .85 and g["NoP2"] == 0.
        assert check(pair, low, "low_seed_score", "low_seed_score", "review_low_seed") == dict(
            A0=1., NoP2=1., P2Only=1., Gate=0., Gain=.25, Full=0., V2Gate=0., V2=0., Guard=0.)
        check([seed], rescue, "keep", "few_reliable_seeds", "review_few_reliable_seeds")
        check([seed, dict(seed, edge=1)], rescue, "keep", "few_reliable_seeds", "review_few_reliable_seeds")
        check(pair, dict(rescue, z=np.nextafter(8., 0.)), "keep", "weak_evidence", "review_weak_evidence")
        check(pair, dict(rescue, votes=1), "weak_consensus", "low_agreement", "review_low_agreement")
        check(pair, dict(rescue, loo=.76), "keep", "low_agreement", "review_low_agreement")
        check(pair, dict(rescue, loo=np.nextafter(.76, 0.)), "weak_consensus",
              "low_agreement", "review_low_agreement")
        check(pair, dict(low, pass2=1, z=8.), "low_rescue_score", "weak_evidence", "review_weak_evidence")
        check([opposite] * 4 + [seed], rescue, "keep", "polarity_conflict", "review_polarity_conflict")
        g = check([opposite] * 2, seed, "keep", "polarity_conflict", "full_seed")
        assert g["Guard"] == 1. and g["V2Gate"] == g["V2"] == 0.

    def test_leave_one_out_and_edge_rule(self):
        for fs in RATES:
            with self.subTest(fs=fs):
                h = round(.30 * fs)
                n = 10 * fs
                t = np.arange(n)
                peaks = [h - 1, 2 * fs, 4 * fs, 6 * fs, 8 * fs, n - h]
                signs = [1, 1, 1, -1, 1, 1]
                x = np.zeros(n)
                events = []
                for i, (p, sign) in enumerate(zip(peaks, signs, strict=True)):
                    x += sign * np.exp(-.5 * ((t - p) / (.055 * fs)) ** 2)
                    events.append(dict(peak=p, start=p - 15, end=p + 16, peak_z=7., envelope_z=6.,
                                       similarity=.97, source="pass2" if i == 4 else "pass1"))
                rows = ca.measure_event_features(x, dict(events=events, sigma_bg_lf=.1), fs)
                assert [r["edge"] for r in rows] == [1, 0, 0, 0, 0, 1]
                assert [r["refs"] for r in rows] == [2, 1, 1, 0, 2, 2]
                assert [r["votes"] for r in rows] == [2, 1, 1, 0, 2, 2]
                assert rows[3]["loo"] == 0. and rows[4]["loo"] > .9999
                assert all(r["duration"] == 31 * (1000. / fs) for r in rows)
                # Cross-check each Gaussian in physical time, independently of _templates.
                _, bank = ca._templates(fs)
                ms = (np.arange(2 * h + 1) - h) * (1000. / fs)
                for k, row in enumerate(bank):
                    width = [30., 45., 60., 80., 105.][k // 4]
                    ratio = [.75, 1., 1.4, 1.8][k % 4]
                    pulse = np.exp(-.5 * (ms / width / np.where(ms < 0, 1., ratio)) ** 2)
                    pulse -= pulse.mean()
                    assert np.max(abs(row - pulse / np.linalg.norm(pulse))) < 1e-14

    def test_public_aliases_and_bad_inputs(self):
        x = single(200, 10)
        outputs = ca.confidence_adaptive_variants(x)
        for alias, key in ca._ALIASES.items():
            y, d = ca.confidence_adaptive_clean(x, method=alias)
            assert d["controller"] == key and np.array_equal(y, outputs[key][0])
        for bad in (np.inf, [np.nan], [np.inf], x[:, None], x + 1j, ["string"]):
            with self.assertRaises(ValueError):
                ca.confidence_adaptive_clean(bad)
        for fs in (63, 2049, np.nan, np.inf, -1):
            with self.assertRaises(ValueError):
                ca.confidence_adaptive_clean(x, fs)
        with self.assertRaises(ValueError):
            ca.confidence_adaptive_clean(x, method="unregistered")
        for win, overlap in ((1, 1), (0, 0), (30, -1)):
            with self.assertRaises(ValueError):
                ca.confidence_adaptive_overlap_add(x, window_s=win, overlap_s=overlap)
        with self.assertRaises(ValueError):
            ca.blockwise_events_and_clean(x, window_s=0)

    def test_extreme_float64_and_short_tails(self):
        for fs in RATES:
            with self.subTest(fs=fs):
                x = synth(fs, 10, 1)
                for block in (x * 1.e180, x * 1.e-180, np.full(len(x), np.finfo(float).max)):
                    y, d = ca.confidence_adaptive_clean(block, fs)
                    allowed = mask(block, d["write_intervals"])
                    assert np.isfinite(y).all() and block[~allowed].tobytes() == y[~allowed].tobytes()
                    assert np.array_equal(y, ca.confidence_adaptive_variants(block, fs)["Guard"][0])
                    assert np.isfinite(ca.confidence_adaptive_overlap_add(np.tile(block, 4), fs)).all()
                x = np.r_[pulses(fs), np.arange(7)]
                y, d = ca.blockwise_events_and_clean(x, fs)
                assert np.array_equal(y[-7:], x[-7:]) and d["blocks"][-1]["controller_bypassed"]


if __name__ == "__main__":
    unittest.main()
