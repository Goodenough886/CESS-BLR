"""Finalized Strict-Local-Support CESS-BLR estimator and sliding-window streaming processor."""
import numpy as np
from scipy.signal.windows import hann

from .optimized import optimized_clean
from .refine import intervals, revise


def strict_local_profile():
    """Locked within-support refinement profile (no off-event slow-drift stripping)."""
    return dict(
        spectral=dict(weight=0.9, min_hz=6.0),
        inner=dict(hz=5.0, gain=0.5, confidence=3.0),
        brief=dict(threshold=4.0, z_min=2.2, contrast=4.25, smooth=True, strong=0.45, half_width=0.025),
    )


def unbounded_slow_ablation_profile():
    """Negative-control ablation profile (CESS14 / v22 with unbounded off-event slow stripping)."""
    return dict(
        **strict_local_profile(),
        extended=dict(ceil=5.5, min_z=3.0, rho_min=0.3, rel=0.8, gain=0.7, smooth=True),
    )


def apply_profile(x, fs, first, profile):
    raw = np.asarray(x)
    z = raw.astype(float, copy=False)
    y, d = first
    if np.ptp(z) == 0:
        return y, dict(d, write_intervals=[], refinement={}, initial_processed_count=0)
    y, aux = revise(z, y.astype(float, copy=False), d, float(fs), profile)
    if not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite revision output")
    initial = d["processed_count"]
    diag = dict(d, initial_processed_count=initial, refinement=aux)
    if aux["brief"].get("veto"):
        diag.update(events=[], processed_count=0, template_active=False)
    allowed = np.zeros(len(raw), dtype=bool)
    for e in diag["events"]:
        allowed[e["start"] + 1:e["end"] - 1] = True
    for a, b in aux["brief"]["bounds"] + aux["slow"]["bounds"]:
        allowed[a:b] = True
    diag["write_intervals"] = intervals(allowed)
    if allowed[0] or allowed[-1] or np.any(y[~allowed] != z[~allowed]):
        raise RuntimeError("Unexpected correction outside support")
    out = raw.copy() if raw.dtype.kind == "f" else z.copy()
    out[allowed] = y[allowed]
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite output after casting")
    return out, diag


def strict_local_clean(x, fs=200.0, *, strict_validated_fs=False):
    """Finalized CESS-BLR estimator enforcing strict local event support.

    For every multi-second block (>3 s), modifications occur strictly inside
    detected blink intervals (e['start']+1 : e['end']-1), leaving all outside
    samples bitwise identical to the input.
    """
    first = optimized_clean(x, fs, strict_validated_fs=strict_validated_fs)
    return apply_profile(x, fs, first, strict_local_profile())


def overlap_add_clean(x, fs=200.0, *, window_s=30.0, overlap_s=4.0, fn=None):
    """Offline overlap-add block processing for long multi-minute recordings."""
    raw = np.asarray(x)
    if raw.ndim != 1 or len(raw) < 16 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected one finite real 1-D vector")
    z = raw.astype(float, copy=False)
    cleaner = strict_local_clean if fn is None else fn
    win = round(window_s * fs)
    ov = round(overlap_s * fs)
    if len(z) <= win:
        return cleaner(z, fs)[0]
    step = win - ov
    if step <= 0 or ov < 0 or win < 16:
        raise ValueError("Invalid window_s or overlap_s")
    acc = np.zeros_like(z, dtype=float)
    wsum = np.zeros_like(z, dtype=float)
    touched = np.zeros(len(z), dtype=bool)
    taper = np.ones(win, dtype=float)
    if ov > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(ov) / ov))
        if ov == 1:
            ramp[0] = .5
        taper[:ov] = ramp
        taper[-ov:] = ramp[::-1]
    start = 0
    while start < len(z):
        end = min(len(z), start + win)
        seg = z[start:end]
        y_seg = cleaner(seg, fs)[0] if len(seg) >= 16 else seg
        w = np.ones(len(seg), dtype=float)
        if ov > 0 and len(seg) == win:
            w = taper.copy()
            if start == 0:
                w[:ov] = 1.0
            if end == len(z):
                w[-ov:] = 1.0
        elif ov > 0:
            r = min(ov, len(seg))
            if start > 0:
                w[:r] = ramp[:r]
        acc[start:end] += w * y_seg
        wsum[start:end] += w
        touched[start:end] |= (w > 0) & (y_seg != seg)
        if end == len(z):
            break
        start += step
    out = acc / wsum
    # Comparing rounded weighted sums with wsum*z loses exact identity in overlaps.
    out[~touched] = z[~touched]
    return out


def streaming_clean(x, fs=200.0, *, buffer_s=30.0, hop_s=5.0, lookahead_s=2.0, fn=None):
    """Causal-buffered quasi-real-time sliding-window processor with fixed lookahead latency.

    At each hop of `hop_s` seconds, processes the trailing `buffer_s` buffer and commits
    the newly matured `hop_s` segment situated `lookahead_s` behind the buffer's leading edge
    (avoiding boundary truncation of in-flight blinks at the live edge).
    Returns (cleaned_signal, step_latencies_ms).
    """
    import time
    raw = np.asarray(x, dtype=float)
    if raw.ndim != 1 or len(raw) < 16 or not np.isfinite(raw).all():
        raise ValueError("Expected one finite real 1-D vector")
    cleaner = strict_local_clean if fn is None else fn
    buf = round(buffer_s * fs)
    hop = round(hop_s * fs)
    guard = round(lookahead_s * fs)
    if buf <= hop + guard or hop <= 0 or guard < 0:
        raise ValueError("Require buffer_s > hop_s + lookahead_s")
    if len(raw) <= buf:
        t0 = time.perf_counter_ns()
        y = cleaner(raw, fs)[0]
        return y, [1e-6 * (time.perf_counter_ns() - t0)]

    out = raw.copy()
    latencies_ms = []
    committed = 0
    cursor = buf
    while committed < len(raw):
        end = min(len(raw), cursor)
        start = max(0, end - buf)
        t0 = time.perf_counter_ns()
        y_buf = cleaner(raw[start:end], fs)[0]
        latencies_ms.append(1e-6 * (time.perf_counter_ns() - t0))
        commit_end = len(raw) if end == len(raw) else min(len(raw), end - guard)
        if commit_end > committed:
            rel_a = committed - start
            rel_b = commit_end - start
            out[committed:commit_end] = y_buf[rel_a:rel_b]
            committed = commit_end
        if end == len(raw) and committed == len(raw):
            break
        cursor += hop
    return out, latencies_ms


class CausalSlidingBufferCleaner:
    """Stateful chunk-by-chunk causal sliding-buffer cleaner (Eq. 16).

    Processes arbitrary-length incoming sensor chunks using a trailing `buffer_s`
    context window, `hop_s` step stride, and `lookahead_s` right-edge guard.
    Concatenating all `.push(chunk)` outputs followed by `.flush()` reproduces
    `streaming_clean(x, fs, ...)` sample-for-sample.
    """

    def __init__(
        self,
        fs: float = 200.0,
        *,
        buffer_s: float = 30.0,
        hop_s: float = 5.0,
        lookahead_s: float = 2.0,
        fn=None,
    ):
        self.fs = float(fs)
        self.cleaner = strict_local_clean if fn is None else fn
        self.buf = round(buffer_s * self.fs)
        self.hop = round(hop_s * self.fs)
        self.guard = round(lookahead_s * self.fs)
        if self.buf <= self.hop + self.guard or self.hop <= 0 or self.guard < 0:
            raise ValueError("Require buffer_s > hop_s + lookahead_s")
        self.reset()

    def reset(self) -> None:
        self._tail = np.empty(0, dtype=float)
        self._tail_offset = 0
        self._received = 0
        self._committed = 0
        self._cursor = self.buf
        self._closed = False
        self.step_latencies_ms: list[float] = []

    def _drop_expired_history(self) -> None:
        # If flush() occurs before `_cursor` is reached, `end = total_len >= _cursor - hop`,
        # so `start = max(0, end - buf) >= _cursor - hop - buf`.
        keep_from = max(0, min(self._committed, self._cursor - self.hop - self.buf))
        drop = keep_from - self._tail_offset
        if drop > 0:
            self._tail = self._tail[drop:].copy()
            self._tail_offset = keep_from

    def push(self, chunk: np.ndarray) -> np.ndarray:
        """Append a 1-D finite sample chunk and emit any newly matured output slice."""
        if self._closed:
            raise RuntimeError("Stream already flushed; call reset() before pushing new chunks")
        arr = np.asarray(chunk, dtype=float)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            raise ValueError("Expected finite real 1-D chunk")
        if arr.size == 0:
            return np.empty(0, dtype=float)

        import time
        self._tail = np.concatenate([self._tail, arr])
        self._received += int(arr.size)
        emitted = []

        # Trigger step `cursor` strictly when `received > cursor` so exact-boundary
        # stream endings (`total_len == cursor`) match `streaming_clean` bitwise.
        while self._received > self._cursor:
            end = self._cursor
            start = max(0, end - self.buf)
            seg = self._tail[start - self._tail_offset : end - self._tail_offset]
            t0 = time.perf_counter_ns()
            y_buf = self.cleaner(seg, self.fs)[0]
            self.step_latencies_ms.append(1e-6 * (time.perf_counter_ns() - t0))
            commit_end = end - self.guard
            if commit_end > self._committed:
                rel_a = self._committed - start
                rel_b = commit_end - start
                emitted.append(y_buf[rel_a:rel_b].copy())
                self._committed = commit_end
            self._cursor += self.hop
            self._drop_expired_history()

        return np.concatenate(emitted) if emitted else np.empty(0, dtype=float)

    def flush(self) -> np.ndarray:
        """Flush all remaining buffered samples at end of recording."""
        if self._closed:
            return np.empty(0, dtype=float)
        self._closed = True
        total_len = self._received
        if total_len == 0:
            return np.empty(0, dtype=float)
        if total_len < 16:
            raise ValueError("Expected at least 16 total samples before flush()")

        import time
        if total_len <= self.buf:
            t0 = time.perf_counter_ns()
            y = self.cleaner(self._tail[:total_len], self.fs)[0]
            self.step_latencies_ms.append(1e-6 * (time.perf_counter_ns() - t0))
            self._committed = total_len
            return y.copy()

        emitted = []
        while self._committed < total_len:
            end = min(total_len, self._cursor)
            start = max(0, end - self.buf)
            seg = self._tail[start - self._tail_offset : end - self._tail_offset]
            t0 = time.perf_counter_ns()
            y_buf = self.cleaner(seg, self.fs)[0]
            self.step_latencies_ms.append(1e-6 * (time.perf_counter_ns() - t0))
            commit_end = total_len if end == total_len else min(total_len, end - self.guard)
            if commit_end > self._committed:
                rel_a = self._committed - start
                rel_b = commit_end - start
                emitted.append(y_buf[rel_a:rel_b].copy())
                self._committed = commit_end
            if end == total_len and self._committed == total_len:
                break
            self._cursor += self.hop
            self._drop_expired_history()

        return np.concatenate(emitted) if emitted else np.empty(0, dtype=float)
