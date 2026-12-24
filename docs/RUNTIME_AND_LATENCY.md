# Runtime, hardware and latency

## 1. Platform recorded by the timing run

`results/runtime/runtime_env.json` (UTC 2026-12-14T17:12:35):

- CPU: Intel Core i9-14900HX, process affinity pinned to core 2.
- BLAS/OpenMP: MKL 2025.0, `num_threads = 1`; OpenMP `num_threads = 1`.
- Python 3.14.6 (Anaconda), NumPy 2.4.6, SciPy 1.18.0, PyWavelets 1.8.0.
- No GPU device or CUDA call appears in the timing code. The TCN comparator is
  the NumPy implementation in `cess_blr/tcn_numpy.py`, not a PyTorch model, and
  runs on CPU. The author's GPU (RTX 4060 Laptop, 8 GB) was not used for these
  timings.

The author-reported hardware also includes 16 GB DDR5-5600. RAM size and the
GPU model are not recorded in `runtime_env.json`; they come from the author's
hardware description, not from the timing script.

## 2. Offline block timing

`results/runtime/runtime_summary.csv` (filtered to the comparisons in this
release): 20 segments x 5 repeats = 100 calls per method, single thread,
`time.perf_counter_ns()` around the complete cleaner call, no file I/O.
Protocols: 10 s at 200 Hz and 30 s at 256 Hz.

- CESS-BLR (Final), 30 s @ 256 Hz: mean 20.86 ms, median 20.66 ms, p95 24.49 ms.
- CESS-BLR (Final), 10 s @ 200 Hz: mean 11.60 ms.
- 30 s @ 256 Hz means: TCN S1 123.06 ms (2-s windows) / 136.38 ms (10-s
  windows); MCA 218.02 ms; VME-DWT MATLAB 755.31 ms; FBSE-EWT-LPATV 838.05 ms.

The interleaved A0 / AT run (`results/runtime/at_timing.csv`, 480 calls over
several sampling rates and lengths) gives, for 30 s @ 256 Hz (fs = 256,
n = 7680, 35 inputs x 3 repeats = 105 calls):

- CESS-BLR core (`base`): mean 22.27 ms, median 22.87 ms.
- adaptive-boundary variant (`edge`): mean 23.41 ms.
- final AT variant (`tail`): mean 23.91 ms, median 24.87 ms.

`results/runtime/interleaved_timing_30s.csv` (105 rows) contains the same core
(22.2655 ms) and AT (23.9098 ms) columns. These are **offline per-block compute
times**, not device-to-display latency. The 100-call and 105-call protocols are
different and should not be combined. For reference, 30 s / 20.86 ms = 1,438x
for the core and 30 s / 23.91 ms = 1,255x for the AT.

## 3. Causal streaming protocol

`results/runtime/streaming_at_summary.csv` processes 30-s buffers with
raised-cosine overlap-add and commits a matured hop behind a lookahead guard:

- `streaming_clean` / `streaming_at_clean` take `buffer_s=30`, `hop_s` (1, 2 or
  5 s in the benchmark) and `lookahead_s` (1.5 or 2 s).
- Per-hop compute latency (`step_median_ms`) is about 21.6 ms for the AT
  cleaner on the ERP CORE 180-s recordings; the per-step median is stable for
  hop = 2 s and 5 s.
- The algorithmic delay for a sample is at least `lookahead_s` plus the wait
  for the next hop (and one full 30-s buffer at start-up). For hop=2 s and
  lookahead=2 s this is up to about 4 s in steady state, after the 30-s initial
  fill. It is not equal to the 20.9 ms per-block compute time.
- The streaming output differs from the offline overlap-add output (NRMSE about
  24.4–26.1% on ERP CORE and 8.5–9.0% on the semi-simulated 100-s records,
  depending on hop/lookahead). Report the streaming error separately.

## 4. Source files

- `results/runtime/runtime_env.json`
- `results/runtime/runtime_summary.csv`
- `results/runtime/at_timing.csv`, `results/runtime/interleaved_timing_30s.csv`
- `results/runtime/streaming_summary.csv`,
  `results/runtime/streaming_at_summary.csv`
- `cess_blr/strict_local.py` (`streaming_clean`, `CausalSlidingBufferCleaner`),
  `cess_blr_at/` (`streaming_at_clean`, `CausalSlidingBufferATCleaner`)
