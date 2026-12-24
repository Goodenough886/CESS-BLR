# Runtime and streaming

Curated result and environment records:

- `results/runtime/runtime_env.json`
- `results/runtime/runtime_summary.csv` (offline block timing)
- `results/runtime/at_timing.csv` (interleaved core/AT timing)
- `results/runtime/interleaved_timing_30s.csv`
- `results/runtime/streaming_summary.csv`,
  `results/runtime/streaming_at_summary.csv`

Read `docs/RUNTIME_AND_LATENCY.md` before quoting a number: the 100-call pinned
core run (20.86 ms) and the 105-call interleaved run (core 22.27 ms, AT
23.91 ms) use different protocols. Streaming latency is not the per-block
compute time.
