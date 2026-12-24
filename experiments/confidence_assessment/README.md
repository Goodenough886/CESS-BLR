# Event-level confidence assessment

The event-level score `Q` is a post-estimation ranking score computed from the
frozen estimator's event diagnostics (peak amplitude and local scale,
baseline stability, half-height width, shape agreement and leave-one-out
consensus). It is **not** computed or used inside `strict_local_clean` or
`strict_local_at_clean`. The score is not a calibrated probability.

## Code

- `event_reliability/features.py` — event features.
- `event_reliability/policy.py` — score `Q`, fixed coefficients and V1 policy.
- `event_reliability/selective.py`, `protected_events.py` — exploratory
  controller variants (not the deployed estimator).
- `run_confidence_assessment.py` — new ROC/AUROC, AUPRC, threshold, reliability
  bin, component, injection, gain and calibration tables.
- `summarize_confidence.py` — renders `SUMMARY.md`.
- `verify_event_reliability.py` — recomputes and compares the 24 archived
  event-reliability tables.
- `make_confidence_figure.py` — generates `figures/Confidence_Assessment.{png,pdf}`.

## Results

- `results/event_reliability_20261219/out/` — per-event video and injection
  tables from the reliability study.
- `results/confidence_assessment_20261223/` — new statistical analysis; start
  with `SUMMARY.md`.

## Reproduction

```bash
python -B -X utf8 experiments/confidence_assessment/run_confidence_assessment.py
python -B -X utf8 experiments/confidence_assessment/summarize_confidence.py
python -B -X utf8 experiments/confidence_assessment/verify_event_reliability.py
```

The score is a ranking score: `matched` / `unmatched` are annotation labels,
and an unmatched candidate is not automatically a false positive. The
exploratory controllers were not prospectively validated.
