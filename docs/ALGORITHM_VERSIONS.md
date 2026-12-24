# Implementation and evidence notes

This note records which code produced which evidence in this public release.

## 1. Final implementation (version 1.2.0)

| Item | Value |
| --- | --- |
| Core estimator | `cess_blr.strict_local_clean` |
| Adaptive write boundary | `cess_blr_at.strict_local_at_clean` (= `cess_blr_at.clean`) |
| Long-record offline | `cess_blr.overlap_add_clean` / `cess_blr.overlap_add_at_clean` |
| Causal streaming | `cess_blr.streaming_clean`, `CausalSlidingBufferCleaner`; AT variants in `cess_blr_at` |
| Configuration | `cess_blr.optimized.optimized_config(fs)` + `cess_blr.strict_local.strict_local_profile()`; frozen copies in `configs/` |
| CLI | `clean_signal.py --method strict-local | strict-local-at | overlap-add | overlap-add-at | streaming | streaming-at` |

At 200 and 256 Hz the optimized configuration is `fixed_level=3`. For other
rates (>= 64 Hz) the decomposition depth is set near 12–16 Hz; the benchmark
protocol was validated only at 200 and 256 Hz.

### Labels used in result tables

- `CESS-BLR (Final)` = `strict_local_clean` with the optimized configuration.
- `CESS-BLR (CESS13)` = the selected intermediate profile before the final
  strict-local refinement.
- `CESS-BLR (CESS12)` = the initial profile (zero values of all revision
  options reproduce it, see `cess_blr/config.py`).
- `CESS-BLR (w/ Unbounded Slow)` = negative-control `+Slow` ablation
  (`unbounded_slow_ablation_profile`), not a proposed method.
- `CESS-BLR-AT` = the adaptive half-height write boundary.

## 2. Retained evidence

| Location | Content |
| --- | --- |
| `experiments/confidence_assessment/` | Event-level reliability code (2026-12-19 study) and the new re-analysis. |
| `results/event_reliability_20261219/` | Per-event outputs of the reliability study. |
| `results/confidence_assessment_20261223/` | ROC/AUROC, AUPRC, thresholds, score bins, component AUC, calibration and gain tables. |
| `experiments/ablation/target_ablation/` | Targeted ablation A0–A9 with its bottom tables. |
| `results/target_ablation_20261219/` | Ablation summaries and paired contrasts. |
| `experiments/data_split/` | 300-epoch split/overlap audit. |
| `results/source_split.json`, `results/source_split_audit/` | Frozen partition, membership, overlap pairs and summary. |
| `results/matched_attenuation/`, `results/external_validation/`, `results/downstream_erp/`, `results/runtime/` | Curated verified tables for the evaluation layers. |

## 3. Confidence evidence and the estimator

The 2026-12-19 reliability study used a package snapshot dated 2026-12-18. Its
detector/estimator core is byte-identical to version 1.2.0 (SHA-256 checked);
`strict_local_clean`, `apply_profile` and `strict_local_profile` are unchanged.
Therefore the per-event score tables apply to the same events that the final
estimator produces.

The score `Q` is **not** computed or used by `strict_local_clean` or
`strict_local_at_clean`. It is a post-estimation assessment instrument. The
controller variants that consume it (`Gate`, `Gain`, `Full`, `V2`, `V2Gate`,
`Guard`) are exploratory and are not part of the submitted algorithm.

## 4. Exploratory modules

`cess_blr/adaptive.py`, `cess_blr/protected.py`, `cess_blr/rebound.py` and the
`cess_blr/core_*.py` candidate strategies are retained as exploratory CESS
variants. They are not part of the submitted estimator. The submitted entry
points are `strict_local_clean` and `strict_local_at_clean`.
