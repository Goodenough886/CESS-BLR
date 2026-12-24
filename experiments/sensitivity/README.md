# Sensitivity analyses

Available tables:

- Score thresholds and match rate: `results/confidence_assessment_20261223/`
  (`threshold_metrics.csv`, `reliability_bins.csv`).
- Event-count and scale sensitivity: `experiments/ablation/target_ablation/out/`
  (`by_count.csv`) and `results/target_ablation_20261219/`.
- Second-pass sensitivity: `results/event_reliability_20261219/out/`
  (`video_results.csv`, `by_pass.csv`).
- Boundary and perturbation sensitivity:
  `results/matched_attenuation/at_probe.csv`, `at_boundary.csv`.
- Streaming sensitivity: `results/runtime/streaming_at_summary.csv`.

These are retrospective analyses; no parameter was re-selected on the
validation split for the final tables.
