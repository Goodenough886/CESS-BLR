# Results

Curated verified result tables for the three contributions.

| Directory | Content |
| --- | --- |
| `confidence_assessment_20261223/` | Event-level score distributions, ROC/AUROC, AUPRC, thresholds, reliability bins, component AUC, injection ROC, gain and calibration tables. Start with `SUMMARY.md`. |
| `event_reliability_20261219/` | Per-event outputs of the reliability study (video and injection design). Contains no raw waveforms. |
| `target_ablation_20261219/` | Targeted module ablation A0–A9 and the interaction contrast. |
| `matched_attenuation/` | Matched-attenuation primary, clean-control, protocol 1A, pulse-transfer and AT boundary tables. |
| `external_validation/` | Video/eye-tracker and stability tables. |
| `downstream_erp/` | Disjoint Task-P3 endpoint tables. |
| `runtime/` | Runtime, streaming and environment records. |
| `source_split.json`, `source_split_audit/` | 300-epoch split and overlap audit. |

`source_split.json` records the epoch partition; its local path and file-hash
provenance fields are not included in this public release.
