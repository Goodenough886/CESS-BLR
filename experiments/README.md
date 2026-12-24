# Experiments index

This directory is the navigational layer for the evidence. The final algorithm
lives in `cess_blr/` and `cess_blr_at/`. Curated verified result tables are in
`results/`.

| Area | Directory |
| --- | --- |
| Event-level confidence assessment | `confidence_assessment/` |
| Controlled subtraction ablation A0–A9 | `ablation/` |
| Sensitivity analyses | `sensitivity/` |
| Matched-attenuation protocol | `matched_attenuation/` |
| External cohort validation | `external_validation/` |
| Downstream ERP validation | `downstream_erp/` |
| Runtime / streaming | `runtime/` |
| 300-epoch split audit | `data_split/` |

The multi-cohort evaluation harness used for the archived comparisons is not
part of this public release; the curated tables in `results/` are its verified
outputs. Each README states which files are present.
