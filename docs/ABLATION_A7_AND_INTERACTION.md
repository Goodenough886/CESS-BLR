# Ablation naming: A0–A9, C variants, D1 and the interaction contrast

Source of names and definitions: `experiments/ablation/target_ablation/`
(archived from the 2026-12-19 TargetAblation study); see its `README.md`,
`PLAN.md` and `Ablation_S19_S22.md`. There is no code, file or table named
"Further setting" anywhere in the project; that label was not used.

## Definitions (v1.2.0 core, `strict_local_clean`)

| ID | Change |
| --- | --- |
| A0 | Frozen full model = `strict_local_clean` (reference). |
| A1 | Remove the shared template and its derivative; keep the normalised current waveform column. |
| A2 | Include the current event in the median template (no leave-one-out). |
| A3 | Set the flank background prediction to zero. |
| A4 | Combine A1 and A3. |
| A5 | Remove the fit and projection band limits (keep detection and the energy check). |
| A6 | Remove the local-noise gain (`local_noise_scale = 0`). |
| A7 | Set the acceptance guard to off (`guard = False`): allow event acceptance without the band-limited energy-reduction test. |
| A8 | Use the existing `+Slow` unbounded slow-subtraction variant. |
| A9 | Disable the second detection pass and rerun the subsequent steps. |
| C1 | Single-event template plus local derivative (exploratory). |
| C2 | Cross-event template off with the fallback strategy changed (exploratory). |
| C8 | Keep the `+Slow` result inside the A0 support and restore the input outside it. |
| D1 | Post-hoc single background-scale update (exploratory, not in the main family). |
| interaction | Template x flank interaction: A0 − A1 − A3 + A4. |

## A7 result

In the 65-pair / 24-donor design (`results/target_ablation_20261219/tests.csv`)
A7 has `delta = 0.0` for whole-record RRMSE, central 0.5–8 Hz RMSE and
off-window RMS change, with 24/24 exact zeros (`same = 24`). The guard did not
reject any event in these inputs, so this ablation has no observed effect and
cannot support a claim about the guard's necessity. This is an inactive
(vacuous) configuration in this design, not a duplicate algorithm and not a
result to hide; it is reported here and in the supplement.

The full A0–A9 results (means and paired contrasts) are in
`results/target_ablation_20261219/pair_means.csv` and `tests.csv`, reproduced
in `Ablation_S19_S22.md`.

## Interaction result

- Whole-record RRMSE: delta −0.00020, Holm-adjusted p = 0.256.
- Central 0.5–8 Hz RMSE: delta +0.185 uV, Holm p = 1.000.
- Off-window RMS change: delta +0.002 uV, Holm p = 1.000.

So the interaction does not survive correction on any of the three endpoints.
The `delta` for the interaction is not a main effect of either factor.

## Why this matters for the confidence contribution

A7 is the only ablation of the energy guard; its zero effect shows that the
guard is not a de facto confidence gate in the tested conditions. The
event-level confidence score `Q` (2026-12-19 study) is a separate post-hoc
analysis and must not be equated with A7, the energy guard, or the second-pass
NCC rescue.
