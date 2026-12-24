# Matched-attenuation fidelity evaluation

Protocol: `y_g(u) = u + g [F(u) - u]`, `0 <= g <= 1`; net artifact-projection
attenuation `q(g) = <a - [y_g(x) - y_g(s)], a> / <a, a> = g q(1)`; one gain per
method to a group-mean target of 80%; 150 calibration pairs for 150 validation
pairs; natural FP1 uses a 50% median peak-to-peak target.

Implementation: `cess_blr/equal_attenuation.py` (`scale_cleaner_output`,
`net_projection_attenuation`, `calibrate_equal_attenuation_gain`,
`cross_calibrate_equal_attenuation`, `natural_peak_attenuation_curve`,
`calibrate_natural_peak_gain`). Tests:
`tests/test_standalone_equal_attenuation.py`.

Curated result tables under `results/matched_attenuation/`:

- `primary_80.csv` — primary 80% comparison (core vs classical comparators
  included in this release).
- `tcn_matched.csv` — TCN-matched summary (`Semi` / `ERP` settings).
- `controls_classical.csv`, `controls_tcn.csv` — clean controls.
- `at_trials.csv` — AT/core trial means (tags base/edge/tail and datasets).
- `at_boundary.csv`, `at_controls.csv`, `at_probe.csv` — boundary, controls
  and perturbation summaries.
- `protocol_1A.csv`, `pulse_transfer.csv` — whole-record error tables.

The gain requires clean references and is used for evaluation only; native
deployment uses `g = 1`. The comparison is retrospective; the 150 calibration
and 150 validation pairs come from the same 300-epoch pool described in
`docs/DATA_SPLIT_AUDIT.md`.
