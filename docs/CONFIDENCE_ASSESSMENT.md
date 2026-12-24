# Event-level confidence assessment: mechanism and verified evidence

Status: **post-estimation analysis**. The score described here is computed from
the diagnostics of the frozen v1.2.0 estimator
(`cess_blr.strict_local_clean`). It is not computed inside, and not used by,
`strict_local_clean` or `strict_local_at_clean`.

Source of the archived evidence: the 2026-12-19 event-reliability study
(`experiments/confidence_assessment/event_reliability/`,
`results/event_reliability_20261219/`). New re-analysis:
`results/confidence_assessment_20261223/` (ROC/AUROC, AUPRC, thresholds, score
bins, ablation, calibration). The detector/estimator core of the 2026-12-19
snapshot is byte-identical to v1.2.0 (see `docs/ALGORITHM_VERSIONS.md`).

All numbers below were produced by `run_confidence_assessment.py` from the
archived per-event tables; no raw signal was re-run.

---

## 1. Event features

For a 30-s, 200-Hz block `x` the study uses the final event list
`d["events"]` returned by `strict_local_clean`.

- `z = B12(x) - median(B12(x))`, where `B12` is the zero-phase 4th-order
  Butterworth low-pass at 12 Hz.
- Background scale `sigma` = `d["sigma_bg_lf"]` (fallback MAD).
- Around each peak `p` (samples `T = -60 ... +60`, i.e. +/-300 ms):
  `s = sign(z[p])`, `u = s * z[T+p]`, `w = u - line(l, r)` where `l` and `r`
  are the medians of the first/last 16 samples. `mag = w[60]`.
- `lw`, `rw`: number of samples from the peak until the half-height on the
  left/right. `width = 5 * (lw + rw - 1)` ms (5 ms per sample at 200 Hz).
- Local background: +/-400 samples (+/-2 s) around `p`, excluding +/-60 samples
  around every event peak. `sd = clip(MAD(bg) / 0.67449, 0.70 sigma, 3 sigma)`.
- `bar = mag / sigma`, `loc = mag / sd`, `slope = |l - r| / mag`,
  `noise = sd / sigma`, `neg = max(0, -min(w)/mag)`,
  `hf = std(x[T+p] - s*u) / mag`.
- `gauss`: maximum correlation of `unit(w)` with a 20-template Gaussian bank
  (widths 6/9/12/16/21 samples; rise ratios 0.75/1/1.4/1.8).
- `rise`, `fall`: squared linearity of the rising/falling edge after the
  `0.12 * w_peak` crossing (5-sample minimum).
- `refs`: number of other first-pass, same-polarity, non-edge events.
- `loo`: correlation of `unit(w)` with the unit median waveform of those other
  events (leave-one-out).
- `votes`: number of the other events whose correlation with `unit(w)` is at
  least 0.80.
- `edge`: peak within 60 samples of the block boundary.

These quantities are in `audit_video.csv` / `audit_inject.csv` columns
`z, env, swt, edge, sign, loc, bar, slope, noise, neg, gauss, rise, fall,
width, duration, hf, refs, loo, votes`.

## 2. Score

With `ramp(x, l, h) = clip((x - l) / (h - l), 0, 1)`:

```
a   = 0.60 * ramp(loc, 3, 8)      + 0.40 * ramp(z, 3, 8)
b   = 0.60 * (1 - ramp(slope, .12, .60))
    + 0.40 * (1 - ramp(noise, 1.0, 1.8))
w   = ramp(width, 45, 85) * (1 - ramp(width, 185, 270))
m   = 0.60 * ramp(gauss, .81, .98)
    + 0.40 * ramp(sqrt(rise * fall), .65, .97)
t   = ramp(loo, .68, .94) if refs else 0.5
agr = 0.60 * t + 0.40 * min(1, votes / 3) if refs else 0.5
Q   = 0.30*a + 0.20*b + 0.15*w + 0.20*m + 0.15*agr
if edge: Q = 0.70 * Q
```

The five components are named `amplitude` (a), `baseline` (b), `temporal`
(w), `shape_score` (m) and `consensus` (agr) in the archived tables. The
coefficients are fixed; no population weights are fitted. `Q` is a **ranking
score** in [0, 1], not a posterior probability.

## 3. Pass-1 and pass-2 handling

Both detection passes are scored with the same formula. The V1 policy applies:

- pass 1: accepted if `Q >= 0.43`; otherwise `low_seed_score`.
- pass 2: rejected as `weak_consensus` if `votes < 2` or `loo < 0.76`;
  otherwise rejected as `low_rescue_score` if `Q < 0.58`.
- gain if kept: `g = 0.25 + 0.75 * ramp(Q, 0.43, 0.80)`, capped at 0.85 for
  pass 2.

The V2 exploratory policy (`selective.py`) adds a polarity-conflict rejection,
requires two same-polarity high-score first-pass references, stricter pass-2
support (`votes >= 2`, `loo >= 0.88`, relative height >= 0.25, `Q >= 0.65`) and
a `0.25 + 0.75 * ramp(Q, 0.43, 0.68)` gain.

The `Guard` variant (`protected_events.py`, the most recent exploratory
operating point) uses:
pass 1 `Q < 0.43` -> deferred; full correction at `Q >= 0.58`; partial
`0.50 + 0.50 * ramp(Q, 0.43, 0.58)` in between.
pass 2 maps to `0.25 + 0.25 * ramp(Q, 0.65, 0.90)` and keeps the V2 support
rules. All controllers scale the already computed A0 correction on the A0
write support: `y = x + g * (A0(x) - x)`.

## 4. Score vs acceptance vs calibrated probability

- **Score**: the fixed weighted sum `Q` above. It is not used by the submitted
  estimator.
- **Acceptance** of the submitted estimator is a separate set of rules: energy
  and amplitude thresholds (Gaussian extreme-value and 16 phase-randomised
  surrogates), `|peak| >= 4.5 sigma`, `envelope >= 3 sigma`, duration
  0.18–1.50 s, second-pass `|NCC| >= 0.80` and amplitude `>= 3 sigma`,
  `|r| >= 0.85` reference screening, and the band-limited energy guard
  `2 d^T C > C^T C`. None of these uses `Q`.
- **Calibrated probability**: no probability model is fitted for deployment.
  The score-to-match-rate diagnostic is leave-one-subject-out binned
  (`out/calibration.csv`); raw-score Brier/ECE are in
  `raw_score_calibration.csv`. They show that `Q` is not calibrated.
- In the final code, `confidence_ramp` defaults to `False` (fallback path
  only), and the argument `confidence=3.0` of `refine.inner` is a Wiener-type
  sigma multiplier, not a probability. The `adaptive.py` per-sample `trust`
  belongs to an exploratory, non-submitted module.

## 5. Evidence from the video-labelled cohort

Labels: one-to-one Hungarian matching of candidate peaks to video
annotations within +/-100 ms (20 samples at 200 Hz). "Unmatched" means no
annotation within tolerance; it is not asserted to be a physiological false
positive because annotations can be incomplete.

Score distributions (all candidates):

| channel | cohort | label | n | mean | sd | p05 | median | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Natural | matched | 1266 | 0.951 | 0.072 | 0.793 | 0.977 | 1.000 |
| 1 | Natural | unmatched | 130 | 0.635 | 0.186 | 0.312 | 0.635 | 0.924 |
| 1 | Guided | matched | 398 | 0.873 | 0.156 | 0.572 | 0.949 | 1.000 |
| 1 | Guided | unmatched | 35 | 0.571 | 0.172 | 0.309 | 0.557 | 0.803 |
| 2 | Natural | matched | 1189 | 0.938 | 0.087 | 0.742 | 0.973 | 1.000 |
| 2 | Natural | unmatched | 123 | 0.635 | 0.183 | 0.317 | 0.637 | 0.929 |

Discrimination (95% intervals: cluster bootstrap over recordings, 2000 draws):

| channel | cohort | phase | n | AUROC [CI] | AUPRC [CI] |
| --- | --- | --- | --- | --- | --- |
| 1 | Natural | all | 1396 | 0.953 [0.927, 0.975] | 0.991 [0.986, 0.998] |
| 1 | Natural | first pass | 1330 | 0.933 [0.892, 0.968] | 0.992 |
| 1 | Natural | second pass | 66 | 0.818 [0.634, 0.947] | 0.552 |
| 1 | Guided | all | 433 | 0.896 [0.833, 0.944] | 0.990 |
| 2 | Natural | all | 1312 | 0.932 [0.896, 0.964] | 0.987 |
| 2 | Guided | all | 425 | 0.883 [0.825, 0.939] | 0.987 |

The score separates annotations strongly on first-pass events and more weakly
on second-pass events (small counts). It is a candidate ranking score, not a
detector: the detector is the upstream threshold set.

Match rate per score interval (channel 1, Natural):

| interval | n | matched | rate [95% CI] |
| --- | --- | --- | --- |
| [0, 0.43) | 19 | 0 | 0.000 [0.000, 0.168] |
| [0.43, 0.58) | 40 | 5 | 0.125 [0.055, 0.261] |
| [0.58, 0.70) | 39 | 16 | 0.410 [0.271, 0.566] |
| [0.70, 0.80) | 71 | 44 | 0.620 [0.503, 0.724] |
| [0.80, 0.90) | 133 | 118 | 0.887 [0.822, 0.930] |
| [0.90, 1.00] | 1094 | 1083 | 0.990 [0.982, 0.994] |

Threshold operating points (channel 1, Natural; 1372 annotations):

| threshold | kept | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| 0.43 | 1377 | 0.919 | 0.923 | 0.921 |
| 0.58 | 1337 | 0.943 | 0.919 | 0.931 |
| 0.70 | 1298 | 0.959 | 0.907 | 0.933 |
| 0.75 | 1265 | 0.972 | 0.897 | 0.933 |
| 0.80 | 1227 | 0.979 | 0.875 | 0.924 |

Component AUROC (channel 1, Natural): amplitude 0.920, baseline 0.773,
temporal 0.648, shape 0.859, consensus 0.843, composite `Q` 0.953.

## 6. Second-pass ablation and controller ablation

On the natural video cohort (channel 1, 1372 annotations), the pass-2
precision of the frozen estimator is 0.152 (10/66) versus 0.944 (1256/1330) for
pass 1. The controllers trade some recall for a large reduction of unmatched
peaks:

| method | predicted | precision | recall | F1 | off-blink samples changed (%) | off-blink RMS (uV) | mean peak attenuation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 (frozen) | 1396 | 0.907 | 0.923 | 0.915 | 3.04 | 8.95 | 0.774 |
| NoP2 (no second pass) | 1330 | 0.944 | 0.915 | 0.930 | 2.09 | 8.37 | 0.768 |
| Gate | 1353 | 0.935 | 0.922 | 0.928 | 2.24 | 8.11 | 0.773 |
| Gain | 1396 | 0.907 | 0.923 | 0.915 | 3.04 | 6.83 | 0.767 |
| Full (gate + gain) | 1353 | 0.935 | 0.922 | 0.928 | 2.24 | 6.73 | 0.767 |
| V2 | 1323 | 0.955 | 0.921 | 0.938 | 1.70 | 6.53 | 0.770 |
| Guard | 1340 | 0.943 | 0.921 | 0.932 | 2.10 | 7.63 | 0.770 |

These are exploratory operating points on the same 13 file IDs / 20 guided
subjects; the 2026-12-19 notes explicitly say Guard was formulated after
inspecting earlier results. Paired file-ID bootstrap intervals for the F1
difference between Guard and NoP2 include zero (channel 1 Natural:
+0.0025, 95% interval -0.0016 to +0.0083).

On the semi-simulated 65-pair / 24-donor injection design, controller effects
are reported in `results/event_reliability_20261219/out/paired.csv`
(24 donors, Pratt signed-rank, exact p; Guard vs A0: whole-block RRMSE
-0.029 [-0.037, -0.021], off-window change -1.52 uV [-2.10, -1.01], central
0.5-8 Hz error +1.39 uV [-0.24, +3.88]).

## 7. Score and subtraction strength

The controller gain is a fixed monotone function of `Q`. The observed mean
Guard gain by score interval (all video candidates):

| interval | n | mean Guard gain | mean Full gain factor | matched fraction |
| --- | --- | --- | --- | --- |
| [0, 0.43) | 60 | 0.000 | 0.000 | 0.167 |
| [0.43, 0.58) | 142 | 0.438 | 0.236 | 0.394 |
| [0.58, 0.70) | 191 | 0.685 | 0.616 | 0.639 |
| [0.70, 0.80) | 278 | 0.850 | 0.882 | 0.784 |
| [0.80, 0.90) | 397 | 0.951 | 0.985 | 0.919 |
| [0.90, 1.00] | 2498 | 0.999 | 1.000 | 0.990 |

The analytic gain curves are in `policy_gain_curve.csv`. Related observations:

- The gain is applied to the already estimated correction; it never creates a
  new correction or moves the write support outside the A0 support.
- On the injected events, the projection alignment of the A0 correction with
  the known artifact (`oracle` in `audit_inject.csv`) is 0.947–0.995 across
  score bins; it is not a monotone function of `Q`. The score ranks events; it
  does not predict a per-event attenuation amount.

## 8. Calibration diagnostics

Raw-score calibration on the video labels (Brier / ECE-10):

| channel | cohort | observed match rate | Brier(Q) | ECE-10(Q) |
| --- | --- | --- | --- | --- |
| 1 | Natural | 0.907 | 0.0477 | 0.0439 |
| 1 | Guided | 0.919 | 0.0656 | 0.0765 |
| 2 | Natural | 0.906 | 0.0512 | 0.0397 |
| 2 | Guided | 0.922 | 0.0696 | 0.0982 |

Leave-one-subject-out binned probabilities (`calibration.csv`) lower the Brier
score (e.g. channel 1 Natural: prior 0.086, stage 0.057, raw score 0.048,
score-bin 0.042, stage-bin 0.036) but remain a diagnostic. The policy module
states: "Scores rank candidates, they are not posterior probabilities."

## 9. What the evidence supports

Supported:
- `Q` is a deterministic, parameter-free (no fitted population weights)
  ranking score built from the frozen estimator's event diagnostics.
- On independent video-annotated natural blinks it ranks annotation-matched
  events above unmatched candidates (natural ch.1 AUROC 0.953, 95% CI
  0.927–0.975; AUPRC 0.991), and the match rate is monotone in `Q`.
- The score is not a calibrated probability; the empirical Brier/ECE and the
  policy documentation agree.
- The exploratory controllers show a monotone score-to-gain relationship and
  reduce unmatched peaks and off-blink changes at a small recall cost.

Not supported:
- A claim that `Q` is used by the submitted CESS-BLR/CESS-BLR-AT estimator.
- A claim that `Q` is a posterior probability or that it is threshold-calibrated
  across datasets.
- A claim that the second-pass rescue is uniformly reliable: its precision is
  low in natural video (0.15) and the rescue sample is small.
- A claim that unmatched candidates are false positives: they are unmatched
  candidates only, and annotations may be incomplete.
- Prospective validation: the score and all controllers were developed on
  reused data (2026-12-19 notes; "Guard ... after inspecting earlier results").

## 10. Reproduction

```
python -B -X utf8 experiments/confidence_assessment/run_confidence_assessment.py
python -B -X utf8 experiments/confidence_assessment/summarize_confidence.py
python -B -X utf8 experiments/confidence_assessment/verify_event_reliability.py
```

Inputs: `results/event_reliability_20261219/out/*.csv`.
Outputs: `results/confidence_assessment_20261223/`
(`SUMMARY.md`, `roc_summary.csv`, `pr_summary.csv`, `threshold_metrics.csv`,
`reliability_bins.csv`, `score_distributions.csv`, `component_auc.csv`,
`injection_roc.csv`, `observed_gain_bins.csv`, `calibration_summary.csv`,
`policy_gain_curve.csv`, `operating_points_check.csv`).
