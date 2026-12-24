# Contribution of individual correction steps

## F. Fixed inputs and controlled changes

We reused the 65 R02 background and ocular waveform pairs of Table S18. The central event was fixed at six times the pre-injection background scale (6σ). Blocks contained one, two, three, five, eight or twelve events. Additional peaks were set to 7–10σ. We chose the 11 closest and 11 least similar other waveforms from the same donor by Pearson correlation over the central 455 ms. The two sets could overlap. Amplitudes and times were matched between sets. The central ±600 ms of the input remained identical as events were added.

Each variant used the same inputs. A1 retained the normalized local column and removed the shared template and its derivative. A2 included the current event in the median. A3 set the flank term to zero. A4 combined A1 and A3. We retained the original numerical ridge penalty and Wiener gain for the modified regressions. A5 removed the fit and projection band limits while keeping detection and the energy check in their original bands. A8 used the existing +Slow variant. A9 disabled the second detection pass and reran the subsequent steps.

### TABLE S19     MEAN ERRORS AND CENTER HITS ON THE R02 BACKGROUNDS

| ID | Change | RRMSE | LF RMSE | Off RMS | Hits |
| --- | --- | --- | --- | --- | --- |
| A0 | Full model | 0.51227 | 31.878 | 11.838 | 88.4% |
| A1 | No shared template | 0.51202 | 32.138 | 11.864 | 88.4% |
| A2 | Include current event | 0.51297 | 31.824 | 11.861 | 88.4% |
| A3 | No flank prediction | 0.51290 | 32.926 | 11.782 | 88.4% |
| A4 | Remove both A1 and A3 terms | 0.51244 | 33.371 | 11.809 | 88.4% |
| A5 | No fit or correction band limit | 0.51266 | 31.812 | 11.923 | 88.4% |
| A6 | No local gain | 0.52157 | 30.111 | 12.511 | 88.4% |
| A7 | No energy guard | 0.51227 | 31.878 | 11.838 | 88.4% |
| A8 | Extended slow subtraction | 0.52396 | 28.465 | 15.244 | 88.4% |
| A9 | No second detection pass | 0.50244 | 46.178 | 9.733 | 73.1% |

RRMSE is the full-block RMS error divided by the RMS of the original background. LF RMSE is the central ±100-ms error after 0.5–8 Hz filtering. Off RMS is the output change more than 600 ms from every injected center. Both are in µV. Hits use a ±100-ms tolerance. We averaged shape conditions within counts, counts within pairs and pairs within ocular donors. Each of the 24 donors received equal weight. All missed targets were retained.

## G. Paired contrasts and uncertainty

### TABLE S20     PAIRED MEAN DIFFERENCES AND HOLM-ADJUSTED p VALUES

| Contrast | Δ RRMSE | p | Δ LF RMSE | p | Δ Off RMS | p |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.00026 | 1.000 | −0.260 | 0.736 | −0.026 | 1.000 |
| A2 | −0.00070 | <0.001 | 0.054 | 1.000 | −0.023 | 0.011 |
| A3 | −0.00062 | 1.000 | −1.048 | 0.158 | 0.056 | 1.000 |
| A4 | −0.00017 | 1.000 | −1.493 | 0.037 | 0.029 | 1.000 |
| A5 | −0.00039 | 1.000 | 0.066 | 1.000 | −0.085 | <0.001 |
| A6 | −0.00930 | <0.001 | 1.767 | 0.010 | −0.673 | <0.001 |
| A7 | 0.00000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| A8 | −0.01169 | 0.207 | 3.413 | 0.166 | −3.406 | <0.001 |
| A9 | 0.00984 | 0.256 | −14.300 | <0.001 | 2.105 | <0.001 |
| Interaction | −0.00020 | 0.256 | 0.185 | 1.000 | 0.002 | 1.000 |

Contrasts are A0 minus the indicated variant. The interaction is A0 − A1 − A3 + A4. Two-sided exact signed-rank tests with Pratt handling of zeros were adjusted jointly for 30 comparisons. The retrospective analysis used a separate family from the earlier P3 tests. Donor-level 95% percentile intervals for the means in the companion tables are unadjusted.

Removing both terms increased central LF RMSE by 1.493 µV. Neither individual deletion nor the interaction survived correction on that endpoint. Including the current event increased whole-record RRMSE by 0.00070, a small absolute effect. Local gain reduced off-window change but increased the central low-frequency error.

# Detection, localization and waveform response

## H. Event count and detection scale

We analyzed detection separately from reconstruction. Across 65 backgrounds, the median ratio of the estimated detection scale to the pre-injection scale increased with event count. For a single event there was one input per pair. For multiple events we pooled the two shape conditions per pair. The number of injected events need not equal the number of detected events in a resting recording.

### TABLE S21     COUNT SENSITIVITY AT A FIXED 6σ CENTER

| Events | Inputs | Scale | Pool on | A0 hits | A9 hits | A0 LF | A9 LF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 65 | 1.02 | 38.5% | 81.5% | 80.0% | 39.16 | 40.92 |
| 2 | 130 | 1.05 | 51.5% | 85.4% | 81.5% | 36.07 | 39.52 |
| 3 | 130 | 1.08 | 99.2% | 93.1% | 83.1% | 28.76 | 35.64 |
| 5 | 130 | 1.14 | 100.0% | 93.8% | 80.0% | 27.57 | 40.63 |
| 8 | 130 | 1.22 | 100.0% | 90.8% | 66.9% | 29.54 | 52.64 |
| 12 | 130 | 1.35 | 100.0% | 90.0% | 54.6% | 29.86 | 63.40 |

Pool on is the fraction of blocks in which the algorithm activated a cross-event template. LF is the central low-frequency RMSE in µV. Rows are descriptive means across pairs, except for the median scale ratio. A0 retained 117 of 130 centers at twelve events, including 46 peaks from the second pass. Repeated conditions do not represent additional participants.

## I. Video labels and disjoint P3 trials

### TABLE S22     EVENT MATCHING AND TARGET WAVEFORM AGREEMENT

| ID | TP | Unmatched | Natural F1 | Off % | Guided F1 | Fz RMSE | Fz change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 1266 | 130 | 0.915 | 3.04% | 0.808 | 6.995 | 2.417 |
| A1 | 1265 | 130 | 0.914 | 3.04% | 0.808 | 6.927 | 2.495 |
| A2 | 1266 | 130 | 0.915 | 3.04% | 0.808 | 6.993 | 2.416 |
| A3 | 1266 | 130 | 0.915 | 3.04% | 0.808 | 6.977 | 2.382 |
| A4 | 1265 | 130 | 0.914 | 3.04% | 0.808 | 6.918 | 2.455 |
| A6 | 1265 | 130 | 0.914 | 3.04% | 0.808 | 6.847 | 2.672 |
| A7 | 1266 | 130 | 0.915 | 3.17% | 0.808 | 6.995 | 2.417 |
| A8 | 1266 | 130 | 0.915 | 15.99% | 0.808 | 6.098 | 3.934 |
| C8 | 1266 | 130 | 0.915 | 3.04% | 0.808 | 6.865 | 2.354 |
| A9 | 1256 | 74 | 0.930 | 2.09% | 0.804 | 7.552 | 1.902 |

TP, unmatched peaks and percentage of changed samples outside ±600 ms of valid video labels refer to natural blinks. There were 1,372 natural and 552 guided annotations. C8 confines the same +Slow output as A8 to the A0 support. The Fz endpoints in µV use 22 participants, with disjoint high- and low-ocular target sets as in Table S15. Fz change measures low-ocular perturbation.

The second pass added ten net matches and 56 unmatched predictions in the natural tasks. Guided soft-blink hits rose from 10 to 16 of 40. The restricted method reduced changes between annotated events. The wider subtraction gave a smaller mean Fz error and greater low-ocular perturbation. These descriptive results quantify the cost of increased suppression.

## J. Tests of transfer and background sensitivity

For the empirical P3 probe of Section E, the median gain in the 122 A0 hits among 130 five-event inputs at 6σ was −0.050. Group-average agreement therefore cannot establish single-trial recovery. On the matched screened backgrounds, disabling flank prediction reduced LF RMSE from 35.54 to 34.42 µV, reversing the direction observed on R02.

An exploratory rerun used a single scale update after excluding qualified events and 100-ms margins. At 3σ with five events, R02 center hits rose from 27 to 38 of 130, but natural and guided F1 fell to 0.897 and 0.753. This post hoc change was excluded from the main estimator and the 30-test family.
