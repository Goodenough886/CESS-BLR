# Recent Single-Channel Signal-Processing Baselines (2023-2025) — Independent Cohort Extension

Zero-leakage additive evaluation on identical frozen Phase 3 cohorts (`I-10s`, `I-30s`, `I-Clean`, `I-Nat`, `I-ERP`).
All existing Phase 1-4 locks remain untouched.

## Methods
- `FBLPF-ABOW`: Gao et al., *IEEE JBHI*, vol. 27, no. 12, pp. 5722-5733, Dec. 2023 (official author code `WenYuan9/FBLPF-ABOW`, commit `2b43cfce7cc5c21a972bdd3363b5f644aa177a19`).
- `FBLPF-ABOW (sym)`: Polarity-symmetric sensitivity (`|u_d| > theda`) of the exact author FBLPF-ABOW algorithm.
- `STMS (JSEN25)`: Liu, Chen, and Liu, *IEEE Sensors Journal*, vol. 25, no. 15, pp. 28677-28686, Aug. 2025 (Eqs. 1-8; K=10 templates trained exclusively on external EEGdenoiseNet EOG; blind lowest-RMS 1-s reference).
- `STMS (JSEN25-Ref)`: Oracle clean-1s reference upper-bound sensitivity (paired cohorts only; uses clean background `s[:200]`).

## I-10s & I-30s (All, matched80 & native)

### I-10s
| Pop | Mode | Method | q% | Status | Off-Mod% | Off-RRMSE | Whole-RRMSE | CC | dSNR (dB) | LF-Peak (uV) |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | matched80 | FBLPF-ABOW | 48.45 | unmatched | 2.76 | 0.1065 | 0.9057 | 0.7420 | 4.26 | 19.90 |
| All | matched80 | FBLPF-ABOW (sym) | 80.02 | matched | 5.41 | 0.1736 | 0.5140 | 0.8644 | 8.27 | 8.95 |
| All | matched80 | STMS (JSEN25) | 67.58 | unmatched | 87.78 | 0.3856 | 0.6364 | 0.7967 | 6.14 | 9.09 |
| All | matched80 | STMS (JSEN25-Ref) | 61.15 | unmatched | 91.69 | 0.3689 | 0.6805 | 0.7920 | 5.57 | 10.70 |
| All | native | FBLPF-ABOW | 48.45 | native | 2.76 | 0.1065 | 0.9057 | 0.7420 | 4.26 | 23.07 |
| All | native | FBLPF-ABOW (sym) | 88.11 | native | 5.41 | 0.1912 | 0.5139 | 0.8621 | 8.24 | 10.07 |
| All | native | STMS (JSEN25) | 67.58 | native | 87.78 | 0.3856 | 0.6364 | 0.7967 | 6.14 | 14.98 |
| All | native | STMS (JSEN25-Ref) | 61.15 | native | 91.69 | 0.3689 | 0.6805 | 0.7920 | 5.57 | 17.29 |
| CTL | matched80 | FBLPF-ABOW | 49.40 | unmatched | 2.87 | 0.1108 | 0.8948 | 0.7453 | 4.42 | 19.93 |
| CTL | matched80 | FBLPF-ABOW (sym) | 80.02 | matched | 5.58 | 0.1757 | 0.5033 | 0.8689 | 8.49 | 8.34 |
| CTL | matched80 | STMS (JSEN25) | 66.99 | unmatched | 87.89 | 0.3764 | 0.6332 | 0.7988 | 6.19 | 8.94 |
| CTL | matched80 | STMS (JSEN25-Ref) | 60.29 | unmatched | 91.14 | 0.3657 | 0.6860 | 0.7913 | 5.51 | 10.78 |
| CTL | native | FBLPF-ABOW | 49.40 | native | 2.87 | 0.1108 | 0.8948 | 0.7453 | 4.42 | 23.14 |
| CTL | native | FBLPF-ABOW (sym) | 89.23 | native | 5.58 | 0.1960 | 0.5005 | 0.8675 | 8.50 | 9.59 |
| CTL | native | STMS (JSEN25) | 66.99 | native | 87.89 | 0.3764 | 0.6332 | 0.7988 | 6.19 | 15.14 |
| CTL | native | STMS (JSEN25-Ref) | 60.29 | native | 91.14 | 0.3657 | 0.6860 | 0.7913 | 5.51 | 17.63 |

### I-30s
| Pop | Mode | Method | q% | Status | Off-Mod% | Off-RRMSE | Whole-RRMSE | CC | dSNR (dB) | LF-Peak (uV) |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | matched80 | FBLPF-ABOW | 49.21 | unmatched | 2.15 | 0.1245 | 0.9044 | 0.7472 | 4.23 | 22.19 |
| All | matched80 | FBLPF-ABOW (sym) | 80.07 | matched | 4.31 | 0.1882 | 0.5123 | 0.8682 | 8.22 | 9.94 |
| All | matched80 | STMS (JSEN25) | 72.83 | unmatched | 96.11 | 0.4065 | 0.6094 | 0.8082 | 6.45 | 9.16 |
| All | matched80 | STMS (JSEN25-Ref) | 64.78 | unmatched | 96.83 | 0.3919 | 0.6626 | 0.8079 | 5.76 | 11.28 |
| All | native | FBLPF-ABOW | 49.21 | native | 2.15 | 0.1245 | 0.9044 | 0.7472 | 4.23 | 25.90 |
| All | native | FBLPF-ABOW (sym) | 89.27 | native | 4.31 | 0.2100 | 0.5115 | 0.8653 | 8.20 | 11.45 |
| All | native | STMS (JSEN25) | 72.83 | native | 96.11 | 0.4065 | 0.6094 | 0.8082 | 6.45 | 15.06 |
| All | native | STMS (JSEN25-Ref) | 64.78 | native | 96.83 | 0.3919 | 0.6626 | 0.8079 | 5.76 | 18.38 |
| CTL | matched80 | FBLPF-ABOW | 49.91 | unmatched | 2.26 | 0.1344 | 0.8978 | 0.7488 | 4.31 | 22.19 |
| CTL | matched80 | FBLPF-ABOW (sym) | 80.03 | matched | 4.42 | 0.1954 | 0.5080 | 0.8703 | 8.28 | 9.75 |
| CTL | matched80 | STMS (JSEN25) | 72.77 | unmatched | 96.14 | 0.3971 | 0.6021 | 0.8119 | 6.56 | 9.11 |
| CTL | matched80 | STMS (JSEN25-Ref) | 65.00 | unmatched | 96.83 | 0.3848 | 0.6554 | 0.8101 | 5.85 | 11.31 |
| CTL | native | FBLPF-ABOW | 49.91 | native | 2.26 | 0.1344 | 0.8978 | 0.7488 | 4.31 | 25.80 |
| CTL | native | FBLPF-ABOW (sym) | 89.63 | native | 4.42 | 0.2192 | 0.5068 | 0.8676 | 8.26 | 11.27 |
| CTL | native | STMS (JSEN25) | 72.77 | native | 96.14 | 0.3971 | 0.6021 | 0.8119 | 6.56 | 15.24 |
| CTL | native | STMS (JSEN25-Ref) | 65.00 | native | 96.83 | 0.3848 | 0.6554 | 0.8101 | 5.85 | 18.53 |

## I-Clean (All & CTL)
| Panel | Pop | Method | Unchanged / Segs | Mod% | RRMSE | RMS (uV) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| I-Clean | All | FBLPF-ABOW | 137/214 | 2.39 | 0.1244 | 1.130 |
| I-Clean | All | FBLPF-ABOW (sym) | 90/214 | 5.12 | 0.2210 | 2.088 |
| I-Clean | All | STMS (JSEN25) | 0/214 | 92.16 | 0.3300 | 3.162 |
| I-Clean | All | STMS (JSEN25-Ref) | 0/214 | 92.16 | 0.2906 | 2.739 |
| I-Clean | CTL | FBLPF-ABOW | 92/150 | 2.66 | 0.1371 | 1.259 |
| I-Clean | CTL | FBLPF-ABOW (sym) | 62/150 | 5.61 | 0.2321 | 2.138 |
| I-Clean | CTL | STMS (JSEN25) | 0/150 | 92.22 | 0.3264 | 3.074 |
| I-Clean | CTL | STMS (JSEN25-Ref) | 0/150 | 92.22 | 0.2961 | 2.763 |
| I-Clean10 | All | FBLPF-ABOW | 99/144 | 2.69 | 0.1175 | 1.051 |
| I-Clean10 | All | FBLPF-ABOW (sym) | 71/144 | 5.72 | 0.2124 | 1.985 |
| I-Clean10 | All | STMS (JSEN25) | 0/144 | 90.00 | 0.3194 | 3.062 |
| I-Clean10 | All | STMS (JSEN25-Ref) | 0/144 | 90.00 | 0.2787 | 2.626 |
| I-Clean10 | CTL | FBLPF-ABOW | 69/100 | 2.92 | 0.1231 | 1.136 |
| I-Clean10 | CTL | FBLPF-ABOW (sym) | 51/100 | 6.27 | 0.2190 | 2.028 |
| I-Clean10 | CTL | STMS (JSEN25) | 0/100 | 90.00 | 0.3153 | 2.953 |
| I-Clean10 | CTL | STMS (JSEN25-Ref) | 0/100 | 90.00 | 0.2873 | 2.675 |
| I-Clean30 | All | FBLPF-ABOW | 38/70 | 1.76 | 0.1376 | 1.282 |
| I-Clean30 | All | FBLPF-ABOW (sym) | 19/70 | 3.94 | 0.2402 | 2.315 |
| I-Clean30 | All | STMS (JSEN25) | 0/70 | 96.67 | 0.3516 | 3.375 |
| I-Clean30 | All | STMS (JSEN25-Ref) | 0/70 | 96.67 | 0.3140 | 2.974 |
| I-Clean30 | CTL | FBLPF-ABOW | 23/50 | 2.14 | 0.1649 | 1.506 |
| I-Clean30 | CTL | FBLPF-ABOW (sym) | 11/50 | 4.30 | 0.2581 | 2.357 |
| I-Clean30 | CTL | STMS (JSEN25) | 0/50 | 96.67 | 0.3485 | 3.315 |
| I-Clean30 | CTL | STMS (JSEN25-Ref) | 0/50 | 96.67 | 0.3136 | 2.937 |

## I-Nat (QC_valid & CTL, native & matched50)
| Pop | Mode | Method | Peak Atten% | Status | Out-Mod% | Out-RMS (uV) | EOG |r| | Out-HF-CC |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | matched50 | FBLPF-ABOW | 50.38 | matched | 3.47 | 8.076 | 0.5483 | 0.9795 |
| All | matched50 | FBLPF-ABOW (sym) | 50.38 | matched | 5.34 | 9.579 | 0.5642 | 0.9720 |
| All | matched50 | STMS (JSEN25) | 50.10 | matched | 93.98 | 12.855 | 0.7486 | 0.9621 |
| All | native | FBLPF-ABOW | 53.83 | native | 3.47 | 8.945 | 0.4630 | 0.9754 |
| All | native | FBLPF-ABOW (sym) | 55.18 | native | 5.34 | 10.978 | 0.4205 | 0.9647 |
| All | native | STMS (JSEN25) | 59.24 | native | 93.98 | 15.577 | 0.6097 | 0.9485 |
| CTL | matched50 | FBLPF-ABOW | 50.93 | matched | 2.82 | 8.439 | 0.6075 | 0.9789 |
| CTL | matched50 | FBLPF-ABOW (sym) | 50.62 | matched | 4.72 | 10.034 | 0.6274 | 0.9741 |
| CTL | matched50 | STMS (JSEN25) | 50.23 | matched | 93.33 | 14.264 | 0.8059 | 0.9541 |
| CTL | native | FBLPF-ABOW | 54.99 | native | 2.82 | 9.571 | 0.4971 | 0.9732 |
| CTL | native | FBLPF-ABOW (sym) | 56.07 | native | 4.72 | 11.628 | 0.4767 | 0.9658 |
| CTL | native | STMS (JSEN25) | 59.88 | native | 93.33 | 17.724 | 0.6591 | 0.9356 |
| QC_valid | matched50 | FBLPF-ABOW | 50.44 | matched | 2.74 | 7.415 | 0.5968 | 0.9808 |
| QC_valid | matched50 | FBLPF-ABOW (sym) | 50.34 | matched | 4.60 | 8.970 | 0.6164 | 0.9730 |
| QC_valid | matched50 | STMS (JSEN25) | 50.13 | matched | 93.86 | 12.597 | 0.7961 | 0.9619 |
| QC_valid | native | FBLPF-ABOW | 54.81 | native | 2.74 | 8.388 | 0.4842 | 0.9760 |
| QC_valid | native | FBLPF-ABOW (sym) | 56.20 | native | 4.60 | 10.487 | 0.4435 | 0.9647 |
| QC_valid | native | STMS (JSEN25) | 60.15 | native | 93.86 | 15.540 | 0.6432 | 0.9465 |

## Single-Core Pinned CPU Runtime (ms per block)
| Duration (s) | Method | Mean (ms) | Median (ms) | P95 (ms) | RTF |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | CESS-BLR | 5.74 | 6.11 | 7.03 | 0.00057 |
| 10 | CESS-BLR-CA | 7.64 | 8.13 | 9.51 | 0.00076 |
| 10 | FBLPF-ABOW | 102.01 | 148.18 | 155.65 | 0.01020 |
| 10 | FBLPF-ABOW (sym) | 151.95 | 151.73 | 158.42 | 0.01520 |
| 10 | STMS (JSEN25) | 0.75 | 0.72 | 0.96 | 0.00007 |
| 30 | CESS-BLR | 14.19 | 13.51 | 15.89 | 0.00047 |
| 30 | CESS-BLR-CA | 17.90 | 17.48 | 20.78 | 0.00060 |
| 30 | FBLPF-ABOW | 132.31 | 155.89 | 168.56 | 0.00441 |
| 30 | FBLPF-ABOW (sym) | 162.49 | 162.76 | 172.15 | 0.00542 |
| 30 | STMS (JSEN25) | 2.07 | 1.99 | 2.50 | 0.00007 |
