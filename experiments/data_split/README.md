# 300-epoch split audit

Run with the local derived arrays:

```bash
set CESS_INTERNAL_CLEAN=.../blinkeeg/clean.npy
set CESS_INTERNAL_MIXED=.../blinkeeg/mixed.npy
python -B -X utf8 experiments/data_split/audit_300_epochs.py
```

The script reproduces the 150/150 partition from seed `20261028` and scans all
epoch pairs for exact overlapping windows (FFT cross-correlation, direct
verification; >= 0.5 s overlap, |r| >= 0.9999). Outputs are written to
`results/source_split_audit/`. The descriptive affected-vs-unaffected metric
table uses the curated `results/source_split_audit/validation_units.csv`.

See `docs/DATA_SPLIT_AUDIT.md` for the finding: 12 exact overlapping pairs, 8
crossing the development/validation boundary, and no subject mapping.
