# Reproduction guide

## Environment

- Validated environment: Windows, Python 3.14.6 (Anaconda), NumPy 2.4.6,
  SciPy 1.18.0, PyWavelets 1.8.0, pandas 3.0.3, threadpoolctl.
- `requirements.txt`: numpy>=1.24, scipy>=1.11, PyWavelets>=1.4, pandas>=2.0,
  threadpoolctl>=3.1.
- `requirements-analysis.txt` adds matplotlib, Pillow, python-docx, lxml and
  psutil for the figure and analysis helpers.
- Install: `pip install -r requirements.txt` (optional `pip install -e .`);
  `pip install -r requirements-analysis.txt` for the confidence figure.

## What is self-contained

| Command | What it checks / produces |
| --- | --- |
| `python -B -m unittest discover -s tests -p "test_standalone*.py" -v` | unit and property tests (no external data) |
| `python -B clean_signal.py in.npy out.npy --fs 256 --method strict-local` | CLI cleaner (core) |
| `python -B clean_signal.py in.npy out.npy --fs 256 --method strict-local-at` | CLI cleaner (AT) |
| `python -B -X utf8 experiments/confidence_assessment/run_confidence_assessment.py` | confidence re-analysis from archived per-event tables |
| `python -B -X utf8 experiments/confidence_assessment/summarize_confidence.py` | `results/confidence_assessment_20261223/SUMMARY.md` |
| `python -B -X utf8 experiments/confidence_assessment/verify_event_reliability.py` | recomputes and compares 24 archived event-reliability tables |
| `cd experiments/ablation/target_ablation; python -B -X utf8 reproduce.py` | recomputes 24 ablation tables from the shipped bottom tables |
| `python -B -X utf8 experiments/data_split/audit_300_epochs.py` | split reproduction + overlap audit (needs the 300-epoch arrays) |
| `python -B -X utf8 experiments/confidence_assessment/make_confidence_figure.py` | regenerates `figures/Confidence_Assessment.{png,pdf}` |

## Data download

The public datasets and licenses are listed in
`docs/DATA_SOURCES_AND_LICENSES.md`. The derived 300-epoch arrays and the
EEGdenoiseNet epoch arrays are not redistributed. The event-reliability and
split audit scripts accept these paths through environment variables:

```
CESS_INTERNAL_CLEAN   .../blinkeeg/clean.npy
CESS_INTERNAL_MIXED   .../blinkeeg/mixed.npy
CESS_SOURCE_SPLIT     results/source_split.json
BLINK_DATA            directory containing EEG-IO, EEG-VV, EEG-VR
JSEN_1A               filtered 1A.mat
CESS_EXT_CACHE        cache with ERP/ and MMIDB/
```

The curated tables in `results/` are the verified outputs of the archived
evaluation; the full multi-cohort harness is not part of this public release.

## Determinism

- The confidence re-analysis uses seed `20261223`, 2000 cluster-bootstrap draws
  for the video AUC/AUPRC and 1000 for the injection AUC/AUPRC.
- The event-reliability archive uses seeds recorded in `pairs.json`,
  `policy_lock.json`, `v2_lock.json` and `development.json`.
- The 300-epoch split uses seed `20261028`.
- Timings are single-thread CPU (`MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
  process affinity pinned); the platform is recorded in
  `results/runtime/runtime_env.json`.

## Version

Version 1.2.0; see `docs/ALGORITHM_VERSIONS.md`.
