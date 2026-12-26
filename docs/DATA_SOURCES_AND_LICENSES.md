# Data sources, licenses and ethics

This is a secondary analysis of publicly available, de-identified EEG
datasets. No new human or animal data were collected. No raw or derived EEG
waveforms are redistributed in this repository; only aggregate result tables
and per-event diagnostic tables (no waveforms) are included.

| Dataset | Source / version | License (as published) | Use in this project |
| --- | --- | --- | --- |
| Klados & Bamidis semi-simulated EEG/EOG | Mendeley Data v4, doi:10.17632/wb6yvr725d.4; Data in Brief 8 (2016) 1004–1006 | CC BY 4.0 | 300 x 10-s paired epochs (150 development / 150 validation). Local arrays are derived; subject/record mapping unknown. |
| EEGdenoiseNet | J. Neural Eng. 18 (2021) 056057, doi:10.1088/1741-2552/ac2bf8 | CC BY 4.0 (IOP Open Access) | Paired blink/slow-eye-movement mixtures, clean controls; source-level train/validation/test partition. |
| EEG Motor Movement/Imagery Dataset (EEGMMIDB) | PhysioNet v1.0.0, doi:10.13026/C28G6P | Open Data Commons Attribution License v1.0 | Eyes-closed Fp1 pulse-transfer cohort (109 participants). |
| ERP CORE | NeuroImage 225 (2021) 117465, doi:10.1016/j.neuroimage.2020.117465 | CC BY 4.0 (as reported on the data page) | 40-participant natural FP1 / VEOG check; 22-participant disjoint Task-P3 endpoints. |
| EEG-EyeBlinks | Georgia Tech GNAN, https://gnan.ece.gatech.edu/eeg-eyeblinks/ | Author statement: "freely available for research use" (no explicit license text found) | Video-annotated natural (VV/VR, 12 participants) and guided (IO, 20 participants) blink detection. |
| ZuCo | Sci. Data 5 (2018) 180291, doi:10.1038/sdata.2018.291; NEMAR nm000278 | CC-BY-4.0 (NEMAR record) | Eye-tracker timing check (1 recording, 303 s, 59 labels). |
| Kaya motor-imagery EEG | Sci. Data 5 (2018) 180211, doi:10.1038/sdata.2018.211 | CC BY 4.0 (Scientific Data open access) | 75 sessions / 13 subjects, Fp1/Fp2/Fz, real frontal slow-wave and spectral analysis. |
| EEG During Mental Arithmetic Tasks (EEGMAT) | [PhysioNet EEGMAT v1.0.0](https://physionet.org/content/eegmat/1.0.0/), doi:10.13026/C2JQ1P | ODC-BY 1.0 | Fp1 backgrounds and unmodified controls from 36 participants. |
| EEG: 3-Stim Auditory Oddball and Rest in Parkinson's | [OpenNeuro ds003490 v1.1.0](https://openneuro.org/datasets/ds003490/versions/1.1.0), doi:10.18112/openneuro.ds003490.v1.1.0 | CC0 | VEOG donors, natural Fp1 recordings and auditory ERP evaluation. |

References to be cited for these resources are the original publications listed
above (see also the manuscript bibliography).

## Third-party code

- **FBLPF-ABOW** by [Gao et al. (2023)](https://doi.org/10.1109/JBHI.2023.3314197)
  was evaluated using [WenYuan9/FBLPF-ABOW at 2b43cfc](https://github.com/WenYuan9/FBLPF-ABOW/tree/2b43cfce7cc5c21a972bdd3363b5f644aa177a19).
  The reported MIT attribution is unverified. The pinned tree has no license
  file and GitHub reports no license. Confirm permission with the authors
  before reusing their code. The polarity-symmetric variant is a local adaptation.
- **STMS** follows [Liu, Chen and Liu, IEEE Sensors Journal 25(15), 28677–28686 (2025)](https://doi.org/10.1109/JSEN.2025.3578066).
  The comparison uses a local implementation with templates from EEGdenoiseNet
  EOG. Only [evaluation results](INDEPENDENT_VALIDATION.md) are distributed
  for these two baselines.
- The repository includes a NumPy implementation of the temporal convolutional
  network comparator (`cess_blr/tcn_numpy.py`). Other comparator results in
  `results/` are archived outputs; their original implementation code is not
  redistributed here.
- NumPy, SciPy, PyWavelets, pandas and threadpoolctl are dependencies, not
  vendored. Their licenses apply to the corresponding packages.
- The confidence figure can be regenerated with
  `experiments/confidence_assessment/make_confidence_figure.py`.

## Ethics statement (for the manuscript)

The study analysed de-identified, publicly available datasets. The original
studies collected the data under their own ethical approvals and informed
consent procedures; those approvals are documented in the respective original
publications. No new human participants were recruited and no new data were
collected for this work. The authors should confirm with their institution
whether secondary analysis of these public data is exempt from local ethics
review; this repository does not claim any new approval number or exemption.

## Data availability

- Public datasets: obtainable from the sources above under their licenses.
- Derived study inputs (300 x 2000 arrays, EEGdenoiseNet epoch arrays) are not
  redistributed. The frozen source split is in `results/source_split.json`; the
  300-epoch overlap audit is in `results/source_split_audit/`.
- Result tables and per-event diagnostic tables (no waveforms) are included
  under `results/`.

## License of this repository

Code and result tables in this repository are released under the MIT License
(see `LICENSE`). The MIT license covers this repository's code; it does not
override the licenses of the original datasets.
