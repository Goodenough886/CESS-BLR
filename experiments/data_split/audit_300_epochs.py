"""Independence audit of the 300 semi-simulated ten-second epochs.

The 300 epochs are the public Klados-Bamidis derived arrays (300 x 2000 at
200 Hz, one 10-s epoch per row).  This script answers three factual questions:

1. Can the frozen 150/150 partition be reproduced from its seed?
2. Do any two epochs share an overlapping time segment?
3. Does any overlap cross the train/validation partition?

It does not modify the partition and does not redistribute the waveforms.

Environment variables
---------------------
CESS_INTERNAL_CLEAN   path to clean.npy  (default: local archive path, if any)
CESS_INTERNAL_MIXED   path to mixed.npy  (default: local archive path, if any)
CESS_SOURCE_SPLIT     path to source_split.json (default: results/source_split.json)

Method
------
For every pair of clean epochs the maximum normalised cross-correlation over
lags with at least 0.5 s (100 samples) of overlap is computed with an FFT over
globally centred epochs.  Candidates above 0.99 are verified by direct Pearson
correlation of the two overlapping segments after removing each segment's own
mean (the FFT value can be slightly lower because global and local means
differ).  A pair is reported when the direct correlation is at least 0.9999;
the maximum absolute difference of the mean-removed overlapping segments is
also recorded (machine precision ~1e-15 indicates an exact shifted copy).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT = Path(os.environ.get("CESS_SOURCE_SPLIT", ROOT / "results" / "source_split.json"))
CLEAN = Path(os.environ.get("CESS_INTERNAL_CLEAN", ""))
MIXED = Path(os.environ.get("CESS_INTERNAL_MIXED", ""))
OUT = ROOT / "results" / "source_split_audit"
MIN_OVERLAP = 100  # samples = 0.5 s at 200 Hz
THRESHOLD = 0.9999


def direct(a, b, lag):
    if lag > 0:
        u, v = a[lag:], b[: len(a) - lag]
    else:
        u, v = a[: len(a) + lag], b[-lag:]
    u = u - u.mean()
    v = v - v.mean()
    den = np.sqrt((u @ u) * (v @ v))
    return float(u @ v / den) if den > 0 else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not CLEAN.is_file():
        raise SystemExit("Set CESS_INTERNAL_CLEAN to the local 300 x 2000 clean.npy")
    split = json.loads(Path(SPLIT).read_text(encoding="utf-8"))
    train = list(split["internal"]["train"])
    val = list(split["internal"]["validation"])
    assert sorted(train + val) == list(range(300))

    # 1. reproduce the partition from the seed used by prepare.py
    rng = np.random.default_rng(split["seed"])
    rng.shuffle(np.zeros(split["eeg"]["unique_available"]))
    rng.shuffle(np.zeros(split["eog"]["unique_available"]))
    order = rng.permutation(300).tolist()
    reproduced = (order[:150] == train) and (order[150:] == val)

    clean = np.load(CLEAN).astype(float)
    assert clean.ndim == 2 and clean.shape[1] == 2000, clean.shape
    n = clean.shape[1]
    x = clean - clean.mean(axis=1, keepdims=True)
    X = np.fft.rfft(x, 1 << (2 * n - 1).bit_length(), axis=1)
    prefix = np.cumsum(x ** 2, axis=1)
    total = prefix[:, -1]
    pairs = []
    for i in range(len(x)):
        corr = np.fft.irfft(X[i][None, :] * np.conj(X), len(X[0]) * 2 - 2, axis=1)[:, :n]
        lag = np.arange(n)
        ei = total[i] - np.r_[0, prefix[i, :-1]]
        ej = prefix[:, n - 1 - lag]
        r = np.abs(corr / np.sqrt(np.maximum(ei[None, :] * ej, 1e-30)))
        r[:, 0] = 0.0
        r[:, n - MIN_OVERLAP:] = 0.0
        for j in range(i + 1, len(x)):
            k = int(np.argmax(r[j]))
            if float(r[j, k]) > 0.99:
                u = clean[i][k:] - clean[i][k:].mean()
                v = clean[j][: n - k] - clean[j][: n - k].mean()
                rc = direct(clean[i], clean[j], k)
                if abs(rc) >= THRESHOLD:
                    pairs.append(dict(
                        epoch_a=i, epoch_b=j, lag_samples=k,
                        lag_ms=k * 5.0,
                        overlap_samples=n - k,
                        overlap_fraction=round((n - k) / n, 4),
                        corr=rc,
                        max_abs_diff=float(np.max(np.abs(u - v))),
                        split_a=("train" if i in train else "validation"),
                        split_b=("train" if j in train else "validation"),
                        crosses_split=bool((i in train) != (j in train)),
                    ))

    pair_df = pd.DataFrame(pairs).sort_values(["crosses_split", "corr"],
                                              ascending=[False, False])
    pair_df.to_csv(OUT / "overlap_pairs.csv", index=False)

    membership = pd.DataFrame({
        "epoch": np.arange(300),
        "split": ["train" if i in train else "validation" for i in range(300)],
    })
    val_cross = sorted({int(r.epoch_a if r.split_a == "validation" else r.epoch_b)
                        for r in pair_df.itertuples() if r.crosses_split})
    val_any = sorted(set(pair_df.loc[pair_df.split_a == "validation", "epoch_a"])
                     | set(pair_df.loc[pair_df.split_b == "validation", "epoch_b"]))
    membership["has_train_overlap"] = membership.epoch.isin(val_cross)
    membership["has_any_overlap"] = membership.epoch.isin(val_any)
    membership.to_csv(OUT / "epoch_membership.csv", index=False)

    # descriptive: validation metrics of affected vs unaffected epochs (if available)
    metrics = {}
    units_path = ROOT / "results" / "source_split_audit" / "validation_units.csv"
    if units_path.exists():
        d = pd.read_csv(units_path)
        d = d[(d.panel == "Semi") & (d["set"] == "all")].copy()
        d["unit_i"] = d.unit.astype(int)
        for method in ["CESS-BLR (Final)", "TCN S1 10s", "VME-DWT (fixed L4, abs)",
                       "Noisy input"]:
            g = d[d.method == method]
            if not len(g):
                continue
            a = g[g.unit_i.isin(val_cross)]
            b = g[~g.unit_i.isin(val_cross)]
            metrics[method] = dict(
                affected_n=int(len(a)), affected_rmse=float(a.rmse.mean()),
                other_n=int(len(b)), other_rmse=float(b.rmse.mean()))

    summary = dict(
        epoch_count=300,
        samples_per_epoch=int(n),
        fs_hz=200,
        split_seed=int(split["seed"]),
        split_reproduced=bool(reproduced),
        partition_note=("random 150/150 permutation of the 300 epoch indices; "
                        "subject metadata unavailable"),
        overlap_pairs=int(len(pair_df)),
        cross_split_pairs=int(pair_df.crosses_split.sum()),
        validation_epochs_with_train_overlap=val_cross,
        validation_epochs_in_any_overlap=val_any,
        n_validation_with_train_overlap=len(val_cross),
        n_validation_in_any_overlap=len(val_any),
        criteria=dict(min_overlap_s=MIN_OVERLAP / 200, corr_threshold=THRESHOLD,
                      method="FFT normalised cross-correlation, direct verification"),
        source_limitations=list(split.get("limitations", [])),
        validation_metric_descriptives=metrics,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
