"""Re-analysis of the event-level reliability score (CESS-BLR diagnostics).

This script uses ONLY archived per-event tables produced by the exploratory
event-level controller study of 2026-12-19:

    results/event_reliability_20261219/out/audit_video.csv
    results/event_reliability_20261219/out/audit_inject.csv
    results/event_reliability_20261219/out/video_results.csv
    results/event_reliability_20261219/out/injections.csv

It does not re-run the estimator and does not modify any archived number.

It adds the evidence requested for the JSEN submission:
  * score distributions for annotation-matched vs unmatched candidates,
  * ROC / AUROC (cluster bootstrap by recording),
  * precision-recall / AUPRC,
  * precision, recall and F1 at score thresholds,
  * match rate per score interval (Wilson 95% intervals),
  * the confidence -> subtraction-strength relationship,
  * component-wise discrimination,
  * the method ablation on the same data,
  * calibration diagnostics (the score is not a calibrated probability).

Labels
------
`matched` = candidate peak paired one-to-one (Hungarian assignment) with a
video annotation within +/-100 ms (20 samples at 200 Hz).  A candidate with
`matched == 0` is an UNMATCHED candidate; it is not asserted to be a
physiological false positive (annotations can be incomplete).
`inj` = candidate within +/-100 ms of an injected blink peak in the
semi-simulated design.  A candidate with `inj == 0` may still sit on
spontaneous activity, so it is an unmatched candidate as well.

The score is a ranking score in [0, 1]; it is NOT a posterior probability.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "event_reliability_20261219" / "out"
OUT = ROOT / "results" / "confidence_assessment_20261223"
SEED = 20261223
B_VIDEO = 2000
B_INJECT = 1000
TOL_MS = 100.0
BINS = [0.0, 0.43, 0.58, 0.70, 0.80, 0.90, 1.0000001]
BIN_LABELS = ["[0,0.43)", "[0.43,0.58)", "[0.58,0.70)", "[0.70,0.80)",
              "[0.80,0.90)", "[0.90,1.00]"]
THRESHOLDS = [0.30, 0.43, 0.50, 0.58, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
EPS = 1e-15


# ---------------------------------------------------------------------------
# basic statistics
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ramp(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def auroc(labels, scores) -> float:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(labels, scores) -> float:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    npos = int(y.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / npos
    prev = 0.0
    ap = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev) * p
        prev = r
    return float(ap)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(df, cluster, stat, *, B, seed):
    """Percentile interval from resampling whole clusters."""
    rng = np.random.default_rng(seed)
    keys = df[cluster].to_numpy()
    index = {k: np.flatnonzero(keys == k) for k in pd.unique(keys)}
    groups = [g for g in index.values() if len(g)]
    if len(groups) < 2:
        return (float("nan"), float("nan"), 0)
    values = []
    for _ in range(B):
        picks = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[i] for i in picks])
        v = stat(df.iloc[rows])
        if np.isfinite(v):
            values.append(v)
    if len(values) < 20:
        return (float("nan"), float("nan"), len(values))
    lo, hi = np.quantile(values, [0.025, 0.975])
    return (float(lo), float(hi), len(values))


def roc_points(y, s, max_points=400):
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.arange(1, len(ys) + 1) - tp
    tpr = tp / max(1, ys.sum())
    fpr = fp / max(1, (~ys).sum())
    tpr = np.r_[0.0, tpr]
    fpr = np.r_[0.0, fpr]
    if len(tpr) > max_points:
        idx = np.unique(np.linspace(0, len(tpr) - 1, max_points).astype(int))
        tpr, fpr = tpr[idx], fpr[idx]
    return fpr, tpr


def pr_points(y, s, max_points=400):
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    recall = tp / max(1, ys.sum())
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    if len(precision) > max_points:
        idx = np.unique(np.linspace(0, len(precision) - 1, max_points).astype(int))
        precision, recall = precision[idx], recall[idx]
    return recall, precision


def describe(values):
    q = np.quantile(values, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return dict(n=int(len(values)), mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                p0=float(q[0]), p05=float(q[1]), p25=float(q[2]), p50=float(q[3]),
                p75=float(q[4]), p95=float(q[5]), p100=float(q[6]))


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log = []

    def note(msg):
        print(msg, flush=True)
        log.append(msg)

    note(f"inputs: {INPUT.relative_to(ROOT)}")
    files = ["audit_video.csv", "audit_inject.csv", "video_results.csv",
             "injections.csv", "calibration.csv", "paired.csv", "by_pass.csv",
             "reliability.csv", "rank_auc.csv"]
    manifest = {name: sha256(INPUT / name) for name in files}
    audit = pd.read_csv(INPUT / "audit_video.csv", float_precision="round_trip")
    inject = pd.read_csv(INPUT / "audit_inject.csv", float_precision="round_trip")
    video = pd.read_csv(INPUT / "video_results.csv", float_precision="round_trip")
    injections = pd.read_csv(INPUT / "injections.csv", float_precision="round_trip")
    calibration = pd.read_csv(INPUT / "calibration.csv", float_precision="round_trip")

    audit["matched"] = audit["matched"].astype(int)
    audit["pass2"] = audit["pass2"].astype(int)
    audit["phase"] = np.where(audit["pass2"] == 1, "rescue", "seed")
    inject["inj"] = inject["inj"].astype(int)
    inject["primary"] = inject["primary"].astype(int)

    labels_total = (video[video.method == "A0"]
                    .set_index(["channel", "cohort"])["labels"].to_dict())
    note(f"video candidates: {len(audit)}  injections candidates: {len(inject)}")

    # ---------------- 1. score distributions ------------------------------
    dist = []
    for (ch, coh, phase), d in audit.groupby(["channel", "cohort", "phase"]):
        for cls, flag in (("matched", 1), ("unmatched", 0)):
            v = d.loc[d.matched == flag, "score"].to_numpy()
            if len(v):
                dist.append(dict(channel=int(ch), cohort=coh, phase=phase,
                                 label=cls, **describe(v)))
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        for cls, flag in (("matched", 1), ("unmatched", 0)):
            v = d.loc[d.matched == flag, "score"].to_numpy()
            dist.append(dict(channel=int(ch), cohort=coh, phase="all",
                             label=cls, **describe(v)))
    pd.DataFrame(dist).to_csv(OUT / "score_distributions.csv", index=False)

    # histograms
    hist = []
    for (ch, coh, phase), d in audit.groupby(["channel", "cohort", "phase"]):
        for cls, flag in (("matched", 1), ("unmatched", 0), ("all", -1)):
            dd = d if flag < 0 else d[d.matched == flag]
            counts, _ = np.histogram(dd.score, bins=BINS)
            for lab, n in zip(BIN_LABELS, counts):
                hist.append(dict(channel=int(ch), cohort=coh, phase=phase,
                                 label=cls, bin=lab, n=int(n),
                                 frac=float(n / max(1, len(dd)))))
    pd.DataFrame(hist).to_csv(OUT / "score_histograms.csv", index=False)

    # ---------------- 2. match rate per score interval --------------------
    rel = []
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        for phase_name, dd in (("all", d), ("seed", d[d.pass2 == 0]),
                               ("rescue", d[d.pass2 == 1])):
            cats = pd.cut(dd.score, bins=BINS, labels=BIN_LABELS, right=False)
            for lab in BIN_LABELS:
                sub = dd[cats == lab]
                n = len(sub)
                if n == 0:
                    continue
                k = int(sub.matched.sum())
                lo, hi = wilson(k, n)
                rel.append(dict(channel=int(ch), cohort=coh, phase=phase_name,
                                bin=lab, n=n, matched=k,
                                match_rate=(k / n if n else float("nan")),
                                ci_lo=lo, ci_hi=hi))
            n = len(dd)
            k = int(dd.matched.sum())
            lo, hi = wilson(k, n)
            rel.append(dict(channel=int(ch), cohort=coh, phase=phase_name,
                            bin="all", n=n, matched=k,
                            match_rate=(k / n if n else float("nan")),
                            ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rel).to_csv(OUT / "reliability_bins.csv", index=False)

    # ---------------- 3. ROC / AUROC and PR / AUPRC ------------------------
    roc_summary, pr_summary = [], []
    roc_curve_rows, pr_curve_rows = [], []
    groups = []
    for (ch, coh), base in audit.groupby(["channel", "cohort"]):
        groups.extend([((ch, coh, "all"), base),
                       ((ch, coh, "seed"), base[base.pass2 == 0]),
                       ((ch, coh, "rescue"), base[base.pass2 == 1])])
    for (ch, coh, phase), d in groups:
        y = d.matched.to_numpy()
        s = d.score.to_numpy()
        auc = auroc(y, s)
        lo, hi, nb = cluster_bootstrap(
            d, "session",
            lambda z: auroc(z.matched.to_numpy(), z.score.to_numpy()),
            B=B_VIDEO, seed=SEED + int(ch) * 10 + (0 if coh == "Natural" else 1))
        ap = average_precision(y, s)
        ap_lo, ap_hi, _ = cluster_bootstrap(
            d, "session",
            lambda z: average_precision(z.matched.to_numpy(), z.score.to_numpy()),
            B=B_VIDEO, seed=SEED + 100 + int(ch) * 10)
        roc_summary.append(dict(channel=int(ch), cohort=coh, phase=phase,
                                n=len(d), n_pos=int(y.sum()), prev=float(y.mean()),
                                auroc=auc, auroc_lo=lo, auroc_hi=hi,
                                auprc=ap, auprc_lo=ap_lo, auprc_hi=ap_hi,
                                n_boot=nb))
        pr_summary.append(dict(channel=int(ch), cohort=coh, phase=phase,
                               n=len(d), n_pos=int(y.sum()), prev=float(y.mean()),
                               auprc=ap, auprc_lo=ap_lo, auprc_hi=ap_hi,
                               n_boot=nb))
        fpr, tpr = roc_points(y, s)
        rec, prec = pr_points(y, s)
        for a, b in zip(fpr, tpr):
            roc_curve_rows.append(dict(channel=int(ch), cohort=coh, phase=phase,
                                       fpr=float(a), tpr=float(b)))
        for a, b in zip(rec, prec):
            pr_curve_rows.append(dict(channel=int(ch), cohort=coh, phase=phase,
                                      recall=float(a), precision=float(b)))
    pd.DataFrame(roc_summary).to_csv(OUT / "roc_summary.csv", index=False)
    pd.DataFrame(pr_summary).to_csv(OUT / "pr_summary.csv", index=False)
    pd.DataFrame(roc_curve_rows).to_csv(OUT / "roc_curves.csv", index=False)
    pd.DataFrame(pr_curve_rows).to_csv(OUT / "pr_curves.csv", index=False)

    # ---------------- 4. thresholds: P / R / F1 ---------------------------
    thr_rows = []
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        n_labels = int(labels_total[(int(ch), coh)])
        for t in THRESHOLDS:
            kept = d.score >= t
            tp = int((kept & (d.matched == 1)).sum())
            fp = int((kept & (d.matched == 0)).sum())
            fn = n_labels - tp
            precision = tp / (tp + fp) if (tp + fp) else float("nan")
            recall = tp / n_labels
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall > 0 else 0.0)
            p_lo, p_hi = wilson(tp, tp + fp)
            r_lo, r_hi = wilson(tp, n_labels)
            thr_rows.append(dict(channel=int(ch), cohort=coh, threshold=t,
                                 kept=int(tp + fp), tp=tp, fp=fp, fn=int(fn),
                                 precision=precision, p_lo=p_lo, p_hi=p_hi,
                                 recall=recall, r_lo=r_lo, r_hi=r_hi, f1=f1))
    pd.DataFrame(thr_rows).to_csv(OUT / "threshold_metrics.csv", index=False)

    # ---------------- 5. operating points (validate against video_results) -
    methods = {
        "A0": lambda d: np.ones(len(d), bool),
        "Gate": lambda d: (d.decision == "keep").to_numpy(),
        "Gain": lambda d: (d.gain_if_kept > 0).to_numpy(),
        "Full": lambda d: (d.factor > 0).to_numpy(),
        "Guard": lambda d: (d.guard_gain > 0).to_numpy(),
        "V2": lambda d: (d.gain2 > 0).to_numpy(),
        "V2Gate": lambda d: (d.status2 == "keep").to_numpy(),
        "P2Only": lambda d: ((d.pass2 == 0) | (d.decision == "keep")).to_numpy(),
    }
    op_rows = []
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        n_labels = int(labels_total[(int(ch), coh)])
        for name, fn in methods.items():
            keep = fn(d)
            tp = int((keep & (d.matched == 1)).sum())
            fp = int((keep & (d.matched == 0)).sum())
            precision = tp / (tp + fp) if (tp + fp) else float("nan")
            recall = tp / n_labels
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall > 0 else 0.0)
            ref = video[(video.channel == ch) & (video.cohort == coh)
                        & (video.method == name)]
            ref_tp = int(ref.tp.iloc[0]) if len(ref) else None
            ref_pred = int(ref.pred.iloc[0]) if len(ref) else None
            ref_f1 = float(ref.F1.iloc[0]) if len(ref) else None
            op_rows.append(dict(channel=int(ch), cohort=coh, method=name,
                                pred=int(tp + fp), tp=tp, fp=fp,
                                precision=precision, recall=recall, f1=f1,
                                archived_pred=ref_pred, archived_tp=ref_tp,
                                archived_f1=ref_f1,
                                exact_match=int(ref is not None
                                                and tp == ref_tp
                                                and tp + fp == ref_pred)))
    pd.DataFrame(op_rows).to_csv(OUT / "operating_points_check.csv", index=False)

    # ---------------- 6. component-wise discrimination ---------------------
    components = ["amplitude", "baseline", "temporal", "shape_score",
                  "consensus", "score"]
    comp_rows = []
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        y = d.matched.to_numpy()
        for c in components:
            comp_rows.append(dict(channel=int(ch), cohort=coh, component=c,
                                  auc=auroc(y, d[c].to_numpy())))
        # raw diagnostic quantities (higher-is-better where applicable)
        for c in ["z", "env", "loc", "bar", "swt", "gauss", "loo", "votes"]:
            comp_rows.append(dict(channel=int(ch), cohort=coh, component=c,
                                  auc=auroc(y, d[c].to_numpy())))
        for c in ["slope", "noise"]:
            comp_rows.append(dict(channel=int(ch), cohort=coh, component=c,
                                  auc=auroc(y, -d[c].to_numpy())))
    pd.DataFrame(comp_rows).to_csv(OUT / "component_auc.csv", index=False)

    # ---------------- 7. injected-blink ROC / AUPRC ------------------------
    inj_rows = []
    inj_groups = [("all", inject)]
    for src, d in inject.groupby("src"):
        inj_groups.append((f"src={src}", d))
    for name, d in inj_groups:
        y = d.inj.to_numpy()
        s = d.score.to_numpy()
        lo, hi, nb = cluster_bootstrap(
            d, "bg",
            lambda z: auroc(z.inj.to_numpy(), z.score.to_numpy()),
            B=B_INJECT, seed=SEED + 300)
        ap = average_precision(y, s)
        ap_lo, ap_hi, _ = cluster_bootstrap(
            d, "bg",
            lambda z: average_precision(z.inj.to_numpy(), z.score.to_numpy()),
            B=B_INJECT, seed=SEED + 400)
        inj_rows.append(dict(group=name, n=len(d), n_pos=int(y.sum()),
                             prev=float(y.mean()), auroc=auroc(y, s),
                             auroc_lo=lo, auroc_hi=hi, auprc=ap,
                             auprc_lo=ap_lo, auprc_hi=ap_hi, n_boot=nb))
    pd.DataFrame(inj_rows).to_csv(OUT / "injection_roc.csv", index=False)

    # injection score bins (primary injection events only: known single blink)
    inj_bins = []
    for lab, lo, hi in zip(BIN_LABELS, BINS[:-1], BINS[1:]):
        sub = inject[(inject.score >= lo) & (inject.score < hi)]
        if len(sub) == 0:
            continue
        k = int(sub.inj.sum())
        clo, chi = wilson(k, len(sub))
        inj_bins.append(dict(bin=lab, n=len(sub), injected=k,
                             rate=k / len(sub), ci_lo=clo, ci_hi=chi,
                             primary_rate=float(sub.primary.mean()),
                             oracle_median=float(sub.loc[sub.inj == 1, "oracle"].median())
                             if (sub.inj == 1).any() else float("nan")))
    pd.DataFrame(inj_bins).to_csv(OUT / "injection_score_bins.csv", index=False)

    # ---------------- 8. confidence vs subtraction strength ----------------
    grid = np.round(np.arange(0, 1.0001, 0.01), 2)
    gain_rows = []
    for q in grid:
        seed_g = 0.25 + 0.75 * ramp(q, 0.43, 0.80)
        rescue_g = min(seed_g, 0.85)
        guard_seed = 0.0 if q < 0.43 else 0.50 + 0.50 * ramp(q, 0.43, 0.58)
        guard_rescue = (0.25 + 0.25 * ramp(q, 0.65, 0.90)) if q >= 0.65 else 0.0
        gain_rows.append(dict(score=float(q),
                              gate_keep=int(q >= 0.43),
                              gain_seed=seed_g, gain_rescue=rescue_g,
                              guard_seed=guard_seed,
                              guard_rescue=guard_rescue))
    pd.DataFrame(gain_rows).to_csv(OUT / "policy_gain_curve.csv", index=False)

    obs = []
    for phase in ("seed", "rescue", "all"):
        dd = audit if phase == "all" else audit[audit.phase == phase]
        for lab, lo, hi in zip(BIN_LABELS, BINS[:-1], BINS[1:]):
            sub = dd[(dd.score >= lo) & (dd.score < hi)]
            if len(sub) == 0:
                continue
            obs.append(dict(phase=phase, bin=lab, n=len(sub),
                            guard_gain_mean=float(sub.guard_gain.mean()),
                            guard_gain_median=float(sub.guard_gain.median()),
                            factor_mean=float(sub.factor.mean()),
                            gain_if_kept_mean=float(sub.gain_if_kept.mean()),
                            matched=float(sub.matched.mean())))
    pd.DataFrame(obs).to_csv(OUT / "observed_gain_bins.csv", index=False)

    att = []
    pos = inject[inject.inj == 1]
    for lab, lo, hi in zip(BIN_LABELS, BINS[:-1], BINS[1:]):
        sub = pos[(pos.score >= lo) & (pos.score < hi)]
        if len(sub) == 0:
            continue
        att.append(dict(bin=lab, n=len(sub),
                        oracle_mean=float(sub.oracle.mean()),
                        oracle_median=float(sub.oracle.median()),
                        oracle_p25=float(sub.oracle.quantile(0.25)),
                        oracle_p75=float(sub.oracle.quantile(0.75)),
                        improve_mean=float(sub.improve.mean()),
                        primary_fraction=float(sub.primary.mean())))
    pd.DataFrame(att).to_csv(OUT / "injection_alignment_by_score.csv", index=False)

    # ---------------- 9. method ablation summaries -------------------------
    vid = video.copy()
    vid["op"] = vid["method"]
    vid_cols = ["channel", "cohort", "method", "labels", "pred", "tp",
                "unmatched", "precision", "recall", "F1", "off_pct",
                "off_rms", "attn"]
    vid[vid_cols].to_csv(OUT / "method_summary_video.csv", index=False)

    inj_method = []
    for name, d in injections.groupby("method"):
        if name == "Raw":
            pass
        inj_method.append(dict(method=name, n_conditions=len(d),
                               accepted_mean=float(d.accepted.mean()),
                               detected_mean=float(d.detected.mean()),
                               hit_rate=float(d.hit.mean()) if d.hit.notna().any() else float("nan"),
                               rrmse_mean=float(d.rrmse.mean()),
                               off_mean=float(d.off.mean()),
                               off_rmse_mean=float(d.off_rmse.mean()),
                               center_mean=float(d.center.mean()) if d.center.notna().any() else float("nan"),
                               low_mean=float(d.low.mean()) if d.low.notna().any() else float("nan"),
                               pct_changed_mean=float(d.pct.mean())))
    pd.DataFrame(inj_method).to_csv(OUT / "method_summary_injection.csv", index=False)

    # ---------------- 10. calibration diagnostics --------------------------
    cal_rows = []
    for (ch, coh, phase, pred), d in calibration.groupby(
            ["channel", "cohort", "phase", "predictor"]):
        cal_rows.append(dict(channel=int(ch), cohort=coh, phase=phase,
                             predictor=pred, n=int(d.n.iloc[0]),
                             observed=float(d.observed.iloc[0]),
                             mean_pred=float(d.mean_pred.iloc[0]),
                             brier=float(d.brier.iloc[0]),
                             ece10=float(d.ece10.iloc[0])))
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_summary.csv", index=False)

    # raw-score calibration check (matches calibration.csv 'score' rows)
    cal_check = []
    for (ch, coh), d in audit.groupby(["channel", "cohort"]):
        y = d.matched.to_numpy()
        q = d.score.to_numpy()
        ece = 0.0
        for i in range(10):
            mask = np.minimum(9, np.floor(10 * q).astype(int)) == i
            if mask.any():
                ece += abs((q[mask] - y[mask]).sum()) / len(q)
        cal_check.append(dict(channel=int(ch), cohort=coh, n=len(d),
                              observed=float(y.mean()),
                              brier=float(np.mean((q - y) ** 2)), ece10=float(ece)))
    pd.DataFrame(cal_check).to_csv(OUT / "raw_score_calibration.csv", index=False)

    # ---------------- summary ----------------------------------------------
    summary = {
        "seed": SEED,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "input_sha256": manifest,
        "tolerance_ms": TOL_MS,
        "matching": "one-to-one Hungarian assignment, peak distance <= 20 samples at 200 Hz",
        "note": "matched/unmatched are annotation-based labels; unmatched is not asserted to be a physiological false positive.",
        "video": {
            "candidates": int(len(audit)),
            "matched": int(audit.matched.sum()),
            "auroc": {
                f"ch{int(r.channel)}_{r.cohort}_{r.phase}": float(r.auroc)
                for r in pd.DataFrame(roc_summary).itertuples()
            },
        },
        "runtime_s": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")

    note(f"wrote {OUT}")
    note(f"elapsed {summary['runtime_s']} s")


if __name__ == "__main__":
    main()
