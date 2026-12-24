"""Render SUMMARY.md from the confidence-assessment tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "confidence_assessment_20261223"


def md(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        values = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                values.append(fmt.get(c, "{:.3f}").format(v))
            else:
                values.append(str(v))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    dist = pd.read_csv(RES / "score_distributions.csv")
    roc = pd.read_csv(RES / "roc_summary.csv")
    rel = pd.read_csv(RES / "reliability_bins.csv")
    thr = pd.read_csv(RES / "threshold_metrics.csv")
    comp = pd.read_csv(RES / "component_auc.csv")
    inj = pd.read_csv(RES / "injection_roc.csv")
    vid = pd.read_csv(RES / "method_summary_video.csv")
    cal = pd.read_csv(RES / "raw_score_calibration.csv")
    gain = pd.read_csv(RES / "observed_gain_bins.csv")
    op = pd.read_csv(RES / "operating_points_check.csv")

    out = []
    out.append("# Event-level reliability score: re-analysis summary")
    out.append("")
    out.append("Generated from the archived 2026-12-19 per-event tables. "
               "The score Q is a ranking score, not a calibrated probability. "
               "`matched` / `unmatched` are annotation-based labels; unmatched "
               "candidates are not asserted to be physiological false positives.")
    out.append("")

    out.append("## 1. Score distributions (phase = all)")
    out.append("")
    sub = dist[dist.phase == "all"].copy()
    out.append(md(sub, ["channel", "cohort", "label", "n", "mean", "sd", "p05",
                        "p50", "p95"],
                  fmt={"mean": "{:.3f}", "sd": "{:.3f}", "p05": "{:.3f}",
                       "p50": "{:.3f}", "p95": "{:.3f}", "n": "{:.0f}"}))
    out.append("")

    out.append("## 2. AUROC / AUPRC with 95% cluster-bootstrap intervals")
    out.append("")
    out.append(md(roc, ["channel", "cohort", "phase", "n", "n_pos", "auroc",
                        "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi"],
                  fmt={"auroc": "{:.3f}", "auroc_lo": "{:.3f}", "auroc_hi": "{:.3f}",
                       "auprc": "{:.3f}", "auprc_lo": "{:.3f}", "auprc_hi": "{:.3f}",
                       "n": "{:.0f}", "n_pos": "{:.0f}"}))
    out.append("")

    out.append("## 3. Match rate per score interval")
    out.append("")
    sub = rel[(rel.phase == "all") & (rel.bin != "all")].copy()
    out.append(md(sub, ["channel", "cohort", "bin", "n", "matched", "match_rate",
                        "ci_lo", "ci_hi"],
                  fmt={"match_rate": "{:.3f}", "ci_lo": "{:.3f}", "ci_hi": "{:.3f}",
                       "n": "{:.0f}", "matched": "{:.0f}"}))
    out.append("")

    out.append("## 4. Precision / recall / F1 at score thresholds")
    out.append("")
    for ch in (1, 2):
        for cohort in ("Natural", "Guided"):
            sub = thr[(thr.channel == ch) & (thr.cohort == cohort)]
            out.append(f"### channel {ch}, {cohort}")
            out.append("")
            out.append(md(sub, ["threshold", "kept", "tp", "fp", "fn", "precision",
                                "recall", "f1"],
                          fmt={"threshold": "{:.2f}", "precision": "{:.3f}",
                               "recall": "{:.3f}", "f1": "{:.3f}"}))
            out.append("")

    out.append("## 5. Component discrimination (AUROC, matched vs unmatched)")
    out.append("")
    sub = comp[comp.channel == 1].pivot(index="component", columns="cohort",
                                        values="auc").reset_index()
    out.append(md(sub, ["component", "Natural", "Guided"],
                  fmt={"Natural": "{:.3f}", "Guided": "{:.3f}"}))
    out.append("")

    out.append("## 6. Injection design (known injected vs other candidates)")
    out.append("")
    out.append(md(inj, ["group", "n", "n_pos", "prev", "auroc", "auroc_lo",
                        "auroc_hi", "auprc", "auprc_lo", "auprc_hi"],
                  fmt={"prev": "{:.3f}", "auroc": "{:.3f}", "auroc_lo": "{:.3f}",
                       "auroc_hi": "{:.3f}", "auprc": "{:.3f}", "auprc_lo": "{:.3f}",
                       "auprc_hi": "{:.3f}", "n": "{:.0f}", "n_pos": "{:.0f}"}))
    out.append("")

    out.append("## 7. Method ablation on the video-labelled cohort")
    out.append("")
    out.append(md(vid, ["channel", "cohort", "method", "pred", "tp", "precision",
                        "recall", "F1", "off_pct", "off_rms", "attn"],
                  fmt={"precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}",
                       "off_pct": "{:.2f}", "off_rms": "{:.2f}", "attn": "{:.3f}",
                       "pred": "{:.0f}", "tp": "{:.0f}"}))
    out.append("")

    out.append("## 8. Score and subtraction strength (Guard operating point)")
    out.append("")
    sub = gain[gain.phase == "all"].copy()
    out.append(md(sub, ["bin", "n", "guard_gain_mean", "guard_gain_median",
                        "factor_mean", "matched"],
                  fmt={"guard_gain_mean": "{:.3f}", "guard_gain_median": "{:.3f}",
                       "factor_mean": "{:.3f}", "matched": "{:.3f}", "n": "{:.0f}"}))
    out.append("")

    out.append("## 9. Calibration diagnostics (raw score)")
    out.append("")
    out.append(md(cal, ["channel", "cohort", "n", "observed", "brier", "ece10"],
                  fmt={"observed": "{:.3f}", "brier": "{:.4f}", "ece10": "{:.4f}",
                       "n": "{:.0f}"}))
    out.append("")
    out.append("Lower Brier/ECE is better. The raw score is not calibrated; see "
               "`results/event_reliability_20261219/out/calibration.csv` for "
               "leave-one-subject-out binned diagnostics.")
    out.append("")

    ok = op.exact_match.sum() == len(op)
    out.append("## Reproducibility check")
    out.append("")
    out.append(f"All {len(op)} audited operating points reproduce the archived "
               f"`video_results.csv`: **{ok}**.")
    out.append("")
    (RES / "SUMMARY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", RES / "SUMMARY.md")


if __name__ == "__main__":
    main()
