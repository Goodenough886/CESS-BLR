"""Candidate figure for the event-level confidence assessment."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "confidence_assessment_20261223"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

INK = "#1f2937"
C_MATCH = "#2563eb"
C_UNMATCH = "#9ca3af"
C_ROC = ["#2563eb", "#dc2626"]


def main():
    audit = pd.read_csv(ROOT / "results" / "event_reliability_20261219" / "out" / "audit_video.csv")
    roc = pd.read_csv(RES / "roc_summary.csv")
    pr = pd.read_csv(RES / "pr_summary.csv")
    rel = pd.read_csv(RES / "reliability_bins.csv")
    roc_curves = pd.read_csv(RES / "roc_curves.csv")
    pr_curves = pd.read_csv(RES / "pr_curves.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6))
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK,
                         "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK})

    # (a) score distribution, natural channel 1
    ax = axes[0, 0]
    d = audit[(audit.channel == 1) & (audit.cohort == "Natural")]
    bins = np.linspace(0, 1, 26)
    ax.hist(d.loc[d.matched == 1, "score"], bins=bins, density=True,
            color=C_MATCH, alpha=0.75, label="matched (n=1266)")
    ax.hist(d.loc[d.matched == 0, "score"], bins=bins, density=True,
            color=C_UNMATCH, alpha=0.65, label="unmatched (n=130)")
    ax.set_xlabel("event score Q")
    ax.set_ylabel("density")
    ax.set_title("(a) Score distribution, natural task, channel 1", loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.2)

    # (b) match rate per score interval
    ax = axes[0, 1]
    r = rel[(rel.channel == 1) & (rel.cohort == "Natural") & (rel.phase == "all")
            & (rel.bin != "all")].copy()
    x = np.arange(len(r))
    ax.errorbar(x, r.match_rate, yerr=[r.match_rate - r.ci_lo, r.ci_hi - r.match_rate],
                fmt="o-", color=C_MATCH, capsize=3, lw=1.6, ms=4)
    ax.set_xticks(x)
    ax.set_xticklabels(r.bin, rotation=20, ha="right", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("matched fraction")
    ax.set_title("(b) Match rate per score interval", loc="left")
    ax.grid(alpha=0.2)

    # (c) ROC
    ax = axes[1, 0]
    for k, (ch, coh) in enumerate([(1, "Natural"), (1, "Guided")]):
        c = roc_curves[(roc_curves.channel == ch) & (roc_curves.cohort == coh)
                       & (roc_curves.phase == "all")]
        row = roc[(roc.channel == ch) & (roc.cohort == coh) & (roc.phase == "all")].iloc[0]
        ax.plot(c.fpr, c.tpr, color=C_ROC[k], lw=1.7,
                label=f"{coh} (AUROC {row.auroc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=1)
    ax.set_xlabel("unmatched fraction (1 - specificity)")
    ax.set_ylabel("matched fraction (sensitivity)")
    ax.set_title("(c) ROC (matched vs unmatched), channel 1, all events", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.2)

    # (d) precision-recall
    ax = axes[1, 1]
    for k, (ch, coh) in enumerate([(1, "Natural"), (1, "Guided")]):
        c = pr_curves[(pr_curves.channel == ch) & (pr_curves.cohort == coh)
                      & (pr_curves.phase == "all")]
        row = pr[(pr.channel == ch) & (pr.cohort == coh) & (pr.phase == "all")].iloc[0]
        ax.plot(c.recall, c.precision, color=C_ROC[k], lw=1.7,
                label=f"{coh} (AUPRC {row.auprc:.3f})")
    ax.set_xlabel("matched fraction of annotations (recall)")
    ax.set_ylabel("matched fraction of kept candidates (precision)")
    ax.set_ylim(0, 1.02)
    ax.set_title("(d) Precision-recall, channel 1, all events", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / "Confidence_Assessment.png", dpi=600)
    fig.savefig(OUT / "Confidence_Assessment.pdf")
    plt.close(fig)
    print("wrote", OUT / "Confidence_Assessment.png")


if __name__ == "__main__":
    main()
