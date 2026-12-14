#!/usr/bin/env python3
"""Extended Data Fig. 1: faithfulness of the eight neuroscience analyses, per game and on average.

Pure read of the committed records (via extended_data/make_ed_tables.py): bars are the
per-method mean faithfulness over games (the values of Extended Data Table 1), whiskers the 95%
percentile interval from 2,000 resamples of games (compare/out/leaderboard_ci.csv), dots the
per-game values. Colours follow Fig. 2. No title, banner or footer: the legend carries the text.

Run from the repository root:
  python3 xai_paper/xai_2_interpretability/paper/figures/ed_fig1_neuroscience.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed_fig_common as C  # noqa: E402

OUT_PDF = os.path.join(C.HERE, "ed_fig1_neuroscience.pdf")
WRAP = {"Whole-state recording": "Whole-state\nrecording", "Single-unit lesions": "Single-unit\nlesions",
        "Dimension reduction": "Dimension\nreduction", "Local field potentials": "Local field\npotentials",
        "Spike-word correlations": "Spike-word\ncorrelations", "Tuning curves": "Tuning\ncurves",
        "Granger causality": "Granger\ncausality", "Connectomics": "Connectomics"}


def main():
    ed, fp, pg, ci, trad = C.load_data()
    methods = C.methods_of(ed, ci, fp, "phaseA_kording")
    bad = []
    C.check(len(methods) == 8, f"expected 8 analyses, got {len(methods)}", bad)

    plt.rcParams.update(C.STYLE)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, m in enumerate(methods):
        F = fp[m]["F"]
        lo, hi = float(ci[m]["ci_lo"]), float(ci[m]["ci_hi"])
        games = pg[m]["all"]
        vals = [games[g] for g in sorted(games)]
        C.check(abs(sum(vals) / len(vals) - F) < 1e-12, f"{m}: per-game mean != table mean", bad)
        C.check(len(vals) == int(ci[m]["n_games"]), f"{m}: games {len(vals)} != {ci[m]['n_games']}", bad)
        C.check(lo - 1e-4 <= F <= hi + 1e-4, f"{m}: mean outside its interval", bad)
        colour = C.TRAD_COLOR[trad[m]]
        ax.bar(i, F, width=0.62, color=colour, alpha=0.85, edgecolor="none", zorder=2)
        ax.errorbar(i, F, yerr=[[F - lo], [hi - F]], fmt="none", ecolor="#1a1a1a", elinewidth=1.0,
                    capsize=3, zorder=4)
        for dx, v in zip(C.jitter(len(vals)), vals):  # games in alphabetical order
            ax.plot(i + dx, v, "o", ms=2.2, color="#1a1a1a", alpha=0.35, mew=0, zorder=3)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([f"{WRAP[ed.NAMES[m]]}\n(n = {len(pg[m]['all'])})" for m in methods], fontsize=7.4)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(0, 1.04)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylabel("Faithfulness (0 = no agreement, 1 = exact)")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    present = [t for t in C.TRAD_ORDER if t in {trad[m] for m in methods}]
    handles = [Patch(facecolor=C.TRAD_COLOR[t], alpha=0.85, label=C.TRAD_LABEL[t]) for t in present]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              fontsize=7.0, ncol=2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.21)
    fig.savefig(OUT_PDF)

    if bad:
        print("SELF-CHECK FAILED:", bad)
        sys.exit(1)
    print(f"SELF-CHECK PASS: 8 analyses, bars = Extended Data Table 1 means, n per method from the "
          f"records; wrote {os.path.relpath(OUT_PDF, C.REPO)}")


if __name__ == "__main__":
    main()
