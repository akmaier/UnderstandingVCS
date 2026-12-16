#!/usr/bin/env python3
"""Extended Data Fig. 1: faithfulness of the attribution methods by output type (a) and of the
mechanistic methods (b), per game and on average.

Pure read of the committed records (via extended_data/make_ed_tables.py): bars are means over
games (the values of Extended Data Tables 2 and 3), dots per-game values, whiskers in b the 95%
percentile interval from 2,000 resamples of games (compare/out/leaderboard_ci.csv). Colours follow
Fig. 2. No title, banner or footer: the legend carries the text.

Run from the repository root:
  python3 xai_paper/xai_2_interpretability/paper/figures/ed_fig1_attribution_mechanistic.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed_fig_common as C  # noqa: E402

OUT_PDF = os.path.join(C.HERE, "ed_fig1_attribution_mechanistic.pdf")
WRAP = {"Interchange interventions with alignment search": "Interchange\ninterventions with\nalignment search",
        "Linear probing with control tasks": "Linear probing\nwith control tasks",
        "On-distribution counterfactual": "On-distribution\ncounterfactual",
        "Guided backpropagation": "Guided\nbackpropagation", "Gradient times input": "Gradient\ntimes input",
        "Integrated gradients": "Integrated\ngradients", "Expected gradients": "Expected\ngradients",
        "Extremal perturbation": "Extremal\nperturbation", "Automated circuit discovery": "Automated circuit\ndiscovery"}


def label(ed, m):
    name = ed.NAMES[m]
    return WRAP.get(name, name)


def dots(ax, y, vals):
    for dy, v in zip(C.jitter(len(vals), 0.22), vals):  # games in alphabetical order
        ax.plot(v, y + dy, "o", ms=1.8, color="#1a1a1a", alpha=0.30, mew=0, zorder=3)


def main():
    ed, fp, pg, ci, trad = C.load_data()
    attr = C.methods_of(ed, ci, fp, "phaseB_attribution")
    mech = C.methods_of(ed, ci, fp, "phaseC_mechanistic")
    bad = []
    C.check(len(attr) == 12 and len(mech) == 10, f"expected 12 and 10 methods: {len(attr)}, {len(mech)}", bad)

    plt.rcParams.update(C.STYLE)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 4.9), gridspec_kw={"width_ratios": [1, 1]})

    # a: attribution methods, value output (light) and position output (solid)
    h = 0.36
    for i, m in enumerate(attr):
        y = len(attr) - 1 - i
        colour = C.TRAD_COLOR[trad[m]]
        for key, off, alpha in (("content", +h / 2, 0.40), ("position", -h / 2, 0.95)):
            games = pg[m][key]
            vals = [games[g] for g in sorted(games)]
            mean = fp[m]["Fv" if key == "content" else "Fp"]
            C.check(abs(sum(vals) / len(vals) - mean) < 1e-12, f"{m} {key}: per-game mean != table", bad)
            C.check(len(vals) == 44, f"{m} {key}: {len(vals)} games", bad)
            ax_a.barh(y + off, mean, height=h, color=colour, alpha=alpha, edgecolor="none", zorder=2)
            dots(ax_a, y + off, vals)
    ax_a.set_yticks(range(len(attr)))
    ax_a.set_yticklabels([label(ed, m) for m in reversed(attr)], fontsize=7.4)
    ax_a.set_xlim(0, 1.0)
    ax_a.set_xlabel("Faithfulness (0 = no agreement, 1 = exact)")
    ax_a.xaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    ax_a.tick_params(axis="y", length=0)
    ax_a.text(-0.02, 1.01, "a", transform=ax_a.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
    out_handles = [Patch(facecolor="#7f7f7f", alpha=0.40, label="value output"),
                   Patch(facecolor="#7f7f7f", alpha=0.95, label="position output")]

    # b: mechanistic methods, mean over all records with 95% interval
    for i, m in enumerate(mech):
        y = len(mech) - 1 - i
        F = fp[m]["F"]
        lo, hi = float(ci[m]["ci_lo"]), float(ci[m]["ci_hi"])
        games = pg[m]["all"]
        vals = [games[g] for g in sorted(games)]
        C.check(abs(sum(vals) / len(vals) - F) < 1e-12, f"{m}: per-game mean != table", bad)
        C.check(len(vals) == int(ci[m]["n_games"]), f"{m}: games {len(vals)} != {ci[m]['n_games']}", bad)
        colour = C.TRAD_COLOR[trad[m]]
        ax_b.barh(y, F, height=0.6, color=colour, alpha=0.85, edgecolor="none", zorder=2)
        ax_b.errorbar(F, y, xerr=[[F - lo], [hi - F]], fmt="none", ecolor="#1a1a1a", elinewidth=1.0,
                      capsize=2.5, zorder=4)
        dots(ax_b, y, vals)
    ax_b.set_yticks(range(len(mech)))
    ax_b.set_yticklabels([label(ed, m) for m in reversed(mech)], fontsize=7.4)
    ax_b.set_xlim(0, 1.0)
    ax_b.set_xlabel("Faithfulness (0 = no agreement, 1 = exact)")
    ax_b.xaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    ax_b.tick_params(axis="y", length=0)
    ax_b.text(-0.02, 1.01, "b", transform=ax_b.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")

    present = [t for t in C.TRAD_ORDER if t in {trad[m] for m in attr + mech}]
    handles = [Patch(facecolor=C.TRAD_COLOR[t], alpha=0.85, label=C.TRAD_LABEL[t]) for t in present]
    fig.legend(handles=handles + out_handles, loc="lower center", ncol=3, frameon=False, fontsize=7.0,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.96, bottom=0.22, wspace=0.62)  # read-through fix 2026-12-16: clear of panel a
    fig.savefig(OUT_PDF)

    if bad:
        print("SELF-CHECK FAILED:", bad)
        sys.exit(1)
    print(f"SELF-CHECK PASS: 12 attribution (value and position, 44 games each) and 10 mechanistic "
          f"methods, bars = Extended Data Tables 2 and 3; wrote {os.path.relpath(OUT_PDF, C.REPO)}")


if __name__ == "__main__":
    main()
