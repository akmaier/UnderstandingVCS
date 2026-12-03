"""Figure for the Paper-1 gradient-calibration study (TMLR manuscript).

Reads results/p1_gradcal/scores_boundary.json (analyze.py --boundary, 30 scenes of
10 games) and writes jutari_paper/tmlr/figures/p1_gradcal.pdf (+ .png):
  (a-c) pooled recall, precision and unit-exactness vs. horizon H for plain SOFT-STE,
        interior + boundary (one-sided interior, section 3) and exact differences +
        boundary (shadow interior, section 5);
  (d)   per-game recall at H=64 for SOFT-STE and exact differences + boundary.

  python3 tools/p1_gradient_calibration/plot_study.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCORES = REPO / "results/p1_gradcal/scores_boundary.json"
OUT = REPO / "jutari_paper/tmlr/figures/p1_gradcal.pdf"
# categorical slots in fixed order (validated palette), markers as secondary encoding
# (address relaxation is reported in the text; three series keep the palette all-pairs safe)
METHODS = [("SOFT-STE T=0", "SOFT-STE", "#257de0", "o"),
           ("shadow + boundary", "exact differences + boundary", "#f47230", "s"),
           ("interior + boundary", "one-sided interior + boundary", "#00b894", "D")]
NAMES = {"montezuma_revenge": "Montezuma", "elevator_action": "Elevator Action",
         "space_invaders": "Space Invaders", "road_runner": "Road Runner",
         "ms_pacman": "Ms. Pac-Man"}


def main() -> int:
    rows = json.loads(SCORES.read_text())["rows"]
    pooled = defaultdict(lambda: defaultdict(int))
    game = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for f in ("S", "G", "SG", "S1", "unit"):
            pooled[(r["method"], r["H"])][f] += r[f]
            if r["H"] == 64:
                game[(r["method"], r["game"])][f] += r[f]
    Hs = sorted({r["H"] for r in rows})
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig = plt.figure(figsize=(6.8, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.2], hspace=0.6, wspace=0.35)
    panels = [("SG", "S", "(a) recall", (0, 70)), ("SG", "G", "(b) precision", (60, 101)),
              ("unit", "S1", "(c) unit-exact", (0, 60))]
    for i, (num, den, title, ylim) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        for key, lab, col, mk in METHODS:
            y = [100 * pooled[(key, H)][num] / pooled[(key, H)][den] for H in Hs]
            ax.plot(Hs, y, color=col, marker=mk, ms=4, lw=1.5, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Hs, [str(h) for h in Hs])
        ax.set_xlabel("horizon $H$ (frames)")
        ax.set_ylabel("%")
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    ax = fig.add_subplot(gs[1, :])
    best = METHODS[1][0]
    games = sorted({g for (_, g) in game},
                   key=lambda g: game[(best, g)]["SG"] / game[(best, g)]["S"])
    for j, (key, lab, col, _) in enumerate([METHODS[0], METHODS[1]]):
        y = [100 * game[(key, g)]["SG"] / game[(key, g)]["S"] for g in games]
        x = [i + (j - 0.5) * 0.28 for i in range(len(games))]
        ax.bar(x, y, width=0.26, color=col, label=lab)
    ax.set_xticks(range(len(games)),
                  [NAMES.get(g, g.replace("_", " ").title()) for g in games],
                  rotation=30, ha="right")
    ax.set_ylabel("recall at $H=64$ (%)")
    ax.set_title("(d) per game, $H=64$ (3 scenes pooled)", loc="left", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, loc="upper left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
