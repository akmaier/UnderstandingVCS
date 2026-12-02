"""Figure for the Paper-1 gradient-calibration study (TMLR manuscript).

Reads results/p1_gradcal/scores.json (analyze.py) and writes
jutari_paper/tmlr/figures/p1_gradcal.pdf:
  (a-c) pooled recall, precision and sign agreement vs. horizon H for plain
        SOFT-STE (alpha=10, T=0) and address relaxation (alpha=10, T=1);
  (d)   per-game recall at H=64 for the same two settings.
alpha = 3 and 30 at T=0 score identically to alpha = 10 and are not drawn.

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
SCORES = REPO / "results/p1_gradcal/scores.json"
OUT = REPO / "jutari_paper/tmlr/figures/p1_gradcal.pdf"
SETTINGS = [((10.0, 0.0), "SOFT-STE ($T=0$)", "#257de0", "o"),
            ((10.0, 1.0), "address relaxation ($T=1$)", "#f47230", "s")]
NAMES = {"montezuma_revenge": "Montezuma", "elevator_action": "Elevator Action",
         "space_invaders": "Space Invaders", "road_runner": "Road Runner",
         "ms_pacman": "Ms. Pac-Man"}


def main() -> int:
    rows = json.loads(SCORES.read_text())["rows"]
    pooled = defaultdict(lambda: defaultdict(int))
    game = defaultdict(lambda: defaultdict(int))
    for r in rows:
        k = (r["alpha"], r["T"])
        for f in ("S", "G", "SG", "both", "sign"):
            pooled[(k, r["H"])][f] += r[f]
            if r["H"] == 64:
                game[(k, r["game"])][f] += r[f]
    Hs = sorted({r["H"] for r in rows})
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig = plt.figure(figsize=(6.8, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=0.55, wspace=0.35)
    metrics = [("recall", "SG", "S", "(a) recall"), ("precision", "SG", "G", "(b) precision"),
               ("sign", "sign", "both", "(c) sign agreement")]
    for i, (_, num, den, title) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, i])
        for k, lab, col, mk in SETTINGS:
            y = [100 * pooled[(k, H)][num] / pooled[(k, H)][den] for H in Hs]
            ax.plot(Hs, y, color=col, marker=mk, ms=4, lw=1.5, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Hs, [str(h) for h in Hs])
        ax.set_xlabel("horizon $H$ (frames)")
        ax.set_ylabel("%")
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        if i == 0:
            ax.set_ylim(0, 8)
        else:
            ax.set_ylim(60, 101)
    ax = fig.add_subplot(gs[1, :])
    games = sorted({g for (_, g) in game},
                   key=lambda g: game[(SETTINGS[0][0], g)]["SG"] / game[(SETTINGS[0][0], g)]["S"])
    for j, (k, lab, col, mk) in enumerate(SETTINGS):
        y = [100 * game[(k, g)]["SG"] / game[(k, g)]["S"] for g in games]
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
