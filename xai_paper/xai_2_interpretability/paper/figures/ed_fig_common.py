"""Shared data and style for the Extended Data figures of Paper 2 (pure read of the records).

Data come from extended_data/make_ed_tables.py (the same full-precision per-method and per-game
values as Extended Data Tables 1 to 3); colours and tradition labels are those of Fig. 2
(fig2_faithfulness_vs_plausibility.py)."""
import csv
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(PAPER, "..", "..", ".."))
OUT = os.path.join(REPO, "tools", "xai_study", "compare", "out")

# same as fig2_faithfulness_vs_plausibility.py (Okabe-Ito, one colour per tradition)
TRAD_COLOR = {
    "causal": "#0072B2", "intervention": "#56B4E9", "gradient": "#D55E00",
    "correlational": "#E69F00", "probing": "#CC79A7", "dim_reduction": "#009E73",
    "descriptive": "#999999",
}
TRAD_LABEL = {
    "causal": "causal (patching, mediation)",
    "intervention": "intervention (occlusion, lesions)",
    "gradient": "attribution: gradients, SHAP, LIME, RISE, attribution patching",
    "correlational": "correlational (tuning, Granger, …)",
    "probing": "linear probing",
    "dim_reduction": "dimension reduction, sparse autoencoder",
    "descriptive": "whole-state recording",
}
TRAD_ORDER = ["causal", "intervention", "gradient", "correlational", "probing", "dim_reduction",
              "descriptive"]
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.0, "pdf.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_data():
    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        ed = _load("make_ed_tables", os.path.join(PAPER, "extended_data", "make_ed_tables.py"))
        lb = _load("leaderboard", os.path.join(REPO, "tools", "xai_study", "compare", "leaderboard.py"))
    finally:
        sys.argv = argv
    fp = ed.full_precision(lb)
    pg = ed.per_game(lb)
    ci = {r["method"]: r for r in csv.DictReader(open(os.path.join(OUT, "leaderboard_ci.csv")))
          if r["kind"] == "method"}
    trad = {r["method"]: r["tradition"] for r in json.load(open(os.path.join(OUT, "leaderboard.json")))["rows"]}
    return ed, fp, pg, ci, trad


def methods_of(ed, ci, fp, phase):
    ms = [m for m in ed.NAMES if m in ci and ci[m]["phase"] == phase]
    return sorted(ms, key=lambda m: -fp[m]["F"])


def check(cond, msg, bad):
    if not cond:
        bad.append(msg)


def jitter(n, width=0.28):
    """Deterministic horizontal offsets for n per-game dots (no random numbers)."""
    if n <= 1:
        return [0.0]
    return [(-width / 2) + width * i / (n - 1) for i in range(n)]
