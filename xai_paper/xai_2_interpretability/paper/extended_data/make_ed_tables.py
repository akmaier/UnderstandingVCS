#!/usr/bin/env python3
"""Build Extended Data Tables 1-4 of Paper 2 from the committed records.

Pure read: no experiment is re-run and no committed result is changed. Inputs (all under
tools/xai_study/compare/out/, written by leaderboard.py and uncertainty.py):

  leaderboard_ci.csv          per-method faithfulness (mean over games, 95% percentile interval
                              from 2,000 resamples of games), sufficiency and minimality means,
                              games per method
  leaderboard.json            per-method faithfulness on value and position outputs, tradition,
                              plausibility value
  aggregation_robustness.csv  the causal/intervention minus gradient/correlation difference under
                              the aggregation rules of Extended Data Table 4 (2,000 resamples)

The equal-weight-per-game group means are not in aggregation_robustness.csv (its mean columns
are the per-method means for every rule); they are recomputed here from the per-game records
exactly as uncertainty.py's per_game_pool does, and checked against the committed difference.

Outputs (complete tabularx environments; captions live in sections/n05_extended_data.tex;
Tables 5 and 6 also read plausibility_sensitivity.csv, t3/out and the saliency position records):
  extended_data/ed_table1_body.tex   neuroscience analyses
  extended_data/ed_table2_body.tex   attribution methods
  extended_data/ed_table3_body.tex   mechanistic methods
  extended_data/ed_table4_body.tex   robustness of the group difference
  extended_data/ed_table5_body.tex   plausibility alternatives
  extended_data/ed_table6_body.tex   the 51 labelled games and the 44 scored games

Rounding: every interval bound and Spearman value is recomputed at full precision with the
functions, RNG keys and resample counts of uncertainty.py and plausibility_sensitivity.py,
asserted to round to the committed 4-decimal value, and then rounded once to 3 decimals.
Rounding the committed 4-decimal values again would double-round (0.0815 is stored for
0.081495, which must print as 0.081, not 0.082). Means are recomputed the same way
(full_precision below).

Self-check: every per-method and group number that the main text quotes is asserted against
the table values (exits non-zero on a mismatch).

Run from the repository root:  python3 xai_paper/xai_2_interpretability/paper/extended_data/make_ed_tables.py
"""
import csv
import importlib.util
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
COMPARE = os.path.join(REPO, "tools", "xai_study", "compare")
OUT = os.path.join(COMPARE, "out")
SEED, N_BOOT = 20260623, 2000   # uncertainty.py defaults (--seed, --boot)

NAMES = {
    # neuroscience analyses (Jonas and Kording)
    "A1_connectomics": "Connectomics",
    "A2_lesions": "Single-unit lesions",
    "A3_tuning": "Tuning curves",
    "A4_spike_word": "Spike-word correlations",
    "A5_local_field_potentials": "Local field potentials",
    "A6_granger": "Granger causality",
    "A7_dim_reduction": "Dimension reduction",
    "A8_wholestate": "Whole-state recording",
    # attribution methods
    "vanilla_saliency": "Saliency",
    "gradxinput_deeplift": "Gradient times input",
    "guided_backprop": "Guided backpropagation",
    "smoothgrad": "SmoothGrad",
    "integrated_gradients": "Integrated gradients",
    "expected_gradients": "Expected gradients",
    "occlusion": "Occlusion",
    "extremal_perturbation": "Extremal perturbation",
    "rise": "RISE",
    "lime": "LIME",
    "kernelshap": "KernelSHAP",
    "on_distribution_counterfactual": "On-distribution counterfactual",
    # mechanistic methods
    "activation_patching": "Activation patching",
    "interchange_interventions_das": "Interchange interventions with alignment search",
    "attribution_patching": "Attribution patching",
    "path_patching": "Path patching",
    "ACDC": "Automated circuit discovery",
    "sparse_autoencoder": "Sparse autoencoder",
    "nmf_pca_dictionaries": "Dictionaries",
    "causal_scrubbing": "Causal scrubbing",
    "linear_probing_control_tasks": "Linear probing with control tasks",
    "logit_tuned_lens": "Logit and tuned lens",
}
HEAD_METHODS = r"""\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X l r r l r r r@{}}
\toprule
 & & & \multicolumn{2}{c}{Faithfulness} & & & \\
\cmidrule(lr){4-5}
Method & Group & Games & $F$ & 95\% CI & $S$ & $M$ & Plausibility \\
\midrule
"""
HEAD_ATTRIBUTION = r"""\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X l r r l r r r r r@{}}
\toprule
 & & & \multicolumn{4}{c}{Faithfulness $F$} & & & \\
\cmidrule(lr){4-7}
Method & Group & Games & All & 95\% CI & Value & Position & $S$ & $M$ & Plausibility \\
\midrule
"""
HEAD_ROBUSTNESS = r"""\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X c r r r l@{}}
\toprule
 & & \multicolumn{2}{c}{Mean faithfulness} & & \\
\cmidrule(lr){3-4}
Rule & Methods & Causal & Gradient & Difference & 95\% CI \\
\midrule
"""
TAIL = "\\botrule\n\\end{tabularx}\n"
GEN = "% generated by make_ed_tables.py from tools/xai_study/compare/out; do not edit\n"

PHASE_OF_TABLE = {1: "phaseA_kording", 2: "phaseB_attribution", 3: "phaseC_mechanistic"}
GROUP = {"causal": "causal", "intervention": "causal",
         "gradient": "gradient", "correlational": "gradient"}


def load_module(name):
    """Import tools/xai_study/compare/<name>.py by path."""
    if COMPARE not in sys.path:
        sys.path.insert(0, COMPARE)
    spec = importlib.util.spec_from_file_location(name, os.path.join(COMPARE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def exact_values():
    """Full-precision interval bounds and Spearman values, recomputed as the committed outputs
    were: per-method intervals with uncertainty.py's per-method RNG keys, the group differences
    with aggregation_robustness (seed + 1), the plausibility alternatives with
    plausibility_sensitivity.py's schemes. Each value is checked against its stored 4-decimal
    value where it is used (checked())."""
    import zlib
    import numpy as np
    u = load_module("uncertainty")
    groups = u.collect_per_game()
    method_ci = {}
    for (_phase, mk), g in sorted(groups.items()):
        rng = np.random.default_rng([SEED, zlib.crc32(f"{mk}/games".encode())])
        _mean, lo, hi, _n = u.boot_ci_over_games(u.game_means(g["by_game"]), rng, N_BOOT)
        method_ci[mk] = (lo, hi)
    rob = {r["variant"]: r for r in u.aggregation_robustness(
        groups, np.random.default_rng(SEED + 1), N_BOOT, ndigits=None)}
    ps = load_module("plausibility_sensitivity")
    _lb, methods = ps.load_methods()
    rho = {("baseline", ""): ps.headline_stats(methods, ps.scheme_baseline(methods))["rho"]}
    for sigma in (0.05, 0.10, 0.20):
        rho[("jitter_additive", sigma)] = ps.headline_stats(
            methods, ps.scheme_jitter(methods, sigma))["rho"]
    for sigma in (0.10, 0.20):
        rho[("rank_preserving", sigma)] = ps.headline_stats(
            methods, ps.scheme_rank_preserving(methods, sigma))["rho"]
    for tradition in sorted({m["tradition"] for m in methods}):
        rho[("leave_one_tradition_out", tradition)] = ps.headline_stats(
            *ps.scheme_leave_one_tradition_out(methods, tradition))["rho"]
    return method_ci, rob, rho


def checked(exact, stored, what):
    """The full-precision value, after asserting that it rounds to the committed 4-decimal one;
    None where the committed value is empty."""
    if stored in (None, ""):
        assert exact is None, (what, exact)
        return None
    assert abs(round(exact, 4) - float(stored)) < 1e-9, (what, exact, stored)
    return exact


def load():
    ci = {r["method"]: r for r in csv.DictReader(open(os.path.join(OUT, "leaderboard_ci.csv")))
          if r["kind"] == "method"}
    lb = {r["method"]: r for r in json.load(open(os.path.join(OUT, "leaderboard.json")))["rows"]}
    rob = list(csv.DictReader(open(os.path.join(OUT, "aggregation_robustness.csv"))))
    return ci, lb, rob


def full_precision(lb_mod):
    """Per-method means at full precision, built from the per-game records with the rules of
    uncertainty.py: faithfulness clipped to [0, 1] (or the record's own oriented value), one
    value per game (mean of that game's records), then the mean over games; sufficiency and
    minimality likewise over the games where they are defined."""
    acc = defaultdict(lambda: {"F": defaultdict(list), "reg": defaultdict(lambda: defaultdict(list)),
                               "S": defaultdict(list), "M": defaultdict(list)})
    for _phase, _path, rec in lb_mod.load_per_game_records():
        m = lb_mod.method_key(rec)
        if m == "na_audit":
            continue
        game = rec.get("game") or "unknown"
        F, S, M = lb_mod.triad_of(rec)
        faith = lb_mod.clip01(F) if F is not None else lb_mod.orient_faithfulness(
            rec.get("metric_name"), rec.get("value"))[0]
        a = acc[m]
        if faith is not None and faith == faith:
            a["F"][game].append(faith)
            a["reg"][lb_mod.output_regime(rec)][game].append(faith)
        if S is not None and lb_mod.clip01(S) == lb_mod.clip01(S):
            a["S"][game].append(lb_mod.clip01(S))
        if M is not None and lb_mod.clip01(M) == lb_mod.clip01(M):
            a["M"][game].append(lb_mod.clip01(M))

    def gm(by_game):
        vals = [sum(v) / len(v) for v in by_game.values() if v]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    out = {}
    for m, a in acc.items():
        F, nF = gm(a["F"])
        out[m] = dict(F=F, games=nF, Fv=gm(a["reg"].get("content", {}))[0],
                      Fp=gm(a["reg"].get("position", {}))[0], S=gm(a["S"])[0], M=gm(a["M"])[0])
    return out


def per_game(lb_mod):
    """Per-game faithfulness by method and output type ({method: {"all"|"content"|"position":
    {game: value}}}), with the rules of full_precision(); used by the Extended Data figures."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for _phase, _path, rec in lb_mod.load_per_game_records():
        m = lb_mod.method_key(rec)
        if m == "na_audit":
            continue
        F, _S, _M = lb_mod.triad_of(rec)
        faith = lb_mod.clip01(F) if F is not None else lb_mod.orient_faithfulness(
            rec.get("metric_name"), rec.get("value"))[0]
        if faith is None or faith != faith:
            continue
        game = rec.get("game") or "unknown"
        acc[m]["all"][game].append(faith)
        acc[m][lb_mod.output_regime(rec)][game].append(faith)
    return {m: {k: {g: sum(v) / len(v) for g, v in d.items()} for k, d in a.items()}
            for m, a in acc.items()}


def half_up(x, nd=3):
    from decimal import Decimal, ROUND_HALF_UP
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def num(x):
    """3-decimal display; minus sign in math mode; '--' when undefined."""
    if x in (None, ""):
        return "--"
    s = f"{float(x):.3f}" if not isinstance(x, str) else str(half_up(x))
    return s.replace("-", "$-$") if s.startswith("-") else s


def interval(lo, hi):
    """Full-precision bounds, each rounded once to 3 decimals, joined by "to"."""
    return f"{num(lo)} to {num(hi)}"


def method_table(n, ci, lb, fp, method_ci):
    rows = []
    for m, name in NAMES.items():
        r = ci.get(m)
        if r is None or r["phase"] != PHASE_OF_TABLE[n]:
            continue
        L, v = lb[m], fp[m]
        # the recomputed values must round to the committed 4-decimal ones
        for key, stored in (("F", r["mean"]), ("S", r["S_mean"]), ("M", r["M_mean"]),
                            ("Fv", L.get("faithfulness_content_regime")),
                            ("Fp", L.get("faithfulness_position_regime"))):
            if stored in (None, ""):
                assert v[key] is None, (m, key, v[key])
            else:
                assert abs(round(v[key], 4) - float(stored)) < 1e-9, (m, key, v[key], stored)
        assert v["games"] == int(r["n_games"]), (m, v["games"], r["n_games"])
        rows.append(dict(key=m, name=name, group=GROUP.get(L["tradition"], "neither"),
                         games=v["games"], F=v["F"],
                         lo=checked(method_ci[m][0], r["ci_lo"], (m, "ci_lo")),
                         hi=checked(method_ci[m][1], r["ci_hi"], (m, "ci_hi")),
                         Fv=v["Fv"], Fp=v["Fp"], S=v["S"], M=v["M"], P=L["plausibility_proxy"]))
    rows.sort(key=lambda d: -d["F"])
    lines = []
    for d in rows:
        cells = [d["name"], d["group"], str(d["games"]), num(d["F"]), interval(d["lo"], d["hi"])]
        if n == 2:
            cells += [num(d["Fv"]), num(d["Fp"])]
        cells += [num(d["S"]), num(d["M"]), f"{float(d['P']):.2f}"]
        lines.append(" & ".join(cells) + r" \\")
    return rows, lines


def game_pooled_means(lb_mod):
    """Equal weight per game: per game, the mean over a group's methods of each method's
    per-game mean; then the mean over the games both groups cover (uncertainty.py)."""
    trad = {r["method"]: r["tradition"]
            for r in json.load(open(os.path.join(OUT, "leaderboard.json")))["rows"]}
    cell = defaultdict(lambda: defaultdict(list))
    for _phase, _path, rec in lb_mod.load_per_game_records():
        m = lb_mod.method_key(rec)
        g = GROUP.get(trad.get(m))
        if g is None:
            continue
        F, _S, _M = lb_mod.triad_of(rec)
        faith = lb_mod.clip01(F) if F is not None else lb_mod.orient_faithfulness(
            rec.get("metric_name"), rec.get("value"))[0]
        if faith is not None:
            cell[(g, m)][rec.get("game")].append(faith)
    pooled = {"causal": defaultdict(list), "gradient": defaultdict(list)}
    for (g, m), games in cell.items():
        for game, vals in games.items():
            pooled[g][game].append(sum(vals) / len(vals))
    pc = {k: sum(v) / len(v) for k, v in pooled["causal"].items()}
    pg = {k: sum(v) / len(v) for k, v in pooled["gradient"].items()}
    common = sorted(set(pc) & set(pg))
    return (sum(pc[x] for x in common) / len(common), sum(pg[x] for x in common) / len(common),
            len(common))


def robustness_table(rob, lb_mod, fp, lb, rob_exact):
    by = {r["variant"]: r for r in rob}
    c_g, g_g, n_g = game_pooled_means(lb_mod)
    assert abs((c_g - g_g) - float(by["equal_by_game"]["gap"])) < 5e-5
    excl = {"activation_patching", "causal_scrubbing", "interchange_interventions_das",
            "logit_tuned_lens", "A2_lesions", "A8_wholestate"}

    def gmean(group, key="F", drop=()):
        vals = [fp[m][key] for m, L in lb.items() if m in NAMES and m not in drop
                and GROUP.get(L["tradition"]) == group and fp[m][key] is not None]
        return sum(vals) / len(vals), len(vals)

    spec = [
        ("All outputs, equal weight per method", "equal_by_method", gmean("causal"), gmean("gradient")),
        ("All outputs, equal weight per game", "equal_by_game", (c_g, 11), (g_g, 14)),
        ("All outputs, without the six methods whose operation matches the reference",
         "excluding_oracle_like", gmean("causal", drop=excl), gmean("gradient", drop=excl)),
        ("Value outputs only", "content_only", gmean("causal", "Fv"), gmean("gradient", "Fv")),
        ("Position outputs only", "position_only", gmean("causal", "Fp"), gmean("gradient", "Fp")),
    ]
    lines = []
    for label, key, (c, nc), (g, ng) in spec:
        r = by[key]
        assert (nc, ng) == (int(r["n_causal_methods"]), int(r["n_gradient_methods"])), (key, nc, ng)
        assert abs(round(c - g, 4) - float(r["gap"])) < 1e-9, (key, c - g, r["gap"])
        lines.append(" & ".join([label, f"{nc} / {ng}", num(c), num(g), num(c - g),
                                 interval(checked(rob_exact[key]["gap_ci_lo"], r["gap_ci_lo"], key),
                                          checked(rob_exact[key]["gap_ci_hi"], r["gap_ci_hi"], key))]) + r" \\")
    return by, (c_g, g_g, n_g), lines


# --------------------------------------------------------------------------------------
# Extended Data Table 5: plausibility alternatives (compare/out/plausibility_sensitivity.csv)
# --------------------------------------------------------------------------------------
HEAD_PLAUS = r"""\begin{tabularx}{\textwidth}{@{}l >{\raggedright\arraybackslash}X r r r@{}}
\toprule
Assignment & Setting & Methods & Spearman & Convincing, not faithful \\
\midrule
"""
TRAD_NAMES = {"causal": "causal methods", "intervention": "intervention methods",
              "gradient": "gradient methods, KernelSHAP, LIME, RISE, attribution patching",
              "correlational": "correlational analyses", "dim_reduction": "dimension reduction",
              "probing": "linear probing", "descriptive": "whole-state recording"}


def plausibility_table(rho):
    rows = list(csv.DictReader(open(os.path.join(OUT, "plausibility_sensitivity.csv"))))
    by = defaultdict(list)
    for r in rows:
        by[r["scheme"]].append(r)
    # the two "rank_jittering" schemes call the additive shift itself (plausibility_sensitivity.py
    # scheme_rank_jittering returns scheme_jitter): identical rows, so they are not listed again
    jit = {float(r["param"]): r for r in by["jitter_additive"]}
    for r in by["rank_jittering"]:
        j = jit[float(r["param"])]
        assert (r["spearman_F_vs_proxy"], r["n_danger_zone"]) == (j["spearman_F_vs_proxy"], j["n_danger_zone"])
    lines, alts = [], []
    def row(label, setting, r):
        try:
            param = float(r["param"])
        except ValueError:
            param = r["param"]
        exact = checked(rho[(r["scheme"], param)], r["spearman_F_vs_proxy"], (r["scheme"], param))
        lines.append(" & ".join([label, setting, r["n_methods"], num(exact),
                                 r["n_danger_zone"]]) + r" \\")
    base = by["baseline"][0]
    row("Original values", "--", base)
    for r in by["jitter_additive"]:
        row("Additive shift by method", f"{float(r['param']):.2f}", r); alts.append(r)
    for r in by["rank_preserving"]:
        row("Compression towards the mean", f"{float(r['param']):.2f}", r); alts.append(r)
    for r in by["leave_one_tradition_out"]:
        row("Without one method type", TRAD_NAMES[r["param"]], r); alts.append(r)
    sp = [float(r["spearman_F_vs_proxy"]) for r in alts]
    return base, alts, sp, lines


# --------------------------------------------------------------------------------------
# Extended Data Table 6: the 54 labelled games and the 44 scored games
# --------------------------------------------------------------------------------------
HEAD_GAMES = r"""\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X r r r r r r l@{}}
\toprule
 & \multicolumn{2}{c}{Labels} & \multicolumn{3}{c}{Labelled cells} & & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Game & AtariARI & OCAtari & All & Pass & Move & Causes $>0.5$ & Scored \\
\midrule
"""


GAME_NAMES = {
    "air_raid": "Air Raid", "alien": "Alien", "amidar": "Amidar", "assault": "Assault",
    "asterix": "Asterix", "asteroids": "Asteroids", "atlantis": "Atlantis", "bank_heist": "Bank Heist",
    "battle_zone": "Battle Zone", "beam_rider": "Beam Rider", "berzerk": "Berzerk", "bowling": "Bowling",
    "boxing": "Boxing", "breakout": "Breakout", "carnival": "Carnival", "centipede": "Centipede",
    "chopper_command": "Chopper Command", "crazy_climber": "Crazy Climber", "defender": "Defender",
    "demon_attack": "Demon Attack", "double_dunk": "Double Dunk", "elevator_action": "Elevator Action",
    "enduro": "Enduro", "fishing_derby": "Fishing Derby", "freeway": "Freeway", "frostbite": "Frostbite",
    "gopher": "Gopher", "gravitar": "Gravitar", "hero": "H.E.R.O.", "ice_hockey": "Ice Hockey",
    "jamesbond": "James Bond", "journey_escape": "Journey Escape", "kangaroo": "Kangaroo",
    "krull": "Krull", "kung_fu_master": "Kung-Fu Master", "montezuma_revenge": "Montezuma's Revenge",
    "ms_pacman": "Ms. Pac-Man", "name_this_game": "Name This Game", "pacman": "Pac-Man",
    "phoenix": "Phoenix", "pitfall": "Pitfall", "pong": "Pong", "pooyan": "Pooyan",
    "private_eye": "Private Eye", "qbert": "Q*bert", "riverraid": "River Raid",
    "road_runner": "Road Runner", "robotank": "Robot Tank", "seaquest": "Seaquest", "skiing": "Skiing",
    "solaris": "Solaris", "space_invaders": "Space Invaders", "star_gunner": "Star Gunner",
    "surround": "Surround", "tennis": "Tennis", "time_pilot": "Time Pilot", "tutankham": "Tutankham",
    "up_n_down": "Up'n Down", "venture": "Venture", "video_pinball": "Video Pinball",
    "videochess": "Video Chess", "wizard_of_wor": "Wizard of Wor", "yars_revenge": "Yars' Revenge",
    "zaxxon": "Zaxxon",
}


def game_titles():
    keys = [line.split("\t", 1)[0] for line in open(os.path.join(REPO, "tools", "rom_sweep", "manifest.txt"))
            if line.strip() and not line.startswith("#")]
    assert sorted(keys) == sorted(GAME_NAMES), "manifest and GAME_NAMES differ"
    return dict(GAME_NAMES)


def scored_set_table(lb_mod):
    t3 = os.path.join(REPO, "tools", "xai_study", "t3", "out")
    pb = os.path.join(REPO, "tools", "xai_study", "phaseB_attribution", "out")
    titles = game_titles()
    scored = set(lb_mod.SCORED_GAMES)
    games = sorted(os.path.basename(p)[len("candidates_"):-5]
                   for p in __import__("glob").glob(os.path.join(t3, "candidates_*.json")))
    lines, tot = [], defaultdict(int)
    labelled, empty = [], []
    for g in games:
        (labelled if json.load(open(os.path.join(t3, f"candidates_{g}.json")))["candidates"] else empty).append(g)
    # an empty label file makes candidate_ram_indices fall back to Pong's six cells; those games
    # are not scored (no labelled moving object) and are not listed as labelled
    assert not (set(empty) & scored), empty
    for g in sorted(labelled, key=lambda k: titles[k].lower()):
        cand = json.load(open(os.path.join(t3, f"candidates_{g}.json")))["candidates"]
        ver = json.load(open(os.path.join(t3, f"verified_{g}.json")))
        tb = json.load(open(os.path.join(pb, f"saliency_{g}_position.json")))["extra"]["testbed"]
        n_ari = sum(1 for c in cand if c.get("source") == "AtariARI")
        n_oca = sum(1 for c in cand if c.get("source") == "OCAtari")
        assert n_ari + n_oca == len(cand), g
        dens, mov = int(tb["cause_density_above_floor"]), int(ver["n_moving_objects"])
        rule = dens >= 4 and mov >= 1
        assert rule == (g in scored), (g, dens, mov)
        reason = "yes" if rule else ("both" if dens < 4 and mov < 1 else
                                     ("too few causes" if dens < 4 else "no moving object"))
        if rule:
            for k, v in (("labels", len(cand)), ("cells", ver["n"]), ("pass", ver["n_verified"]),
                         ("move", mov)):
                tot[k] += v
        lines.append(" & ".join([titles[g], str(n_ari), str(n_oca), str(ver["n"]),
                                 str(ver["n_verified"]), str(mov), f"{dens} / {tb['n_causes']}",
                                 reason]) + r" \\")
    unlabelled = sorted(set(titles) - set(labelled), key=lambda k: titles[k].lower())
    held = sorted(set(labelled) - scored)
    return lines, tot, len(labelled), [titles[g] for g in unlabelled], held


def main():
    ci, lb, rob = load()
    method_ci, rob_exact, rho = exact_values()
    sys.argv = [sys.argv[0]]
    spec = importlib.util.spec_from_file_location("lb", os.path.join(COMPARE, "leaderboard.py"))
    lb_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lb_mod)
    fp = full_precision(lb_mod)

    tables = {}
    for n in (1, 2, 3):
        rows, lines = method_table(n, ci, lb, fp, method_ci)
        tables[n] = {d["key"]: d for d in rows}
        head = HEAD_ATTRIBUTION if n == 2 else HEAD_METHODS
        open(os.path.join(HERE, f"ed_table{n}_body.tex"), "w").write(
            GEN + head + "\n".join(lines) + "\n" + TAIL)
    by, pooled, lines4 = robustness_table(rob, lb_mod, fp, lb, rob_exact)
    open(os.path.join(HERE, "ed_table4_body.tex"), "w").write(
        GEN + HEAD_ROBUSTNESS + "\n".join(lines4) + "\n" + TAIL)

    # self-check against the numbers the main text quotes (Results, Methods)
    t = {**tables[1], **tables[2], **tables[3]}
    expect = [
        ("activation_patching", "F", 1.000), ("vanilla_saliency", "Fp", 0.088),
        ("vanilla_saliency", "Fv", 0.599), ("A6_granger", "F", 0.157), ("A2_lesions", "F", 0.964),
        ("A1_connectomics", "F", 0.213), ("occlusion", "Fp", 0.614), ("occlusion", "F", 0.683),
        ("extremal_perturbation", "Fp", 0.335), ("on_distribution_counterfactual", "Fp", 0.265),
        ("linear_probing_control_tasks", "F", 0.246), ("expected_gradients", "F", 0.170),
        ("A3_tuning", "F", 0.207), ("ACDC", "S", 0.314), ("A8_wholestate", "M", 0.075),
        ("interchange_interventions_das", "F", 1.000),
    ]
    bad = []
    for m, k, v in expect:
        got = t[m][k]
        if got is None or float(f"{float(got):.3f}") != v:
            bad.append((m, k, got, v))
    n_methods = sum(len(x) for x in tables.values())
    if n_methods != 30:
        bad.append(("n_methods", n_methods, 30))
    neuro = [d["F"] for d in tables[1].values()]
    if abs(sum(neuro) / len(neuro) - 0.46) > 5e-3:
        bad.append(("neuroscience mean", sum(neuro) / len(neuro), 0.46))
    groups = defaultdict(int)
    for d in t.values():
        groups[d["group"]] += 1
    if dict(groups) != {"causal": 11, "gradient": 14, "neither": 5}:
        bad.append(("groups", dict(groups)))
    for key, gap in (("equal_by_method", 0.3355), ("equal_by_game", 0.3406),
                     ("excluding_oracle_like", 0.1325), ("content_only", 0.0187),
                     ("position_only", 0.3439)):
        if abs(float(by[key]["gap"]) - gap) > 5e-4:
            bad.append((key, by[key]["gap"], gap))

    base, alts, sp, lines5 = plausibility_table(rho)
    open(os.path.join(HERE, "ed_table5_body.tex"), "w").write(GEN + HEAD_PLAUS + "\n".join(lines5) + "\n" + TAIL)
    lines6, tot6, n_lab, unlabelled, held6 = scored_set_table(lb_mod)
    open(os.path.join(HERE, "ed_table6_body.tex"), "w").write(GEN + HEAD_GAMES + "\n".join(lines6) + "\n" + TAIL)
    if not (abs(float(base["spearman_F_vs_proxy"]) + 0.5096) < 1e-9 and len(alts) == 12
            and max(sp) < 0 and abs(min(sp) + 0.8004) < 1e-9 and abs(max(sp) + 0.0978) < 1e-9
            and base["n_danger_zone"] == "12"):
        bad.append(("plausibility table", base, len(alts), min(sp), max(sp)))
    if dict(tot6) != {"labels": 1018, "cells": 625, "pass": 407, "move": 288} or n_lab != 51 or len(unlabelled) != 13 or len(held6) != 7:
        bad.append(("scored set", dict(tot6), n_lab, len(unlabelled)))
    if bad:
        print("SELF-CHECK FAILED:", bad)
        sys.exit(1)
    print(f"SELF-CHECK PASS: 30 methods ({dict(groups)}), quoted numbers match; "
          f"equal-per-game means {pooled[0]:.3f} / {pooled[1]:.3f} over {pooled[2]} games; "
          f"plausibility: 12 distinct alternatives, Spearman {min(sp):.4f} to {max(sp):.4f}; "
          f"scored set reproduced (44 of {n_lab} labelled games; held out {len(held6)}); unlabelled ({len(unlabelled)}): {', '.join(unlabelled)}")


if __name__ == "__main__":
    main()
