"""Score surrogate Jacobians against exact interventions (Paper-1 gradient-calibration study).

Inputs: <scenes>/<g>_f<f>.npz (record_scene.py), <interventions>/<g>_f<f>.bin
(intervene.jl), <jacobians>/<g>_f<f>_a<alpha>_T<T>.npz (jacobian.py).

For every scene, setting and horizon H, over all ordered pairs (cause u, output
o) of RAM cells with o != u:

  Delta_d[o,u]  exact change of RAM[o] at f*+H after do(RAM[u] := x_u + d),
                d in {-16, -1, +1, +16}, as a signed byte difference;
  S[o,u]        u affects o under some tested intervention (any Delta_d != 0);
  G[o,u]        the surrogate gradient J[o,u] is non-zero.

Reported: recall = |S and G| / |S| (dependencies the gradient sees),
precision = |S and G| / |G|; over the unit-sensitive pairs S1 (Delta_+1 != 0 or
Delta_-1 != 0): unit-exact = share where J equals Delta_+1 and -J equals
Delta_-1 (the gradient predicts both unit interventions exactly); sign
agreement = share of pairs with J != 0 and Delta_+1 != 0 whose signs agree. Validity gate: the unperturbed
jutari RAM equals the jaxtari recording at every horizon (scenes failing it
are reported and excluded).

  python3 tools/p1_gradient_calibration/analyze.py --root results/p1_gradcal

`--boundary` scores the boundary-term method (BOUNDARY.md) instead, from
<root>/boundary/<scene>_boundary.npz (boundary.py). A method gives a predicted
change for each sign, Delta_hat_{+1} and Delta_hat_{-1} (for a Jacobian J: +J and
-J), rounded and taken signed mod 256. Then G = either is non-zero; unit-exact =
Delta_hat_{+1} == Delta_{+1} and Delta_hat_{-1} == Delta_{-1}; sign agreement on
Delta_hat_{+1} vs Delta_{+1}; recall / precision as above. Methods side by side:
SOFT-STE (alpha 10, T 0), address relaxation (T 1), the interior term with one-sided
addresses alone, and interior + boundary; per horizon, per game, and split by whether
the intervention on the cause is visible on screen by frame H (when intervene.jl
recorded it). Also reports the cost (decision instances, flipped decisions, flip-run
instructions vs the oracle's 128 x 4 rollouts) and the ROM addresses of the decisions
that carry the most dependencies. Writes <root>/scores_boundary.json.

  python3 tools/p1_gradient_calibration/analyze.py --root results/p1_gradcal --boundary
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_interventions(path: Path):
    raw = path.read_bytes()
    hmax, nd = np.frombuffer(raw[:8], np.int32)
    deltas = np.frombuffer(raw[8:8 + 4 * nd], np.int32)
    off = 8 + 4 * nd
    ram0 = np.frombuffer(raw[off:off + 128], np.uint8); off += 128
    base = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
    off += hmax * 128
    n = nd * 128 * hmax * 128
    ram = np.frombuffer(raw[off:off + n], np.uint8).reshape(nd, 128, hmax, 128)   # d, u, h, o
    return deltas, ram0, base, ram


def load_visibility(path: Path):
    """vis[d, u, h] = 1 if intervention (d, u) changes the screen at frame h; None for
    files written before intervene.jl recorded it."""
    raw = path.read_bytes()
    hmax, nd = (int(v) for v in np.frombuffer(raw[:8], np.int32))
    off = 8 + 4 * nd + 128 + hmax * 128 + nd * 128 * hmax * 128
    if len(raw) == off:
        return None
    return np.frombuffer(raw[off:off + nd * 128 * hmax], np.uint8).reshape(nd, 128, hmax)


def signed(a):
    return ((a.astype(np.int64) + 128) % 256) - 128


def score(J, delta, base_h, ram_h, deltas):
    """J[o,u]; ram_h[d,u,o]; base_h[o]. Returns metric dict over o != u pairs."""
    D = signed(ram_h - base_h[None, None, :].astype(np.int64))    # d, u, o
    D = np.transpose(D, (0, 2, 1))                                # d, o, u
    off = ~np.eye(128, dtype=bool)
    S = (D != 0).any(0) & off
    G = (J != 0) & off
    ip, im = list(deltas).index(1), list(deltas).index(-1)
    S1 = ((D[ip] != 0) | (D[im] != 0)) & off
    unit = (np.isclose(J, D[ip]) & np.isclose(-J, D[im])) & S1
    both = G & (D[ip] != 0)
    sign = (np.sign(J) == np.sign(D[ip])) & both
    n = lambda m: int(m.sum())
    return dict(S=n(S), G=n(G), SG=n(S & G), S1=n(S1), unit=n(unit), both=n(both), sign=n(sign))


def score_pm(Dp, Dm, D, deltas, vis_u=None):
    """Signed predictions Dp / Dm [o, u] for d = +1 / -1 against the exact D[d, o, u]."""
    Pr, Mr = signed(np.round(Dp)), signed(np.round(Dm))
    off = ~np.eye(128, dtype=bool)
    ip, im = list(deltas).index(1), list(deltas).index(-1)
    S = (D != 0).any(0) & off
    G = ((Pr != 0) | (Mr != 0)) & off
    S1 = ((D[ip] != 0) | (D[im] != 0)) & off
    unit = (Pr == D[ip]) & (Mr == D[im]) & S1
    both = (Pr != 0) & (D[ip] != 0) & off
    sign = (np.sign(Pr) == np.sign(D[ip])) & both
    n = lambda m: int(m.sum())
    r = dict(S=n(S), G=n(G), SG=n(S & G), S1=n(S1), unit=n(unit), both=n(both), sign=n(sign))
    if vis_u is not None:
        V = np.broadcast_to(vis_u[None, :], S.shape)
        r.update(Svis=n(S & V), SGvis=n(S & G & V), Sint=n(S & ~V), SGint=n(S & G & ~V))
    return r


_METHODS = ("SOFT-STE T=0", "addr relax T=1", "interior (one-sided)", "interior + boundary",
            "shadow interior", "shadow + boundary")


def boundary_main(root: Path) -> int:
    rows, invalid, costs, carriers = [], [], [], defaultdict(lambda: defaultdict(int))
    for bf in sorted((root / "boundary").glob("*_boundary.npz")):
        m = re.match(r"(.+)_f(\d+)_boundary$", bf.stem)
        game, fstar = m.group(1), int(m.group(2))
        ipath = root / "interventions" / f"{game}_f{fstar}.bin"
        deltas, ram0, base, ram = load_interventions(ipath)
        vis = load_visibility(ipath)
        z = np.load(bf)
        hz = [int(h) for h in z["horizons"]]
        if not (np.array_equal(ram0, z["ram0"]) and
                np.array_equal(base[:len(z["ram_frames"])], z["ram_frames"][:len(base)])):
            invalid.append(f"{game}_f{fstar}")
            continue
        sf = root / "boundary" / f"{game}_f{fstar}_shadow.npz"
        sz = np.load(sf) if sf.exists() else None
        jac = {}
        for name, setting in ((_METHODS[0], "a10_T0"), (_METHODS[1], "a10_T1")):
            jf = root / "jacobians" / f"{game}_f{fstar}_{setting}.npz"
            if jf.exists():
                jz = np.load(jf)
                jac[name] = {int(h): jz["J"][k] for k, h in enumerate(jz["horizons"])}
        for hi, H in enumerate(hz):
            if H > base.shape[0]:
                continue
            D = np.transpose(signed(ram[:, :, H - 1, :].astype(np.int64) - base[H - 1][None, None, :]),
                             (0, 2, 1))                                       # d, o, u
            vis_u = vis[:, :, :H].any((0, 2)) if vis is not None else None
            preds = {n: (J[H], -J[H]) for n, J in jac.items() if H in J}
            preds[_METHODS[2]] = (z["I_p"][hi], z["I_m"][hi])
            preds[_METHODS[3]] = (z["D_p"][hi], z["D_m"][hi])
            if sz is not None:
                preds[_METHODS[4]] = (sz["I_p"][hi], sz["I_m"][hi])
                preds[_METHODS[5]] = (sz["D_p"][hi], sz["D_m"][hi])
            for name, (Dp, Dm) in preds.items():
                rows.append(dict(game=game, fstar=fstar, method=name, H=H,
                                 **score_pm(Dp, Dm, D, deltas, vis_u)))
            # Which decisions carry exactly predicted dependencies (interior alone misses them).
            ip = list(deltas).index(1)
            for k, u, d in z["pairs"]:
                if d != 1:
                    continue
                hit = (z["eff"][k, hi] != 0) & (signed(np.round(z["D_p"][hi][:, u])) == D[ip][:, u])
                hit[u] = False
                if hit.any() and H == hz[-1]:
                    carriers[game][(int(z["dec_pc"][k]), int(z["dec_kind"][k]))] += int(hit.sum())
        n = int(z["n_instr"])
        costs.append(dict(game=game, fstar=fstar, n_instr=n,
                          decision_instances=int(z["n_ctrl_instances"]) + int(z["n_indexed_instances"]),
                          flipped=len(z["dec_i"]), unsupported=len(z["unsup"]),
                          flip_instr=int((n - z["dec_i"]).sum()), oracle_instr=128 * len(deltas) * n,
                          pass_seconds=float(z["seconds"]),
                          **({} if sz is None else dict(
                              shadow_flipped=len(sz["dec_i"]), shadow_unsupported=len(sz["unsup"]),
                              shadow_flip_instr=int((n - sz["dec_i"]).sum()),
                              shadow_seconds=float(sz["seconds"])))))
    top = {g: sorted(((pc, kind, c) for (pc, kind), c in v.items()), key=lambda t: -t[2])[:5]
           for g, v in carriers.items()}
    out = root / "scores_boundary.json"
    out.write_text(json.dumps(dict(rows=rows, invalid=sorted(set(invalid)), costs=costs,
                                   carriers=top), indent=1))

    pct = lambda x, y: f"{100 * x / y:6.1f}%" if y else "    — "
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for f in ("S", "G", "SG", "S1", "unit", "both", "sign", "Svis", "SGvis", "Sint", "SGint"):
            agg[(r["method"], r["H"])][f] += r.get(f, 0)
    print(f"{len(rows)} rows, {len(costs)} scenes; invalid scenes: {sorted(set(invalid))}")
    print(f"{'method':22s}   H |  true deps  recall  precision  unit-exact  sign-agree | recall visible / internal")
    for H in sorted({k[1] for k in agg}):
        for name in _METHODS:
            s = agg.get((name, H))
            if not s:
                continue
            print(f"{name:22s} {H:3d} | {s['S']:9d}  {pct(s['SG'], s['S'])}  {pct(s['SG'], s['G'])}    "
                  f"{pct(s['unit'], s['S1'])}     {pct(s['sign'], s['both'])} | "
                  f"{pct(s['SGvis'], s['Svis'])} / {pct(s['SGint'], s['Sint'])}")
    Hs = max(k[1] for k in agg)
    shown = [m for m in (_METHODS[0], _METHODS[3], _METHODS[5]) if any(k[0] == m for k in agg)]
    print(f"\nper game, H={Hs}: recall / unit-exact ({' -> '.join(shown)})")
    pg = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in rows:
        if r["H"] == Hs:
            for f in ("S", "SG", "S1", "unit"):
                pg[r["game"]][r["method"]][f] += r[f]
    for g in sorted(pg):
        a = [pg[g][m] for m in shown]
        print(f"  {g:18s} " + " -> ".join(pct(x['SG'], x['S']) for x in a) + "   "
              + " -> ".join(pct(x['unit'], x['S1']) for x in a))
    c = defaultdict(int)
    for r in costs:
        for f in ("n_instr", "decision_instances", "flipped", "unsupported", "flip_instr", "oracle_instr",
                  "shadow_flipped", "shadow_unsupported", "shadow_flip_instr"):
            c[f] += r.get(f, 0)
    print(f"\ncost over {len(costs)} scenes: {c['n_instr']} instructions, {c['decision_instances']} "
          f"decision instances, {c['flipped']} flipped ({pct(c['flipped'], c['decision_instances'])}), "
          f"{c['unsupported']} unsupported (instr, cause, sign); flip runs {c['flip_instr']:.3g} instr vs "
          f"oracle {c['oracle_instr']:.3g} ({pct(c['flip_instr'], c['oracle_instr'])})")
    ns = sum(1 for r in costs if "shadow_flipped" in r)
    if ns:
        print(f"shadow ({ns} scenes): {c['shadow_flipped']} flipped decisions, {c['shadow_unsupported']} "
              f"unsupported; flip runs {c['shadow_flip_instr']:.3g} instr "
              f"({pct(c['shadow_flip_instr'], c['oracle_instr'])} of the oracle)")
    print("\ntop decisions carrying exactly predicted dependencies (ROM PC, kind, #pairs):")
    for g in sorted(top):
        print(f"  {g:18s} " + ", ".join(f"${pc:04X}/{kind}:{n}" for pc, kind, n in top[g]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/p1_gradcal"))
    ap.add_argument("--boundary", action="store_true",
                    help="score the boundary-term method (see the module docstring)")
    a = ap.parse_args(argv)
    if a.boundary:
        return boundary_main(a.root)
    rows, invalid = [], []
    for jf in sorted((a.root / "jacobians").glob("*.npz")):
        m = re.match(r"(.+)_f(\d+)_a([\d.]+)_T([\d.]+)$", jf.stem)
        game, fstar, alpha, T = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
        deltas, ram0, base, ram = load_interventions(a.root / "interventions" / f"{game}_f{fstar}.bin")
        z = np.load(jf)
        if "ram_frames" in z:                      # self-contained J file (cluster runs)
            rec, r0 = z["ram_frames"], z["ram0"]
        else:                                      # older J files: read the scene trace
            scene = np.load(a.root / "scenes" / f"{game}_f{fstar}.npz")
            fe = scene["frame_end"]
            rec = np.stack([scene["ram"][e - 1] for e in fe]).astype(np.uint8)
            r0 = scene["ram0"]
        if not (np.array_equal(ram0, r0) and np.array_equal(base, rec[:len(base)])):
            invalid.append(f"{game}_f{fstar}")
            continue
        for hi, H in enumerate(z["horizons"]):
            r = score(z["J"][hi], None, base[H - 1], ram[:, :, H - 1, :], deltas)
            rows.append(dict(game=game, fstar=fstar, alpha=alpha, T=T, H=int(H), **r))
    out = a.root / "scores.json"
    out.write_text(json.dumps(dict(rows=rows, invalid=sorted(set(invalid))), indent=1))
    # Summary: pooled over games and scenes, per (setting, H)
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        k = (r["alpha"], r["T"], r["H"])
        for f in ("S", "G", "SG", "S1", "unit", "both", "sign"):
            agg[k][f] += r[f]
    print(f"{len(rows)} rows; invalid scenes: {sorted(set(invalid))}")
    print("alpha    T   H |  true deps  recall  precision  unit-exact  sign-agree")
    for k in sorted(agg):
        s = agg[k]
        pct = lambda x, y: f"{100 * x / y:6.1f}%" if y else "    — "
        print(f"{k[0]:5g} {k[1]:4g} {k[2]:3d} | {s['S']:9d}  {pct(s['SG'], s['S'])}  "
              f"{pct(s['SG'], s['G'])}    {pct(s['unit'], s['S1'])}     {pct(s['sign'], s['both'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
