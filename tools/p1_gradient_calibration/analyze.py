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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/p1_gradcal"))
    a = ap.parse_args(argv)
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
