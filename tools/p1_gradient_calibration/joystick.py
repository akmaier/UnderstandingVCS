"""Score the joystick as a cause (todo.md 3.3, BOUNDARY.md).

Per scene: <scene>_jpass.npz (joystick_pass.py), <scene>_jflips.bin (flip_runs.jl on
<scene>_jflips.req) and <scene>_joy.bin (joystick_runs.jl, the exact effect of holding
each direction vs NOOP). The prediction for direction j with step s_j (-16 / -32 /
-64 / -128 on every SWCHA read) is

    Delta_hat_j[h, o] = s_j * J[h, o, j] + sum_{k flipped by j} (y_flip,k - y)[h, o]

(interior alone: the first term). Reported per horizon, pooled and per game, over
(cell, direction) pairs: the cells the held direction changes (exact), recall /
precision of a non-zero prediction, exact value, sign agreement; and for Space Invaders
the cannon x (RAM $9C, cell 0x1C) under LEFT / RIGHT. Writes <root>/scores_joystick.json.

  python3 tools/p1_gradient_calibration/joystick.py --root results/p1_gradcal
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundary import load_flips, signed  # noqa: E402

DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
SI_CANNON_X = 0x1C


def load_joy(path: Path):
    raw = path.read_bytes()
    hmax = int(np.frombuffer(raw[:4], np.int32)[0])
    off = 4
    base = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
    off += hmax * 128
    ram, vis = [], []
    for _ in DIRS:
        ram.append(np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128))
        off += hmax * 128
        vis.append(np.frombuffer(raw[off:off + hmax], np.uint8))
        off += hmax
    return base, np.stack(ram), np.stack(vis)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/p1_gradcal"))
    a = ap.parse_args(argv)
    B = a.root / "boundary"
    rows, si = [], []
    for jf in sorted(B.glob("*_jpass.npz")):
        stem = jf.stem[:-len("_jpass")]
        game, fstar = re.match(r"(.+)_f(\d+)$", stem).groups()
        z = np.load(jf)
        fb, fr, _ = load_flips(B / f"{stem}_jflips.bin")
        base, ram, vis = load_joy(B / f"{stem}_joy.bin")
        if not (np.array_equal(fb, z["ram_frames"]) and np.array_equal(base, z["ram_frames"])):
            raise SystemExit(f"{stem}: jutari NOOP RAM != jaxtari recording")
        sf = B / f"{stem}_sjpass.npz"
        sz = np.load(sf) if sf.exists() and (B / f"{stem}_sjflips.bin").exists() else None
        if sz is not None:
            sb, sr, _ = load_flips(B / f"{stem}_sjflips.bin")
            if not np.array_equal(sb, z["ram_frames"]):
                raise SystemExit(f"{stem}: jutari NOOP RAM != jaxtari recording (shadow flips)")
        for hi, H in enumerate(z["horizons"]):
            H = int(H)
            exact = signed(ram[:, H - 1, :].astype(np.int64) - base[H - 1][None, :])   # j, o
            interior = np.stack([z["steps"][j] * z["J"][hi][:, j] for j in range(len(DIRS))])
            total = interior.copy()
            for k, j in z["pairs"]:
                total[j] += signed(fr[k, H - 1].astype(np.int64) - fb[H - 1])
            methods = [("interior", interior), ("interior + boundary", total)]
            if sz is not None:
                s_int = sz["D"][list(sz["horizons"]).index(H)].T.astype(np.float64)     # j, o
                s_tot = s_int.copy()
                for k, j, _ in sz["pairs"]:
                    s_tot[j] += signed(sr[k, H - 1].astype(np.int64) - sb[H - 1])
                methods += [("shadow interior", s_int), ("shadow + boundary", s_tot)]
            for name, P in methods:
                Pr = signed(np.round(P))
                S, G = exact != 0, Pr != 0
                rows.append(dict(game=game, fstar=int(fstar), H=H, method=name,
                                 S=int(S.sum()), G=int(G.sum()), SG=int((S & G).sum()),
                                 exact=int(((Pr == exact) & S).sum()),
                                 sign=int(((np.sign(Pr) == np.sign(exact)) & S & G).sum()),
                                 live=int(S.any())))
                if game == "space_invaders":
                    for j in (2, 3):
                        si.append(dict(fstar=int(fstar), H=H, method=name, dir=DIRS[j],
                                       exact=int(exact[j, SI_CANNON_X]), pred=int(Pr[j, SI_CANNON_X])))
    (a.root / "scores_joystick.json").write_text(json.dumps(dict(rows=rows, si_cannon=si), indent=1))
    pct = lambda x, y: f"{100 * x / y:6.1f}%" if y else "    — "
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for f in ("S", "G", "SG", "exact", "sign", "live"):
            agg[(r["method"], r["H"])][f] += r[f]
        agg[(r["method"], r["H"])]["n"] += 1
    print("joystick -> RAM, (cell, direction) pairs pooled over scenes")
    print(f"{'method':20s}   H | changed  recall  precision  exact-value  sign | scenes with an effect")
    for (name, H), s in sorted(agg.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{name:20s} {H:3d} | {s['S']:7d}  {pct(s['SG'], s['S'])}  {pct(s['SG'], s['G'])}    "
              f"{pct(s['exact'], s['S'])}   {pct(s['sign'], s['SG'])} | {s['live']}/{s['n']}")
    Hs = max(r["H"] for r in rows)
    names = [m for m in ("interior", "interior + boundary", "shadow interior", "shadow + boundary")
             if any(r["method"] == m for r in rows)]
    print(f"\nper game, H={Hs}: recall " + " -> ".join(names))
    pg = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in rows:
        if r["H"] == Hs:
            for f in ("S", "SG"):
                pg[r["game"]][r["method"]][f] += r[f]
    for g in sorted(pg):
        a = [pg[g][m] for m in names]
        print(f"  {g:18s} {a[0]['S']:5d} changed  " + " -> ".join(pct(x['SG'], x['S']) for x in a))
    if si:
        print("\nSpace Invaders cannon x (RAM $9C): exact / predicted change (best method)")
        for r in si:
            if r["method"] == ("shadow + boundary" if any(x["method"] == "shadow + boundary" for x in si)
                               else "interior + boundary"):
                print(f"  f*={r['fstar']} H={r['H']:2d} {r['dir']:5s}: {r['exact']:+4d} / {r['pred']:+4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
