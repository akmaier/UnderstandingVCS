"""Does the surrogate gradient find more dependencies over repeated contexts?

For each game, the scenes (contexts) under <root> are taken in frame order. For a
RAM pair (o, u), o != u, and the first k contexts:
  S_k  the pair is a true dependency in at least one of them (some tested exact
       intervention on u changes o, as in analyze.py);
  G_k  the gradient J[o, u] is non-zero in at least one of them;
  D_k  the gradient is non-zero in a context where the dependency holds.
Reported per setting and horizon, pooled over games, for k = 1 .. N:
recall_any = |S_k and G_k| / |S_k|, detected = |D_k| / |S_k|, precision = |S_k and G_k| / |G_k|.
If intervene.jl recorded screen visibility, the recall is also split into
dependencies whose intervention is visible on screen by frame H and internal ones.

  python3 tools/p1_gradient_calibration/contexts.py --root results/p1_gradcal/rep30
Writes <root>/contexts.json.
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
from analyze import load_interventions, load_visibility, signed  # noqa: E402

OFF = ~np.eye(128, dtype=bool)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/p1_gradcal/rep30"))
    a = ap.parse_args(argv)
    files = defaultdict(list)                       # (game, alpha, T) -> [(fstar, path)]
    for jf in (a.root / "jacobians").glob("*.npz"):
        m = re.match(r"(.+)_f(\d+)_a([\d.]+)_T([\d.]+)$", jf.stem)
        files[(m.group(1), float(m.group(3)), float(m.group(4)))].append((int(m.group(2)), jf))
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # (alpha,T,H) -> k -> metric
    for (game, alpha, T), lst in sorted(files.items()):
        lst.sort()
        per_h = defaultdict(lambda: dict(S=[], G=[], V=[]))
        for fstar, jf in lst:
            ip = a.root / "interventions" / f"{game}_f{fstar}.bin"
            deltas, ram0, base, ram = load_interventions(ip)
            vis = load_visibility(ip)
            z = np.load(jf)
            if not (np.array_equal(ram0, z["ram0"]) and np.array_equal(base, z["ram_frames"][:len(base)])):
                print(f"invalid scene {game}_f{fstar} (skipped)")
                continue
            for hi, H in enumerate(int(h) for h in z["horizons"]):
                D = np.transpose(signed(ram[:, :, H - 1, :] - base[H - 1][None, None, :].astype(np.int64)),
                                 (0, 2, 1))                       # d, o, u
                per_h[H]["S"].append((D != 0).any(0) & OFF)
                per_h[H]["G"].append((z["J"][hi] != 0) & OFF)
                if vis is not None:                               # visible by frame H, per cause u
                    v = vis[:, :, :H].any((0, 2))                 # u
                    per_h[H]["V"].append(np.broadcast_to(v[None, :], (128, 128)))
        for H, d in per_h.items():
            S, G = np.array(d["S"]), np.array(d["G"])
            V = np.array(d["V"]) if d["V"] else None
            for k in range(1, len(S) + 1):
                Sk, Gk = S[:k].any(0), G[:k].any(0)
                Dk = (S[:k] & G[:k]).any(0)
                m = acc[(alpha, T, H)][k]
                m["S"] += int(Sk.sum()); m["SG"] += int((Sk & Gk).sum())
                m["G"] += int(Gk.sum()); m["D"] += int(Dk.sum())
                if V is not None:
                    Vk = (S[:k] & V[:k]).any(0)                   # dependency seen with a visible effect
                    m["Svis"] += int(Vk.sum()); m["SGvis"] += int((Vk & Gk).sum())
                    m["Sint"] += int((Sk & ~Vk).sum()); m["SGint"] += int((Sk & ~Vk & Gk).sum())
    out = {f"{k[0]:g}_{k[1]:g}_{k[2]}": {str(n): dict(v) for n, v in sorted(ks.items())}
           for k, ks in sorted(acc.items())}
    (a.root / "contexts.json").write_text(json.dumps(out, indent=1))
    pct = lambda x, y: f"{100 * x / y:5.1f}%" if y else "   -  "
    print(" alpha   T   H   k |  deps  recall_any  detected  precision | recall visible / internal")
    for (al, T, H), ks in sorted(acc.items()):
        for k in sorted(ks):
            if k not in (1, 2, 3, 5, 10, 20, 30) and k != max(ks):
                continue
            m = ks[k]
            print(f"{al:5g} {T:4g} {H:3d} {k:3d} | {m['S']:5d}    {pct(m['SG'], m['S'])}    "
                  f"{pct(m['D'], m['S'])}    {pct(m['SG'], m['G'])} | "
                  f"{pct(m['SGvis'], m['Svis'])} / {pct(m['SGint'], m['Sint'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
