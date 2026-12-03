"""Classify the dependencies the exact shadow method still misses (todo.md 5.3).

A missed pair (o, u) at horizon H: the exact interventions change cell o (any of
+-1, +-16) and "shadow + boundary" predicts no change for either sign. For a sample of
causes per scene, miss_trace.jl runs the exact +-1 interventions instruction by
instruction and reports i1 (first PC divergence from the unperturbed path) and io1
(first TIA / RIOT read value divergence). Classes, in order:

  +-16 only        the +-1 interventions leave o unchanged; only +-16 changes it
  unsupported      the pass marked a decision of (u, d) it cannot flip (before i1)
  I/O, same path   no PC divergence within H, but a TIA / RIOT read differs
                   (collisions, timers, paddle: state the locked path holds fixed)
  I/O -> decision  a TIA / RIOT read differs first, then the path diverges
  nested           the first divergence is a decision the pass flips, the miss comes
                   after it (a second decision, or the flip interacting with u)
  unexplained      none of the above (expected 0: the shadow interior is exact on
                   the recorded path with the recorded I/O)

  python3 misses.py request --root results/p1_gradcal [--per-scene 8]
  (run miss_trace.jl on every <scene>_miss.req, see run_misses.sh)
  python3 misses.py classify --root results/p1_gradcal
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load_interventions, signed  # noqa: E402

HS = (1, 64)
CLASSES = ("+-16 only", "unsupported", "I/O, same path", "I/O -> decision", "nested", "unexplained")


def _scenes(root: Path):
    for f in sorted((root / "boundary").glob("*_shadow.npz")):
        game, fstar = re.match(r"(.+)_f(\d+)_shadow$", f.stem).groups()
        yield game, int(fstar), f


def _missed(root, game, fstar, sz, H):
    """Missed pairs at H: (D[d, o, u] exact, missed[o, u], deltas)."""
    deltas, ram0, base, ram = load_interventions(root / "interventions" / f"{game}_f{fstar}.bin")
    D = np.transpose(signed(ram[:, :, H - 1, :].astype(np.int64) - base[H - 1][None, None, :]), (0, 2, 1))
    hi = list(sz["horizons"]).index(H)
    G = (signed(np.round(sz["D_p"][hi])) != 0) | (signed(np.round(sz["D_m"][hi])) != 0)
    off = ~np.eye(128, dtype=bool)
    return D, (D != 0).any(0) & ~G & off, list(deltas)


def request(root: Path, per_scene: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for game, fstar, f in _scenes(root):
        sz = np.load(f)
        us = set()
        for H in HS:
            _, miss, _ = _missed(root, game, fstar, sz, H)
            us |= set(np.nonzero(miss.any(0))[0].tolist())
        pick = sorted(rng.choice(sorted(us), min(per_scene, len(us)), replace=False).tolist()) if us else []
        with open(root / "boundary" / f"{game}_f{fstar}_miss.req", "w") as fh:
            for u in pick:
                fh.write(f"{u} 1\n{u} -1\n")
        print(f"{game}_f{fstar}: {len(us)} causes with misses, {len(pick)} sampled")


def classify(root: Path):
    out = defaultdict(Counter)
    per_game = defaultdict(Counter)
    for game, fstar, f in _scenes(root):
        res = root / "boundary" / f"{game}_f{fstar}_miss.txt"
        if not res.exists():
            continue
        sz = np.load(f)
        tr = {}
        for line in res.read_text().split("\n"):
            if line.strip():
                u, d, i1, io1 = (int(v) for v in line.split())
                tr[(u, d)] = (i1, io1)
        dec_i = sz["dec_i"]
        flipped = defaultdict(set)
        for k, u, d in sz["pairs"]:
            flipped[(int(u), int(d))].add(int(dec_i[k]))
        unsup = defaultdict(list)
        for i, u, d in sz["unsup"]:
            unsup[(int(u), int(d))].append(int(i))
        sampled = sorted({u for u, _ in tr})
        for H in HS:
            D, miss, deltas = _missed(root, game, fstar, sz, H)
            ip, im = deltas.index(1), deltas.index(-1)
            for u in sampled:
                for o in np.nonzero(miss[:, u])[0]:
                    if D[ip, o, u] == 0 and D[im, o, u] == 0:
                        c = CLASSES[0]
                    else:
                        d = 1 if D[ip, o, u] != 0 else -1
                        i1, io1 = tr[(u, d)]
                        if any(i1 < 0 or i < i1 for i in unsup[(u, d)]):
                            c = CLASSES[1]
                        elif i1 < 0:
                            c = CLASSES[2] if io1 >= 0 else CLASSES[5]
                        elif 0 <= io1 <= i1:
                            c = CLASSES[3]
                        elif (i1 - 1) in flipped[(u, d)]:     # i1 = first PC after the decision
                            c = CLASSES[4]
                        else:
                            c = CLASSES[5]
                    out[H][c] += 1
                    per_game[(game, H)][c] += 1
    (root / "misses.json").write_text(json.dumps(
        dict(total={str(H): dict(out[H]) for H in HS},
             per_game={f"{g} H={H}": dict(c) for (g, H), c in per_game.items()}), indent=1))
    pct = lambda x, y: f"{100 * x / y:5.1f}%" if y else "   — "
    for H in HS:
        n = sum(out[H].values())
        print(f"H={H}: {n} missed (cell, cause) pairs of the sampled causes")
        for c in CLASSES:
            print(f"  {c:16s} {out[H][c]:6d}  {pct(out[H][c], n)}")
    print("\nper game (H=64):")
    for g in sorted({g for g, _ in per_game}):
        c = per_game[(g, 64)]
        n = sum(c.values())
        print(f"  {g:18s} {n:5d}  " + "  ".join(f"{k}: {pct(c[k], n).strip()}" for k in CLASSES if c[k]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("request", "classify"))
    ap.add_argument("--root", type=Path, default=Path("results/p1_gradcal"))
    ap.add_argument("--per-scene", type=int, default=8)
    a = ap.parse_args(argv)
    if a.mode == "request":
        request(a.root, a.per_scene)
        return 0
    return classify(a.root)


if __name__ == "__main__":
    raise SystemExit(main())
