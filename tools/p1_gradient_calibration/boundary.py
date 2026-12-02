"""Combine the interior term and the flip runs into Delta_hat (BOUNDARY.md).

For a scene with <scene>_bpass.npz (boundary_pass.py) and <scene>_flips.bin
(flip_runs.jl):

    Delta_hat_d[h, o, u] = d * J_d[h, o, u] + sum_{k flipped by (u, d)} (y_flip,k - y)[h, o]

with the byte difference taken signed (mod 256 into -128..127). Writes
<scene>_boundary.npz with D_p / D_m (Delta_hat for d = +1 / -1), I_p / I_m (the
interior term alone, d * J_d), the horizons, and the per-decision effects
eff[k, h, o] = signed(y_flip,k - y) and screen flags vis[k, h], next to the decision
list and the (decision, cause, sign) pairs of the pass.

  python3 tools/p1_gradient_calibration/boundary.py results/p1_gradcal/boundary/pong_f120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def signed(a):
    return ((a.astype(np.int64) + 128) % 256) - 128


def load_flips(path: Path):
    raw = path.read_bytes()
    hmax, n = (int(v) for v in np.frombuffer(raw[:8], np.int32))
    off = 8
    base = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
    off += hmax * 128
    ram = np.empty((n, hmax, 128), np.uint8)
    vis = np.empty((n, hmax), np.uint8)
    for k in range(n):
        ram[k] = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
        off += hmax * 128
        vis[k] = np.frombuffer(raw[off:off + hmax], np.uint8)
        off += hmax
    return base, ram, vis


def combine(prefix: Path):
    z = np.load(f"{prefix}_bpass.npz")
    base, ram, vis = load_flips(Path(f"{prefix}_flips.bin"))
    if not np.array_equal(base, z["ram_frames"]):
        raise SystemExit(f"{prefix}: jutari unflipped RAM != jaxtari recording")
    hz = z["horizons"]
    hi = [int(h) - 1 for h in hz]
    eff = signed(ram[:, hi, :].astype(np.int64) - base[None, hi, :])         # k, h, o
    I = {1: z["J_p"].astype(np.float64), -1: -z["J_m"].astype(np.float64)}   # d * J_d
    D = {d: I[d].copy() for d in (1, -1)}
    for k, u, d in z["pairs"]:
        D[int(d)][:, :, u] += eff[k]
    return dict(D_p=D[1], D_m=D[-1], I_p=I[1], I_m=I[-1], horizons=hz,
                eff=eff.astype(np.int16), vis=vis[:, hi], dec_i=z["dec_i"],
                dec_kind=z["dec_kind"], dec_value=z["dec_value"], dec_pc=z["dec_pc"],
                pairs=z["pairs"], unsup=z["unsup"], ram0=z["ram0"],
                ram_frames=z["ram_frames"], n_instr=z["n_instr"],
                n_ctrl_instances=z["n_ctrl_instances"],
                n_indexed_instances=z["n_indexed_instances"],
                seconds=float(z["seconds_p"]) + float(z["seconds_m"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+", type=Path,
                    help="<dir>/<scene> (the _bpass.npz / _flips.bin prefix)")
    a = ap.parse_args(argv)
    for p in a.prefixes:
        r = combine(p)
        np.savez_compressed(f"{p}_boundary.npz", **r)
        print(f"{p.name}: {len(r['dec_i'])} decisions, {len(r['pairs'])} pairs -> "
              f"{p.name}_boundary.npz", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
