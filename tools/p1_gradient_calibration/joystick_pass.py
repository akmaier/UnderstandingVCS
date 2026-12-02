"""Joystick as a cause (BOUNDARY.md, todo.md 3.3): interior term + flip requests.

The causes are the four P0 directions, entering through the value of every SWCHA
read: holding UP / DOWN / LEFT / RIGHT clears bit 4 / 5 / 6 / 7 at every read, a
step of -16 / -32 / -64 / -128 (`soft_boundary.boundary_pass(joy_steps=...,
ram_causes=False)`, one-sided address rule for d = -1). Writes
<out>/<scene>_jpass.npz (J[h, o, j], the joystick decisions and (decision, j) pairs)
and <out>/<scene>_jflips.req for flip_runs.jl. Paddle games read no SWCHA directions.

  jaxtari/.venv/bin/python tools/p1_gradient_calibration/joystick_pass.py \
      results/p1_gradcal/scenes/space_invaders_f120.npz --hmax 64
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import boundary_pass as bp     # sets the single-thread / CPU environment first
from boundary_pass import HORIZONS, K_UNSUP, load_scene, soft_step, state_before
from jaxtari.diff.soft_boundary import boundary_pass

DIRS = ("UP", "DOWN", "LEFT", "RIGHT")
STEPS = (-16, -32, -64, -128)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--hmax", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out_dir = a.out or a.scene.parent.parent / "boundary"
    out_dir.mkdir(parents=True, exist_ok=True)
    z, trace, state0, bus0 = load_scene(a.scene)
    fe = np.asarray(z["frame_end"][:a.hmax], np.int64)
    hz = [h for h in HORIZONS if h <= len(fe)]
    hard = np.stack([z["ram"][e - 1] for e in fe]).astype(np.float32)
    soft_step.set_relaxation(addr_onesided=-1)
    t0 = time.time()
    r = boundary_pass(state0, bus0, trace, fe, -1, joy_steps=STEPS, ram_causes=False)
    secs = time.time() - t0
    soft_step.set_relaxation()
    if not np.array_equal(r["ram"], hard):
        raise SystemExit(f"forward != hard RAM: {np.argwhere(r['ram'] != hard)[:5].tolist()}")
    keys, pairs, unsup = {}, [], []
    for i, j in zip(*np.nonzero(r["code"])):
        c = int(r["code"][i, j])
        if c >> 16 == K_UNSUP:
            unsup.append((int(i), int(j)))
            continue
        pairs.append((keys.setdefault((int(i), c), len(keys)), int(j)))
    dec = sorted(keys, key=keys.get)
    dec_i = np.array([i for i, _ in dec], np.int64)
    stem = a.scene.stem
    n_swcha = int(((np.asarray(z["io_valid"][:fe[-1]]) != 0)
                   & ((np.asarray(z["io_addr"][:fe[-1]]).astype(np.int64) & 0x1287) == 0x280)).sum())
    np.savez_compressed(
        out_dir / f"{stem}_jpass.npz", J=r["J"][[h - 1 for h in hz]], horizons=np.asarray(hz),
        steps=np.asarray(STEPS), dec_i=dec_i,
        dec_kind=np.array([c >> 16 for _, c in dec], np.int64),
        dec_value=np.array([c & 0xFFFF for _, c in dec], np.int64),
        dec_pc=np.array([state_before(z, i)[0][4] for i in dec_i], np.int64),
        pairs=np.asarray(pairs, np.int64).reshape(-1, 2), unsup=np.asarray(unsup, np.int64).reshape(-1, 2),
        ram_frames=hard.astype(np.uint8), n_instr=int(fe[-1]), n_swcha_reads=n_swcha, seconds=secs)
    with open(out_dir / f"{stem}_jflips.req", "wb") as f:
        np.asarray([len(fe), *fe, len(dec)], "<i4").tofile(f)
        for (i, c) in dec:
            regs, ram = state_before(z, i)
            np.asarray([i, c >> 16, c & 0xFFFF, *regs], "<i4").tofile(f)
            ram.tofile(f)
    print(f"{stem}: {fe[-1]} instr, {n_swcha} SWCHA reads, forward exact, {len(dec)} flipped "
          f"decisions, {len(pairs)} (decision, direction) pairs, {len(unsup)} unsupported; "
          f"{secs:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
