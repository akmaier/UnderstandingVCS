"""Exact difference propagation for one scene (todo.md section 5, BOUNDARY.md).

Runs `jaxtari.diff.shadow.shadow_pass` on a scene recorded by record_scene.py with
256 lanes (every RAM cell +1 and -1) or, with --joystick, 4 lanes (UP / DOWN / LEFT /
RIGHT held: SWCHA bits 4 / 5 / 6 / 7 cleared on every read). The base lane must
reproduce the recorded RAM and registers after every frame (asserted).

Writes
  <out>/<scene>_spass.npz   D_p[h, o, u], D_m[h, o, u] (exact interior along the locked
                            path) at the horizons, the flipped decisions and the
                            (decision, cause, sign) pairs, as boundary_pass.py;
  <out>/<scene>_sflips.req  the flip_runs.jl request.
With --joystick: <scene>_sjpass.npz (D[h, o, j], pairs (decision, j)) and
<scene>_sjflips.req.

  jaxtari/.venv/bin/python tools/p1_gradient_calibration/shadow_run.py \
      results/p1_gradcal/scenes/pong_f120.npz --hmax 64 [--joystick]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import boundary_pass as bp     # sets the single-thread / CPU environment first
from boundary_pass import HORIZONS, K_UNSUP, state_before
from jaxtari.diff.shadow import shadow_pass

JOY_BITS = (0x10, 0x20, 0x40, 0x80)       # UP, DOWN, LEFT, RIGHT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--hmax", type=int, default=64)
    ap.add_argument("--joystick", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out_dir = a.out or a.scene.parent.parent / "boundary"
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(a.scene)
    fe = np.asarray(z["frame_end"][:a.hmax], np.int64)
    hz = [h for h in HORIZONS if h <= len(fe)]
    hard = np.stack([z["ram"][e - 1] for e in fe]).astype(np.uint8)
    hard_regs = np.stack([[int(z[k][e - 1]) for k in ("A", "X", "Y", "P")] for e in fe])

    if a.joystick:
        delta = np.zeros((4, 128), np.int64)
        joy, sign_of = list(JOY_BITS), lambda u: (u, 0)
    else:
        delta = np.concatenate([np.eye(128, dtype=np.int64), -np.eye(128, dtype=np.int64)])
        joy, sign_of = None, lambda u: (u % 128, 1 if u < 128 else -1)
    t0 = time.time()
    r = shadow_pass(z, fe, delta, joy)
    secs = time.time() - t0
    if not (np.array_equal(r["base_ram"], hard) and np.array_equal(r["base_regs"], hard_regs)):
        bad = np.argwhere(r["base_ram"] != hard)[:5].tolist()
        raise SystemExit(f"base lane != recording: RAM {bad}, regs equal "
                         f"{np.array_equal(r['base_regs'], hard_regs)}")

    keys, pairs, unsup = {}, [], []
    for i, u, c in r["dec"]:
        cu, d = sign_of(int(u))
        if int(c) >> 16 == K_UNSUP:
            unsup.append((int(i), cu, d))
            continue
        k = keys.setdefault((int(i), int(c)), len(keys))
        pairs.append((k, cu, d))
    dec = sorted(keys, key=keys.get)
    dec_i = np.array([i for i, _ in dec], np.int64)
    D = r["D"][[h - 1 for h in hz]]
    stem = a.scene.stem
    common = dict(horizons=np.asarray(hz), dec_i=dec_i,
                  dec_kind=np.array([c >> 16 for _, c in dec], np.int64),
                  dec_value=np.array([c & 0xFFFF for _, c in dec], np.int64),
                  dec_pc=np.array([state_before(z, i)[0][4] for i in dec_i], np.int64),
                  pairs=np.asarray(pairs, np.int64).reshape(-1, 3),
                  unsup=np.asarray(unsup, np.int64).reshape(-1, 3),
                  ram0=np.asarray(z["ram0"], np.uint8), ram_frames=hard,
                  n_instr=int(fe[-1]), n_decision_instances=len(r["dec"]), seconds=secs)
    if a.joystick:
        np.savez_compressed(out_dir / f"{stem}_sjpass.npz", D=D, **common)
        req = out_dir / f"{stem}_sjflips.req"
    else:
        np.savez_compressed(out_dir / f"{stem}_spass.npz", D_p=D[:, :, :128], D_m=D[:, :, 128:], **common)
        req = out_dir / f"{stem}_sflips.req"
    with open(req, "wb") as f:
        np.asarray([len(fe), *fe, len(dec)], "<i4").tofile(f)
        for (i, c) in dec:
            regs, ram = state_before(z, i)
            np.asarray([i, c >> 16, c & 0xFFFF, *regs], "<i4").tofile(f)
            ram.tofile(f)
    print(f"{stem}{' joystick' if a.joystick else ''}: {fe[-1]} instr over {len(fe)} frames, "
          f"base lane exact, {len(dec)} flipped decisions, {len(pairs)} pairs, {len(unsup)} "
          f"unsupported; {secs:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
