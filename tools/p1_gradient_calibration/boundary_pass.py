"""Boundary-term pass for one scene (BOUNDARY.md): interior Jacobians and flip requests.

Loads a scene recorded by record_scene.py. For d = +1 and d = -1 it runs
`jaxtari.diff.soft_boundary.boundary_pass` with the one-sided address rule for d.
That gives the interior Jacobian J_d and, per instruction, the causes whose unit step
flips a decision. The forward RAM after every frame must equal the recording
(asserted).

Writes
  <out>/<scene>_bpass.npz  J_p[h, o, u], J_m[h, o, u] at the horizons, the distinct
                           flipped decisions (dec_i, dec_kind, dec_value, dec_pc), the
                           (decision, cause, sign) pairs, the unsupported moves, and
                           counts / timing;
  <out>/<scene>_flips.req  the flip_runs.jl request for those decisions.

  jaxtari/.venv/bin/python tools/p1_gradient_calibration/boundary_pass.py \
      results/p1_gradcal/scenes/pong_f120.npz --hmax 16
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                           + " --xla_cpu_multi_thread_eigen=false").strip()
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "jaxtari"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

soft_step = importlib.import_module("jaxtari.diff.soft_step")  # the module (the package re-exports the function)
from jaxtari.diff.soft_boundary import K_UNSUP, boundary_pass  # noqa: E402
from jacobian import HORIZONS, load_scene  # noqa: E402

# Opcodes whose execution is a decision instance: branches, JMP (ind), RTS, RTI, BRK,
# and every instruction with an indexed / indirect data address.
_CTRL = {0x10, 0x30, 0x50, 0x70, 0x90, 0xB0, 0xD0, 0xF0, 0x6C, 0x60, 0x40, 0x00}


def _indexed_opcodes():
    from jaxtari.cpu.tables import ADDRESSING_MODE_TABLE
    modes = np.asarray(ADDRESSING_MODE_TABLE)
    return {op for op in range(256) if modes[op] in (3, 4, 6, 7, 9, 10)}


def state_before(z, i):
    """(A, X, Y, SP, PC, P) and RAM of the hard machine before instruction i."""
    if i == 0:
        regs = [z[f"init_{k}"] for k in ("A", "X", "Y", "SP", "PC", "P")]
        ram = z["ram0"]
    else:
        regs = [z[k][i - 1] for k in ("A", "X", "Y", "SP", "PC", "P")]
        ram = z["ram"][i - 1]
    return [int(v) for v in regs], np.asarray(ram, np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--hmax", type=int, default=16, help="frames after f* to use")
    ap.add_argument("--out", type=Path, default=None,
                    help="output dir (default: <scene dir>/../boundary)")
    a = ap.parse_args(argv)
    out_dir = a.out or a.scene.parent.parent / "boundary"
    out_dir.mkdir(parents=True, exist_ok=True)
    z, trace, state0, bus0 = load_scene(a.scene)
    fe = np.asarray(z["frame_end"][:a.hmax], np.int64)
    hz = [h for h in HORIZONS if h <= len(fe)]
    hard = np.stack([z["ram"][e - 1] for e in fe]).astype(np.float32)

    J, codes, secs = {}, {}, {}
    for d in (1, -1):
        soft_step.set_relaxation(addr_onesided=d)
        t0 = time.time()
        r = boundary_pass(state0, bus0, trace, fe, d)
        secs[d] = time.time() - t0
        if not np.array_equal(r["ram"], hard):
            bad = np.argwhere(r["ram"] != hard)[:5].tolist()
            raise SystemExit(f"forward != hard RAM for d={d}: {bad}")
        J[d] = r["J"][[h - 1 for h in hz]]
        codes[d] = r["code"]
        opcode = r["opcode"]
    soft_step.set_relaxation()

    # Distinct decisions (instruction, code) over both signs, and who flips them.
    keys, pairs, unsup = {}, [], []
    for d in (1, -1):
        for i, u in zip(*np.nonzero(codes[d])):
            c = int(codes[d][i, u])
            if c >> 16 == K_UNSUP:
                unsup.append((int(i), int(u), d))
                continue
            k = keys.setdefault((int(i), c), len(keys))
            pairs.append((k, int(u), d))
    dec = sorted(keys, key=keys.get)
    dec_i = np.array([i for i, _ in dec], np.int64)
    dec_kind = np.array([c >> 16 for _, c in dec], np.int64)
    dec_value = np.array([c & 0xFFFF for _, c in dec], np.int64)
    dec_pc = np.array([state_before(z, i)[0][4] for i in dec_i], np.int64)

    ops = opcode.astype(np.int64)
    n_ctrl = int(np.isin(ops, list(_CTRL)).sum())
    n_idx = int(np.isin(ops, list(_indexed_opcodes())).sum())
    stem = a.scene.stem
    np.savez_compressed(
        out_dir / f"{stem}_bpass.npz", J_p=J[1], J_m=J[-1], horizons=np.asarray(hz),
        dec_i=dec_i, dec_kind=dec_kind, dec_value=dec_value, dec_pc=dec_pc,
        pairs=np.asarray(pairs, np.int64).reshape(-1, 3),
        unsup=np.asarray(unsup, np.int64).reshape(-1, 3),
        ram0=np.asarray(z["ram0"], np.uint8), ram_frames=hard.astype(np.uint8),
        n_instr=int(fe[-1]), n_ctrl_instances=n_ctrl, n_indexed_instances=n_idx,
        seconds_p=secs[1], seconds_m=secs[-1])

    with open(out_dir / f"{stem}_flips.req", "wb") as f:
        np.asarray([len(fe), *fe, len(dec)], "<i4").tofile(f)
        for (i, c) in dec:
            regs, ram = state_before(z, i)
            np.asarray([i, c >> 16, c & 0xFFFF, *regs], "<i4").tofile(f)
            ram.tofile(f)
    print(f"{stem}: {fe[-1]} instr over {len(fe)} frames, forward exact, "
          f"{n_ctrl} control + {n_idx} indexed decision instances, {len(dec)} flipped "
          f"(kinds {np.bincount(dec_kind, minlength=5)[1:].tolist()}), {len(pairs)} cause pairs, "
          f"{len(unsup)} unsupported; {secs[1]:.0f}s + {secs[-1]:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
