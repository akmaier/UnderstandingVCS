"""Surrogate Jacobians d RAM(f*+H) / d RAM(f*) for the Paper-1 gradient-calibration study.

Loads a scene recorded by record_scene.py and replays the full-system SOFT-STE
step over it (`jaxtari.diff.soft_replay.soft_system_replay`). For each
relaxation setting (branch-gate sharpness alpha, address-relaxation temperature
T; `jaxtari.diff.soft_step.set_relaxation`) it computes, by forward mode (one
`jax.jvp` per RAM cause u, on a single trajectory), the Jacobian of the RAM
after each horizon H with respect to the RAM at f*.

Validity gate (asserted): the replay's forward RAM after every horizon equals
the recorded hard RAM bit for bit, for every setting (Theorem 1).

Writes <out>/<scene>_a<alpha>_T<T>.npz with J[h, o, u] (float32), the horizons
and the timing.

  jaxtari/.venv/bin/python tools/p1_gradient_calibration/jacobian.py \
      results/p1_gradcal/scenes/pong_f120.npz --settings 10:0,3:0,30:0,10:0.25,10:1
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
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "jaxtari"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import importlib  # noqa: E402
soft_step = importlib.import_module("jaxtari.diff.soft_step")  # the module (the package re-exports the function)
from jaxtari.diff.soft_replay import SoftTrace, soft_system_replay  # noqa: E402
from jaxtari.diff.soft_state import SoftBus, SoftCPUState  # noqa: E402

HORIZONS = (1, 4, 16, 64)


def load_scene(path: Path):
    z = np.load(path)
    trace = SoftTrace(**{k: jnp.asarray(z[k]) for k in SoftTrace._fields})
    state = SoftCPUState(**{k: jnp.float32(z[f"init_{k}"]) for k in SoftCPUState._fields})
    bus = SoftBus(ram=jnp.asarray(z["ram0"], jnp.float32), rom=jnp.asarray(z["rom"]))
    return z, trace, state, bus


def make_fn(trace, state0, bus0, ends):
    """ram(f*) -> RAM after each horizon frame, replaying segment by segment."""
    starts = (0,) + tuple(ends[:-1])
    segs = [jax.tree.map(lambda a, s=s, e=e: a[s:e], trace) for s, e in zip(starts, ends)]

    def f(ram):
        state, bus = state0, bus0._replace(ram=ram)
        outs = []
        for seg in segs:
            state, bus = soft_system_replay(state, bus, seg)
            outs.append(bus.ram)
        return jnp.stack(outs)
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--settings", default="10:0,3:0,30:0,10:0.25,10:1",
                    help="comma-separated alpha:T pairs")
    ap.add_argument("--out", type=Path, default=REPO / "results/p1_gradcal/jacobians")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    z, trace, state0, bus0 = load_scene(a.scene)
    fe = z["frame_end"]
    hz = [h for h in HORIZONS if h <= len(fe)]
    ends = tuple(int(fe[h - 1]) for h in hz)
    hard = np.stack([z["ram"][e - 1] for e in ends]).astype(np.float32)
    ram0 = bus0.ram
    for setting in a.settings.split(","):
        alpha, T = (float(x) for x in setting.split(":"))
        soft_step.set_relaxation(alpha=alpha, addr_T=T)
        f = make_fn(trace, state0, bus0, ends)       # traced after the knobs are set
        jvp = jax.jit(lambda t: jax.jvp(f, (ram0,), (t,)))
        t0 = time.time()
        J = np.zeros((len(hz), 128, 128), np.float32)
        for u in range(128):
            y, dy = jvp(jnp.zeros(128, jnp.float32).at[u].set(1.0))
            if u == 0:
                y = np.asarray(y)
                if not np.array_equal(y, hard):
                    bad = np.argwhere(y != hard)[:5].tolist()
                    raise SystemExit(f"forward != hard RAM for alpha={alpha} T={T}: {bad}")
                compile_s = time.time() - t0
            J[:, :, u] = np.asarray(dy)
        dt = time.time() - t0
        out = a.out / f"{a.scene.stem}_a{alpha:g}_T{T:g}.npz"
        ram_frames = np.stack([z["ram"][e - 1] for e in fe]).astype(np.uint8)
        np.savez_compressed(out, J=J, horizons=np.asarray(hz), alpha=alpha, T=T,
                            ram0=np.asarray(z["ram0"], np.uint8), ram_frames=ram_frames,
                            n_instr=int(ends[-1]), seconds=dt, compile_seconds=compile_s)
        print(f"{a.scene.stem} alpha={alpha:g} T={T:g}: {ends[-1]} instr, forward exact, "
              f"J nonzero {int((J != 0).sum())}, {dt:.0f}s (compile {compile_s:.0f}s) -> {out.name}",
              flush=True)
    soft_step.set_relaxation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
