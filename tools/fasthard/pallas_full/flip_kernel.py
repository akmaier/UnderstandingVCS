"""Flip rollouts on the full-system kernel (todo.md 6.2): `fast/flip.py
make_flip_rollouts` with `kernel.make_kernel_rollout` in place of the XLA engine.
Same arguments and results (base_ram, ram, changed, base_hash, screen_hash,
instructions, base_instructions); the lane count is padded to whole blocks with lanes of
horizon 0.

Check (seaquest + pong, the four decision kinds, against fast/flip.py AND jutari's
flip_runs.jl):

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/flip_vs_jutari.py prepare seaquest 30 4 /tmp/fj
  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_full/flip_kernel.py run seaquest 4 /tmp/fj
  julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl seaquest 30 4 /tmp/fj/seaquest.req /tmp/fj/seaquest.bin
  python3 tools/fasthard/pallas_full/flip_kernel.py compare seaquest 4 /tmp/fj
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if "--compiled" not in sys.argv:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def make_kernel_flip_rollouts(rom, kind, cfg, horizon: int, mode: str = "hash",
                              lanes_per_block: int = 8, interpret: bool = True,
                              compiler_params=None):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import kernel as K  # noqa: PLC0415
    roll = K.make_kernel_rollout(rom, kind, cfg, mode=mode, lanes_per_block=lanes_per_block,
                                 interpret=interpret, compiler_params=compiler_params)
    L = lanes_per_block

    def flip(S, kinds, values, at, start=None):
        kinds, values, at = (jnp.asarray(x, jnp.int32) for x in (kinds, values, at))
        F = kinds.shape[0]
        single = S.A.ndim == 0
        Bs = 1 if single else F
        if single:
            S = jax.tree_util.tree_map(lambda x: x[None], S)
        flipS = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (F,) + x.shape[1:]), S) if single else S
        allS = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), S, flipS)
        n = Bs + F
        pad = (-n) % L
        if pad:
            allS = jax.tree_util.tree_map(
                lambda x: jnp.concatenate([x, jnp.broadcast_to(x[:1], (pad,) + x.shape[1:])]), allS)
        zb = jnp.zeros((Bs,), jnp.int32)
        zp = jnp.zeros((pad,), jnp.int32)
        flips = tuple(jnp.concatenate([zb, x, zp]) for x in (kinds, values, at))
        hz = jnp.concatenate([jnp.full((n,), horizon, jnp.int32), zp])
        if start is not None:
            fs, k0 = (jnp.asarray(x, jnp.int32).reshape(-1) for x in start)
            fs, k0 = (jnp.broadcast_to(x, (Bs,)) for x in (fs, k0))
            start = tuple(jnp.concatenate([x, jnp.broadcast_to(x, (F,)), zp]) for x in (fs, k0))
        acts = jnp.zeros((n + pad, horizon), jnp.int32)
        out = roll(allS, acts, horizon=hz, flips=flips, start=start)
        bh, fh = out["screen_hash"][:Bs], out["screen_hash"][Bs:n]
        base_for_flip = jnp.broadcast_to(bh, (F,) + bh.shape[1:]) if single else bh
        changed = jnp.any(fh != base_for_flip, axis=-1)
        return dict(base_ram=out["ram"][:Bs], ram=out["ram"][Bs:n], changed=changed,
                    base_hash=bh, screen_hash=fh, instructions=out["instructions"][Bs:n],
                    base_instructions=out["instructions"][:Bs])

    return flip


def run(game, hmax, out):
    import jax  # noqa: PLC0415
    from common import load_state  # noqa: PLC0415
    from jaxtari.fast import reference as R  # noqa: PLC0415
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    out = Path(out)
    z = np.load(out / f"{game}_fast.npz")
    S0, rom, kind, cfg = load_state(game)
    fstar = int((out / f"{game}.fstar").read_text()) if (out / f"{game}.fstar").exists() else 30
    acts = np.asarray(R.load_actions()[:fstar], np.int32)[None]
    rollx = jax.jit(make_batched_rollout(rom, kind, cfg, mode="fb"))
    Sf = jax.tree_util.tree_map(lambda x: x[0], rollx(
        jax.tree_util.tree_map(lambda x: x[None], S0), acts)["state"])
    dec = z["dec"]
    k, v, a = (np.asarray(dec[:, j], np.int32) for j in (1, 2, 0))
    compiled = "--compiled" in sys.argv
    cp = None
    if compiled:
        from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
        cp = plgpu.CompilerParams(num_warps=4, num_stages=1)
    res = jax.jit(make_kernel_flip_rollouts(rom, kind, cfg, hmax, mode="hash", lanes_per_block=4,
                                            interpret=not compiled, compiler_params=cp))(Sf, k, v, a)
    np.savez(out / f"{game}_kernel.npz", base=np.asarray(res["base_ram"][0]),
             ram=np.asarray(res["ram"]), changed=np.asarray(res["changed"]), dec=dec)
    same = (np.array_equal(np.asarray(res["base_ram"][0]), z["base"])
            and np.array_equal(np.asarray(res["ram"]), z["ram"])
            and np.array_equal(np.asarray(res["changed"]), z["changed"]))
    kinds = sorted({int(x) for x in k})
    print(f"{game}: kernel flips vs fast/flip.py: {'IDENTICAL' if same else 'DIFFERENT'} "
          f"({len(dec)} decisions, kinds {kinds}, {hmax} frames)")
    return same


def compare(game, hmax, out):
    """kernel flip results vs jutari flip_runs.jl output (flip_vs_jutari.compare format)."""
    import shutil  # noqa: PLC0415
    import flip_vs_jutari as F  # noqa: PLC0415
    out = Path(out)
    tmp = out / "kernel_cmp"
    tmp.mkdir(exist_ok=True)
    shutil.copy(out / f"{game}_kernel.npz", tmp / f"{game}_fast.npz")
    shutil.copy(out / f"{game}.bin", tmp / f"{game}.bin")
    return F.compare(game, 0, hmax, tmp)


if __name__ == "__main__":
    cmd, game, hmax, out = sys.argv[1:5]
    ok = run(game, int(hmax), out) if cmd == "run" else compare(game, int(hmax), out)
    sys.exit(0 if ok else 1)
