"""Where does batched (vmap) FASTHARD time go? Ablation profile (stage 4, step 1).

Times a jitted `lax.scan` of N instructions from the booted state, batch 1 and
batch B (vmap over B copies with different RAM byte 0x80+lane perturbation is
NOT done: identical lanes still pay every select), for variants:

  full        the stage-3 step (CPU + catch-up loop + post-step with line render)
  no_render   render_line replaced by identity (timing/queue only)
  cpu_only    exec_instruction only (no catch-up loop, no TIA post-step)
  no_fb       full step, framebuffers removed from the carried state

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/profile_batch.py --game seaquest
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from common import hw, load_state  # noqa: E402


def timed(f, *a, reps=2):
    t = time.time()
    jax.block_until_ready(f(*a))
    first = time.time() - t
    best = 1e9
    for _ in range(reps):
        t = time.time()
        jax.block_until_ready(f(*a))
        best = min(best, time.time() - t)
    return first, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--variants", default="full,no_render,cpu_only,no_fb")
    args = ap.parse_args()
    S0, rom, kind, cfg = load_state(args.game)
    import jaxtari.fast.tia_timing as TT
    from jaxtari.fast.cart import make_mapper
    from jaxtari.fast.cpu import make_cpu
    from jaxtari.fast.step import make_step
    print(hw(), f"game={args.game} n={args.n} batch={args.batch}")
    orig = TT.render_line
    for var in args.variants.split(","):
        TT.render_line = (lambda s: {}) if var == "no_render" else orig
        if var == "cpu_only":
            ex = make_cpu(make_mapper(rom, kind))

            def step(s, ex=ex):
                return ex(s, None)[0]
        else:
            step = make_step(rom, kind)
        S = S0
        if var == "no_fb":
            fbz = jnp.zeros((1, 160), jnp.uint8)
            S = S0._replace(framebuffer=fbz, framebuffer_prev=fbz)

        def roll(s, step=step):
            return jax.lax.fori_loop(0, args.n, lambda i, x: step(x), s).ram

        f1 = jax.jit(roll)
        Sb = jax.tree_util.tree_map(lambda x: jnp.stack([x] * args.batch), S)
        fb = jax.jit(jax.vmap(roll))
        c1, t1 = timed(f1, S)
        cb, tb = timed(fb, Sb)
        print(f"{var:10s} b1: {args.n / t1:10.0f} instr/s (first {c1:.1f}s) | "
              f"b{args.batch}: {args.n * args.batch / tb:10.0f} instr/s total "
              f"(first {cb:.1f}s)  ratio {t1 * args.batch / tb:.2f}x", flush=True)
    TT.render_line = orig


if __name__ == "__main__":
    main()
