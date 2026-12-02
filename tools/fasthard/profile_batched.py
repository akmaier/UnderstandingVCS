"""Ablation profile of the stage-4 batched engine (fast/batch.py).

Variants: base (mode fb), hash (mode hash), chunk<K>, no_render (render_line_core
replaced by a no-op: timing/CPU only), no_catchup (catch-up redo never taken).
  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/profile_batched.py --batch 64
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from common import hw, load_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--variants", default="base,hash,chunk16,no_render")
    args = ap.parse_args()
    import jaxtari.fast.batch as BM
    S0, rom, kind, cfg = load_state(args.game)
    B = args.batch
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    acts = jnp.asarray(np.random.default_rng(0).integers(0, 18, (B, args.frames)), jnp.int32)
    print(hw(), args)
    orig = BM.render_line_core
    for var in args.variants.split(","):
        BM.render_line_core = orig
        mode, chunk = "fb", 256
        if var == "hash":
            mode = "hash"
        if var.startswith("chunk"):
            chunk = int(var[5:])
        if var == "no_render":
            def fake(S):
                out, row, line, wrote = orig(S)
                return {}, row * 0, line, wrote & False
            BM.render_line_core = fake
        roll = BM.make_batched_rollout(rom, kind, cfg, mode=mode, chunk=chunk)
        f = jax.jit(lambda s, a: roll(s, a)["instructions"])
        t = time.time()
        n = int(np.asarray(f(SB, acts)).sum())
        c = time.time() - t
        t = time.time()
        jax.block_until_ready(f(SB, acts))
        w = time.time() - t
        print(f"{var:10s} B={B}: {n / w:9.0f} instr/s  {B * args.frames / w:7.2f} frames/s "
              f"(wall {w:.2f}s, first {c:.1f}s)", flush=True)
    BM.render_line_core = orig


if __name__ == "__main__":
    main()
