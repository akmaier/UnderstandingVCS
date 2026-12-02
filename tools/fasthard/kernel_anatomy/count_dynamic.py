"""Dynamic control-flow counts of the batched engine: how often each while / cond
of one instruction step actually runs (per outer step), measured with host
callbacks patched into `jax.lax.while_loop` / `jax.lax.cond` (the engine is not
modified). Combined with the static kernel counts of `anatomy.py` this gives the
number of kernels launched per instruction step.

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/kernel_anatomy/count_dynamic.py \
      --game seaquest --batch 256
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

COUNTS = collections.Counter()
_orig_while, _orig_cond = jax.lax.while_loop, jax.lax.cond


def _tag(fn):
    code = fn.__code__
    return f"{Path(code.co_filename).name}:{code.co_firstlineno}:{fn.__qualname__.split('.<locals>.')[-1]}"


def _bump(tag):
    def cb():
        COUNTS[tag] += 1
    return cb


def while_loop(cond_fun, body_fun, init):
    tag = "while " + _tag(body_fun)

    def body(c):
        jax.debug.callback(_bump(tag), ordered=False)
        return body_fun(c)
    return _orig_while(cond_fun, body, init)


def cond(pred, true_fun, false_fun, *ops):
    tag = "cond-true " + _tag(true_fun)

    def t(*a):
        jax.debug.callback(_bump(tag), ordered=False)
        return true_fun(*a)
    return _orig_cond(pred, t, false_fun, *ops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from common import load_state  # noqa: PLC0415
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    S0, rom, kind, cfg = load_state(args.game)
    B = args.batch
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    acts = jnp.asarray(np.random.default_rng(0).integers(0, 18, (B, args.frames)), jnp.int32)
    jax.lax.while_loop, jax.lax.cond = while_loop, cond
    try:
        roll = make_batched_rollout(rom, kind, cfg, mode="hash")
        f = jax.jit(lambda s, a: roll(s, a)["instructions"])
        t = time.time()
        n = np.asarray(jax.block_until_ready(f(SB, acts)))
        jax.effects_barrier()
    finally:
        jax.lax.while_loop, jax.lax.cond = _orig_while, _orig_cond
    res = dict(game=args.game, batch=B, frames=args.frames, wall_s=round(time.time() - t, 1),
               instr_total=int(n.sum()), instr_max_lane=int(n.sum(axis=1).max()),
               counts=dict(COUNTS))
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
