"""FASTHARD stage-4 throughput benchmark: B lanes x F env steps from a booted state.

Each lane starts from the same booted state and plays its own random action
stream (so the lanes' instruction streams diverge, as flip runs do).
Reports compile (first call) time, best-of-R wall, frames/s and instructions/s
(total over lanes), as JSON lines.

  --engine vmap     stage-3 engine: jax.vmap(lax.scan(env_step)) (full framebuffer)
  --engine batched  stage-4 engine (jaxtari.fast.batch), --mode fb | hash

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/bench.py \
      --game seaquest --batches 1,64 --frames 4 --engine vmap
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import hw, load_state, setup_cache


def build(engine, mode, rom, kind, cfg, unroll=1, chunk=0, conds=True):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    if engine == "vmap":
        from jaxtari.fast import make_step  # noqa: PLC0415
        from jaxtari.fast.frame import BUDGET  # noqa: PLC0415
        from jaxtari.fast.inputs import apply_action, paddle_action  # noqa: PLC0415
        step = make_step(rom, kind)
        legal = jnp.asarray(cfg.legal, jnp.int32)

        def env_step(S, action):          # make_env_step + make_frame, counting instructions
            a = legal[action]
            if cfg.uses_paddles:
                S = paddle_action(S, a, cfg.swap_paddles)
            S = apply_action(S, a, player=cfg.agent_player, paddle_mode=cfg.uses_paddles,
                             swap_paddles=cfg.swap_paddles)
            swap = S.buffer_swap_pending
            S = S._replace(framebuffer=jnp.where(swap, S.framebuffer_prev, S.framebuffer),
                           framebuffer_prev=jnp.where(swap, S.framebuffer, S.framebuffer_prev),
                           buffer_swap_pending=jnp.zeros_like(swap))
            start = S.frame
            S, k = jax.lax.while_loop(lambda c: (c[1] < BUDGET) & (c[0].frame == start),
                                      lambda c: (step(c[0]), c[1] + 1), (S, jnp.int32(0)))
            return S, k

        def lane(S, acts):
            S, ks = jax.lax.scan(env_step, S, acts)
            return S.ram, ks.sum()

        return jax.jit(jax.vmap(lane))
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    roll = make_batched_rollout(rom, kind, cfg, mode=mode, unroll=unroll, chunk=chunk or None,
                                conds=conds)

    def f(SB, acts):
        out = roll(SB, acts)
        return out["ram"][:, -1], out["instructions"].sum(axis=1)
    return jax.jit(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--batches", default="1,64")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--engine", default="vmap")
    ap.add_argument("--mode", default="fb")
    ap.add_argument("--max-seconds", type=float, default=300.0,
                    help="stop the batch sweep once one timed call exceeds this")
    ap.add_argument("--tag", default="")
    ap.add_argument("--unroll", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=0, help="0 = auto (max(64, B/8))")
    ap.add_argument("--no-conds", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    setup_cache(args.cache_dir)
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    S0, rom, kind, cfg = load_state(args.game)
    f = build(args.engine, args.mode, rom, kind, cfg, args.unroll, args.chunk,
              not args.no_conds)
    info = hw()
    print(info, flush=True)
    rows = []
    for B in [int(b) for b in args.batches.split(",")]:
        SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
        acts = jnp.asarray(np.random.default_rng(0).integers(0, 18, (B, args.frames)), jnp.int32)
        try:
            t = time.time()
            ram, ninstr = jax.block_until_ready(f(SB, acts))
            first = time.time() - t
            best = 1e18
            for _ in range(args.repeats):
                t = time.time()
                jax.block_until_ready(f(SB, acts))
                best = min(best, time.time() - t)
        except Exception as e:  # noqa: BLE001  (OOM etc.)
            print(f"B={B}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            break
        n = int(np.asarray(ninstr).sum())
        row = dict(game=args.game, engine=args.engine, mode=args.mode, batch=B,
                   unroll=args.unroll, chunk=args.chunk, tag=args.tag,
                   conds=not args.no_conds,
                   frames_per_lane=args.frames, first_call_s=round(first, 2),
                   wall_s=round(best, 4), frames_per_s=round(B * args.frames / best, 2),
                   instr_per_s=round(n / best, 1), instr_total=n, hw=info)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if best > args.max_seconds:
            break
    if args.out:
        with open(args.out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
