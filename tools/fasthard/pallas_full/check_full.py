"""Bit-exactness of the full-system kernel (kernel.py) against the XLA batched engine
(`jaxtari/fast/batch.py make_batched_rollout`), todo.md 6.1.

Per game: B lanes from the booted state (tools/fasthard/states, see make_states.py), lane
b playing the fixed action stream `breakout_random_actions.txt` from offset 7*b (so the
lanes diverge), for N env steps. Compared after EVERY env step: RAM, screen hash,
instruction count, and in mode "fb" the full framebuffer and framebuffer_prev; at the end
every field of the final FastState (framebuffers in mode "fb").

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_full/check_full.py \
      --games pong seaquest --steps 60 --batch 4 --lanes-per-block 2 --mode both
  (--compiled runs the kernel compiled, e.g. Triton on a GPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if "--compiled" not in sys.argv:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import load_state  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxtari.fast import FastState  # noqa: E402
from jaxtari.fast import reference as R  # noqa: E402
from jaxtari.fast.batch import make_batched_rollout  # noqa: E402
import kernel as K  # noqa: E402

GAMES = ("pong", "breakout", "seaquest", "pitfall", "qbert", "battle_zone", "ms_pacman",
         "elevator_action", "montezuma_revenge", "robotank", "road_runner", "space_invaders")


def batch_inputs(game, B, N):
    S0, rom, kind, cfg = load_state(game)
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    acts = np.asarray(R.load_actions(), np.int32)
    actions = np.stack([acts[7 * b: 7 * b + N] for b in range(B)])
    return SB, rom, kind, cfg, jnp.asarray(actions)


def first_diff(a, b):
    """First (lane, frame) where per-frame arrays [B, H, ...] differ."""
    a, b = np.asarray(a), np.asarray(b)
    d = np.any((a != b).reshape(a.shape[0], a.shape[1], -1), axis=2)
    if not d.any():
        return None
    lane, fr = np.argwhere(d)[np.argmin(np.argwhere(d)[:, 1])]
    return dict(lane=int(lane), frame=int(fr))


def check(game, N, B, lpb, mode, compiled, compiler_params=None):
    SB, rom, kind, cfg, actions = batch_inputs(game, B, N)
    rec = mode == "fb"
    t = time.time()
    ref = jax.jit(make_batched_rollout(rom, kind, cfg, mode=mode, record_fb=rec))(SB, actions)
    jax.block_until_ready(ref["ram"])
    t_ref = time.time() - t
    roll = K.make_kernel_rollout(rom, kind, cfg, mode=mode, lanes_per_block=lpb, record_fb=rec,
                                 interpret=not compiled, compiler_params=compiler_params)
    t = time.time()
    out = jax.jit(roll)(SB, actions)
    jax.block_until_ready(out["ram"])
    t_k = time.time() - t
    res = dict(game=game, mode=mode, steps=N, batch=B, lanes_per_block=lpb,
               ref_s=round(t_ref, 1), kernel_s=round(t_k, 1), per_frame={}, final={})
    keys = ["ram", "screen_hash", "instructions"] + (["fb", "fb_prev"] if rec else [])
    for k in keys:
        res["per_frame"][k] = first_diff(out[k], ref[k])
    Sk, Sr = out["state"], ref["state"]
    bad = []
    for f in FastState._fields:
        if f == "cx_miss" or (mode == "hash" and f in ("framebuffer", "framebuffer_prev")):
            continue
        a, b = np.asarray(getattr(Sk, f)), np.asarray(getattr(Sr, f))
        if a.shape != b.shape or not np.array_equal(a.astype(np.int64), b.astype(np.int64)):
            bad.append(f)
    res["final"]["mismatching_fields"] = bad
    res["frames_per_lane"] = int(np.asarray(ref["instructions"]).shape[1])
    res["instructions_total"] = int(np.asarray(ref["instructions"]).sum())
    res["exact"] = all(v is None for v in res["per_frame"].values()) and not bad
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lanes-per-block", type=int, default=2)
    ap.add_argument("--mode", choices=("fb", "hash", "both"), default="both")
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cp = None
    if a.compiled:
        from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
        cp = plgpu.CompilerParams(num_warps=4, num_stages=1)
    modes = ("fb", "hash") if a.mode == "both" else (a.mode,)
    results = []
    for g in a.games:
        for m in modes:
            r = check(g, a.steps, a.batch, a.lanes_per_block, m, a.compiled, cp)
            results.append(r)
            print(json.dumps(r), flush=True)
            if a.out:
                Path(a.out).write_text(json.dumps(results, indent=1))
    n_ok = sum(r["exact"] for r in results)
    print(f"EXACT {n_ok}/{len(results)}")


if __name__ == "__main__":
    main()
