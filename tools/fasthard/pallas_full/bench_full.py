"""Throughput of the full-system kernel (kernel.py), todo.md 6.3: frames/s and
instructions/s for B lanes x F frames, compiled (Triton on a GPU), second call after
compile, JSON lines.

Workloads:
  random  every lane starts from the booted state and plays its own action stream
          (breakout_random_actions from offset 7*b), as fast/bench.py --engine batched;
  flip    the flip workload of tools/fasthard/jutari_flip_bench.jl: boot, 10 frames of
          actions (3, 4, 1, 0, 11, 12, 2, 5, 0, 1), then lanes whose RAM byte (l mod 128)
          is increased by l run F NOOP frames (jutari: 665 frames/s on 1 M3 Pro thread,
          1,929 on 12, seaquest 96 lanes x 40 frames).

  python tools/fasthard/pallas_full/bench_full.py --game seaquest --workload flip \
      --batches 96,1024,4096 --frames 40 --lanes-per-block 32 --warps 4 --mode hash
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def flip_start(game):
    import jax  # noqa: PLC0415
    from common import load_state  # noqa: PLC0415
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    S0, rom, kind, cfg = load_state(game)
    acts = np.array([[3, 4, 1, 0, 11, 12, 2, 5, 0, 1]], np.int32)
    roll = jax.jit(make_batched_rollout(rom, kind, cfg, mode="fb"))
    S = roll(jax.tree_util.tree_map(lambda x: x[None], S0), acts)["state"]
    return jax.tree_util.tree_map(lambda x: x[0], S), rom, kind, cfg


def lanes(S0, B, workload, F):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from jaxtari.fast import reference as R  # noqa: PLC0415
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    if workload == "flip":
        ram = np.asarray(SB.ram).astype(np.int64)
        idx = np.arange(B)
        ram[idx, idx % 128] = (ram[idx, idx % 128] + idx + 1) & 0xFF    # jutari: lane l = idx+1
        SB = SB._replace(ram=jnp.asarray(ram.astype(np.uint8)))
        return SB, jnp.zeros((B, F), jnp.int32)
    acts = np.asarray(R.load_actions(), np.int32)
    n = len(acts)
    actions = np.stack([np.take(acts, np.arange(7 * b, 7 * b + F) % n) for b in range(B)])
    return SB, jnp.asarray(actions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--workload", choices=("random", "flip"), default="random")
    ap.add_argument("--batches", default="1024")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--lanes-per-block", type=int, default=32)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--mode", choices=("hash", "fb"), default="hash")
    ap.add_argument("--interpret", action="store_true", help="CPU interpret mode (smoke test)")
    a = ap.parse_args()
    import jax  # noqa: PLC0415
    from common import hw, load_state  # noqa: PLC0415
    import kernel as K  # noqa: PLC0415
    if a.workload == "flip":
        S0, rom, kind, cfg = flip_start(a.game)
    else:
        S0, rom, kind, cfg = load_state(a.game)
    cp = None
    if not a.interpret:
        from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
        cp = plgpu.CompilerParams(num_warps=a.warps, num_stages=1)
    roll = jax.jit(K.make_kernel_rollout(rom, kind, cfg, mode=a.mode, lanes_per_block=a.lanes_per_block,
                                         interpret=a.interpret, compiler_params=cp))
    print(hw(), flush=True)
    for B in [int(b) for b in a.batches.split(",")]:
        Bp = -(-B // a.lanes_per_block) * a.lanes_per_block
        SB, acts = lanes(S0, Bp, a.workload, a.frames)
        t = time.time()
        out = roll(SB, acts)
        jax.block_until_ready(out["ram"])
        first = time.time() - t
        t = time.time()
        out = roll(SB, acts)
        jax.block_until_ready(out["ram"])
        w = time.time() - t
        n = int(np.asarray(out["instructions"]).sum())
        print(json.dumps(dict(engine="pallas_full", game=a.game, workload=a.workload, mode=a.mode,
                              batch=Bp, frames=a.frames, lpb=a.lanes_per_block, warps=a.warps,
                              first_s=round(first, 2), wall_s=round(w, 4),
                              frames_per_s=round(Bp * a.frames / w, 1),
                              instr_per_s=round(n / w), instr_total=n)), flush=True)


if __name__ == "__main__":
    main()
