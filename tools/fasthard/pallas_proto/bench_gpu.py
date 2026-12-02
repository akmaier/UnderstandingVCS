"""GPU throughput of the Pallas prototype (cpu_kernel.py, compiled with Triton,
interpret=False, trace=False). NOT RUN YET (written without a GPU): the first GPU measurement
of option (d). Compare with the stage-4 XLA engine (3.2M instr/s, GTX 1080 Ti) and
jutari HARD (3.3M instr/s per CPU thread, 9.5M on 12 threads).

  jaxtari/.venv/bin/python tools/fasthard/pallas_proto/bench_gpu.py --game pong \
      --batches 1024,4096,16384 --n 2000 --lanes-per-block 32 --warps 1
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

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="pong")
    ap.add_argument("--batches", default="1024,4096")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--lanes-per-block", type=int, default=32)
    ap.add_argument("--warps", type=int, default=1)
    args = ap.parse_args()
    import cpu_kernel as K  # noqa: PLC0415
    from common import hw, load_state  # noqa: PLC0415
    from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
    orig = K.pl.pallas_call

    def patched(*a, **kw):
        kw["compiler_params"] = plgpu.CompilerParams(num_warps=args.warps, num_stages=1)
        return orig(*a, **kw)
    K.pl.pallas_call = patched
    S0, rom, kind, cfg = load_state(args.game)
    print(hw(), flush=True)
    run, _ = K.make_kernel_run(rom, args.n, lanes_per_block=args.lanes_per_block,
                               interpret=False, trace=False)
    f = jax.jit(run)
    for B in [int(b) for b in args.batches.split(",")]:
        SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
        ram = np.asarray(SB.ram).copy()
        rng = np.random.default_rng(1)
        ram[np.arange(1, B), rng.integers(0, 128, B - 1)] ^= 1
        fl, r, a = K.pack(SB._replace(ram=jnp.asarray(ram)))
        t = time.time()
        jax.block_until_ready(f(fl, r, a))
        first = time.time() - t
        t = time.time()
        jax.block_until_ready(f(fl, r, a))
        w = time.time() - t
        print(json.dumps(dict(game=args.game, batch=B, n=args.n, lpb=args.lanes_per_block,
                              warps=args.warps, first_s=round(first, 2), wall_s=round(w, 4),
                              instr_per_s=round(B * args.n / w))), flush=True)


if __name__ == "__main__":
    main()
