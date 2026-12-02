"""Bit-exactness check of the Pallas prototype (cpu_kernel.py, interpret=True)
against the FASTHARD engine (`make_step(rom, kind, cpu="micro")`, vmapped + scanned):
PC, A, X, Y, SP, P, cycles, scanline, frame and a RAM hash after EVERY instruction,
plus all 128 RAM bytes at the end, for B lanes (lane 0 = the booted state, lanes
1.. with one RAM byte perturbed so that the lanes run different code).

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_proto/check.py \
      --game pong --n 2000 --batch 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if "--compiled" not in sys.argv:          # interpret mode runs on the CPU backend
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="pong")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lanes-per-block", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compiled", action="store_true",
                    help="run the kernel compiled (interpret=False), e.g. Triton on a GPU")
    args = ap.parse_args()
    from common import load_state  # noqa: PLC0415
    from jaxtari.fast import make_step  # noqa: PLC0415
    import cpu_kernel as K  # noqa: PLC0415
    if args.compiled:      # select the Triton backend (as bench_gpu.py); without
        from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
        orig = K.pl.pallas_call   # compiler_params pallas_call has no GPU lowering

        def patched(*a, **kw):
            kw["compiler_params"] = plgpu.CompilerParams(num_warps=4, num_stages=1)
            return orig(*a, **kw)
        K.pl.pallas_call = patched
    S0, rom, kind, cfg = load_state(args.game)
    B, N = args.batch, args.n
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    rng = np.random.default_rng(1)
    ram = np.asarray(SB.ram).copy()
    for b in range(1, B):
        ram[b, rng.integers(0, 128)] ^= np.uint8(rng.integers(1, 256))
    SB = SB._replace(ram=jnp.asarray(ram))

    # reference: the FASTHARD engine, per instruction
    step = make_step(rom, kind, cpu="micro")

    def ref_body(S, _):
        S = jax.vmap(step)(S)
        w = jnp.arange(128, dtype=jnp.int32) * 2 + 1
        rh = jnp.sum(S.ram.astype(jnp.int32) * w, axis=1)
        tr = jnp.stack([S.PC.astype(jnp.int32), S.A.astype(jnp.int32), S.X.astype(jnp.int32),
                        S.Y.astype(jnp.int32), S.SP.astype(jnp.int32), S.P.astype(jnp.int32),
                        jax.lax.bitcast_convert_type(S.cycles, jnp.int32),
                        S.scanline, S.frame, rh], axis=1)
        return S, tr
    t = time.time()
    Sref, tr_ref = jax.jit(lambda S: jax.lax.scan(ref_body, S, None, length=N))(SB)
    tr_ref = np.asarray(tr_ref)
    t_ref = time.time() - t

    run, _ = K.make_kernel_run(rom, N, lanes_per_block=args.lanes_per_block,
                               interpret=not args.compiled)
    f, r, a = K.pack(SB)
    t = time.time()
    fo, ramo, auxo, tr = jax.jit(run)(f, r, a)
    tr = np.asarray(tr)[:, :, :len(K.TRACE)]
    t_k = time.time() - t

    res = dict(game=args.game, n=N, batch=B, lanes_per_block=args.lanes_per_block,
               ref_wall_s=round(t_ref, 1), pallas_interpret_wall_s=round(t_k, 1), lanes={})
    for b in range(B):
        bad = np.nonzero(np.any(tr[:, b] != tr_ref[:, b], axis=1))[0]
        first = int(bad[0]) if len(bad) else None
        d = dict(first_mismatch=first)
        if first is not None:
            d["fields"] = [K.TRACE[j] for j in np.nonzero(tr[first, b] != tr_ref[first, b])[0]]
            d["kernel"] = tr[first, b].tolist()
            d["ref"] = tr_ref[first, b].tolist()
            d["ref_prev_PC"] = int(tr_ref[first - 1, b, 0]) if first else None
        else:
            d["final_ram_equal"] = bool(np.array_equal(np.asarray(ramo[b]),
                                                       np.asarray(Sref.ram[b]).astype(np.int32)))
        res["lanes"][b] = d
    res["all_exact"] = all(d["first_mismatch"] is None and d.get("final_ram_equal")
                           for d in res["lanes"].values())
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
