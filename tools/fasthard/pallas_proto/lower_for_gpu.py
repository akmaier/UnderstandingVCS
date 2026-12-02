"""Try to lower the prototype kernel (cpu_kernel.py) for a GPU without a device:
`jax.export(..., platforms=["cuda"])` with the Triton backend
(`plgpu.CompilerParams`). Reports the first lowering error (the construct Triton
cannot express) or success with the size of the Triton IR.

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_proto/lower_for_gpu.py --variant base
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import export  # noqa: E402
from jax.experimental.pallas import triton as plgpu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="pong")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lanes-per-block", type=int, default=32)
    args = ap.parse_args()
    import cpu_kernel as K  # noqa: PLC0415
    from common import load_state  # noqa: PLC0415
    import jax.experimental.pallas as pl  # noqa: PLC0415
    S0, rom, kind, cfg = load_state(args.game)
    B = args.batch
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    f, r, a = K.pack(SB)
    orig = pl.pallas_call

    def patched(*a_, **kw):
        kw["interpret"] = False
        kw["compiler_params"] = plgpu.CompilerParams(num_warps=1, num_stages=1)
        return orig(*a_, **kw)
    K.pl.pallas_call = patched
    run, _ = K.make_kernel_run(rom, args.n, lanes_per_block=args.lanes_per_block, interpret=False)
    try:
        exp = export.export(jax.jit(run), platforms=["cuda"], disabled_checks=[
            export.DisabledSafetyCheck.custom_call("__gpu$xla.gpu.triton")])(f, r, a)
        txt = exp.mlir_module()
        import re  # noqa: PLC0415
        m = re.search(r'ir = "((?:[^"\\]|\\.)*)"', txt)
        print(f"LOWERED OK to Triton IR (Pallas -> TTIR, not compiled to PTX: no GPU here); "
              f"custom calls __gpu$xla.gpu.triton: {txt.count('xla.gpu.triton')}, "
              f"serialized TTIR bytecode ~{len(m.group(1)) if m else 0} chars, "
              f"grid {re.findall(r'grid_x = (\d+)', txt)}")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().splitlines()
        print("LOWERING FAILED:", type(e).__name__)
        print("\n".join(tb[-25:]))


if __name__ == "__main__":
    main()
