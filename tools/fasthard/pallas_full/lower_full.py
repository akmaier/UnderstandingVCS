"""Lower the full-system kernel (kernel.py) for a GPU without a device: `jax.export(...,
platforms=["cuda"])` with the Triton backend. Reports the first lowering error (the
construct Triton cannot express) or success with the size of the Triton IR.

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_full/lower_full.py --game pong --mode hash
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import traceback
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
from jax import export  # noqa: E402
from jax.experimental.pallas import triton as plgpu  # noqa: E402

import check_full  # noqa: E402
import kernel as K  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="pong")
    ap.add_argument("--mode", default="hash")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lanes-per-block", type=int, default=32)
    a = ap.parse_args()
    SB, rom, kind, cfg, actions = check_full.batch_inputs(a.game, a.batch, a.steps)
    roll = K.make_kernel_rollout(rom, kind, cfg, mode=a.mode, lanes_per_block=a.lanes_per_block,
                                 interpret=False,
                                 compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1))
    try:
        exp = export.export(jax.jit(roll), platforms=["cuda"], disabled_checks=[
            export.DisabledSafetyCheck.custom_call("__gpu$xla.gpu.triton")])(SB, actions)
        txt = exp.mlir_module()
        m = re.search(r'ir = "((?:[^"\\]|\\.)*)"', txt)
        print(f"LOWERED OK ({a.game}, mode {a.mode}): custom calls __gpu$xla.gpu.triton: "
              f"{txt.count('xla.gpu.triton')}, TTIR bytecode ~{len(m.group(1)) if m else 0} chars")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().splitlines()
        print("LOWERING FAILED:", type(e).__name__)
        print("\n".join(tb[-30:]))


if __name__ == "__main__":
    main()
