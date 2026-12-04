"""Booted FastStates for the kernel checks, written to tools/fasthard/states/<game>.npz in
the format of `tools/fasthard/common.py load_state` (not in git: they hold ROM bytes).

The boot is the FASTHARD driver (`jaxtari.fast.boot`, construction probe, 60 NOOP + 4
RESET, the conformance RomSettings), as `tools/fasthard_sweep.py` — RAM 64/64 and screen
64/64 against xitari (results_fasthard.md) — so no eager boot (~10 min per game) is needed.

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/pallas_full/make_states.py pong breakout ...
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from common import STATES, _cfg_dict  # noqa: E402  (adds jaxtari to sys.path)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxtari.console import console_reset, initial_console  # noqa: E402
from jaxtari.fast import EnvConfig, FastState, boot, from_console, make_frame, make_step  # noqa: E402
from jaxtari.fast import reference as R  # noqa: E402

GAMES = ("pong", "breakout", "seaquest", "pitfall", "qbert", "battle_zone", "ms_pacman",
         "elevator_action", "montezuma_revenge", "robotank", "road_runner", "space_invaders")


def make_state(game: str) -> Path:
    rom = R.rom_bytes(game)
    con = console_reset(initial_console(jnp.asarray(rom)))
    kind = int(con.bus.cart.kind)
    rom_np = np.asarray(con.bus.cart.rom, np.uint8)
    cfg = EnvConfig.from_settings(R.settings_for(game))
    frame = jax.jit(make_frame(make_step(rom_np, kind)))
    S = boot(from_console(con), cfg, frame, 60, 4, construction_probe=True)
    STATES.mkdir(exist_ok=True)
    out = STATES / f"{game}.npz"
    np.savez(out, rom=rom_np, kind=kind, cfg=np.array(_cfg_dict(cfg), dtype=object),
             **{"S_" + k: np.asarray(getattr(S, k)) for k in FastState._fields})
    return out


def main(argv=None) -> int:
    games = (argv if argv is not None else sys.argv[1:]) or list(GAMES)
    for g in games:
        t = time.time()
        p = make_state(g)
        print(f"{g}: {p} ({time.time() - t:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
