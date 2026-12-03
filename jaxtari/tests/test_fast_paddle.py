"""FASTHARD regression: paddle dump-pot check at the exact bus-op cycle.

The eager engine (0b7a390d, jutari Task #98) compares the paddle capacitor
against `total_cycles + pending` (the cycle of the INPT read / VBLANK write
bus op), not the instruction-start `total_cycles`. With the old rule pong's
INPT1 poll saw a threshold crossing one poll late: RAM $84 176 vs 174 at env
step ~457, carried into $B3/$BC for five steps. FASTHARD mirrors the rule in
`fast/tia_timing.py` (`tia_read`, `tia_write_fields`).

This test runs pong 466 env steps of the fixed action stream
(`tools/breakout_video/output/breakout_random_actions.txt`) through the
FASTHARD env step from the cached eager boot and compares RAM per step with
the eager `StellaEnvironment.step`, focusing on steps 450-466 (and the paddle
bytes $84, $B3, $BC), then checks every step. The eager reference (boot +
466 steps, ~45 min) is cached by `jaxtari.fast.reference`; pre-populate with

    JAX_PLATFORMS=cpu .venv/bin/python -c \
        "from jaxtari.fast import reference as R; R.load('pong', 466)"

Run serially: `.venv/bin/python -m pytest -n 0 tests/test_fast_paddle.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jax

from jaxtari.fast import from_console
from jaxtari.fast import reference as R

from tests.test_fast_stage3 import _env, _need_rom, run_steps

GAME = "pong"
N_STEPS = 466
WINDOW = range(450, 466)          # 0-based step index i = env step i + 1
PADDLE_BYTES = (0x84 - 0x80, 0xB3 - 0x80, 0xBC - 0x80)


def test_pong_paddle_window_matches_eager():
    _need_rom(GAME)
    ref = R.load(GAME, N_STEPS)
    con = ref["console"]
    S0 = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    _, env_step = _env(GAME, rom, int(con.bus.cart.kind))
    acts = ref["actions"][:N_STEPS]
    assert len(acts) == N_STEPS
    st = ref["steps"]
    assert not st["terminal"][:N_STEPS].any(), "eager env went terminal in the window"
    _, (ram, *_rest, over) = jax.jit(lambda s: run_steps(env_step, s, acts))(S0)
    ram = np.asarray(ram)
    assert not np.asarray(over).any(), "pending-write queue overflow"
    eager = np.asarray(st["ram"][:N_STEPS])
    # 1. the window where the instruction-start rule diverged
    for i in WINDOW:
        for b in PADDLE_BYTES:
            assert ram[i, b] == eager[i, b], (
                f"env step {i + 1}: RAM ${0x80 + b:02X} fast {ram[i, b]} eager {eager[i, b]}")
        d = np.nonzero(ram[i] != eager[i])[0]
        assert len(d) == 0, (f"env step {i + 1}: RAM differs at "
                             f"{[f'${0x80 + int(j):02X}' for j in d]}")
    # 2. every step
    bad = np.nonzero((ram != eager).any(axis=1))[0]
    assert len(bad) == 0, f"first RAM divergence at env step {int(bad[0]) + 1}"
