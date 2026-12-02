"""FASTHARD stage 3 — rendering, collisions, inputs, frame loop, env step.

Bit-exactness against the eager machine (the reference; itself bit-exact to
xitari on RAM 64/64 and screen 64/64):

1. `test_per_instruction` — the stage 1/2 games (all mappers), booted as
   stage 1 (conformance RomSettings, 60 NOOP + 4 RESET), 20,000 instructions;
   after EVERY instruction: registers, cycles, RAM, TIA timing, mapper state
   AND the TIA render state (`TIA_FIELDS`: collision latches, register file,
   queued-write count, object positions, VDEL shadows, HMOVE blank, skip-first,
   Cosmic Ark line, PF reflect latch, VBLANK carry, INPT).
2. `test_per_frame` — from the same boot, 60 env steps of the fixed action
   stream `tools/breakout_video/output/breakout_random_actions.txt` through the
   FASTHARD `env_step` (`lax.scan`), vs the eager `StellaEnvironment.step`:
   RAM, the full 312x160 framebuffer, `framebuffer_prev`, the frame counter
   and PC after every step.
3. `test_fast_boot` — the FASTHARD boot driver (`fast.boot`) from the state
   `console_reset` leaves, vs the eager boot: every FastState field.
4. `test_vmap_env_steps` — vmap over 4 action streams == 4 separate runs.

The eager boots + env steps take ~10 min per game; they are cached by
`jaxtari.fast.reference` in `.pytest_cache/d/fasthard_eager/` (pre-populate
with `python -m jaxtari.fast.reference <games>`). Games whose cache is missing
are generated on first use (slow). Run serially:
`.venv/bin/python -m pytest -n 0 tests/test_fast_stage3.py`.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jaxtari.fast import (
    MAPPER_FIELDS, TIA_FIELDS, TRACE_FIELDS, EnvConfig, FastState, boot, from_console,
    make_env_step, make_frame, make_step, run)
from jaxtari.fast import reference as R
from jaxtari.fast.tia import PW_CAP

from tests.test_fast_stage1 import _first_divergence

INSTR_GAMES = ("pong", "breakout", "freeway", "space_invaders", "seaquest",
               "ms_pacman", "road_runner", "elevator_action", "montezuma_revenge",
               "robotank")
# all mappers (2K pong/breakout, 4K seaquest/pitfall/space_invaders, F8 qbert /
# battle_zone / ms_pacman, F6 road_runner, F8SC elevator_action, E0 montezuma,
# FE robotank) + tricky cases: paddles (pong swap, breakout), pitfall starting
# action, qbert grey frame, battle_zone / ms_pacman HMOVE blanks off.
FRAME_GAMES = ("pong", "breakout", "seaquest", "pitfall", "qbert", "battle_zone",
               "ms_pacman", "elevator_action", "montezuma_revenge", "robotank",
               "road_runner", "space_invaders")
N_INSTR = 20_000
N_STEPS = 60
FIELDS = TRACE_FIELDS + MAPPER_FIELDS + TIA_FIELDS

# Known first divergences: game -> (index, field, fast, eager). None so far.
KNOWN_DIVERGENCE: dict = {}


def _need_rom(game):
    if not (R.ROMS / f"{game}.bin").exists():
        pytest.skip(f"ROM {game}.bin not present (untracked)")


def _tia_snapshot(t):
    return {
        "collisions": np.asarray(t.collisions, np.uint8),
        "regs": np.asarray(t.registers, np.uint8),
        "pw_n": len(t.pending_writes),
        "p0_x": int(t.p0_x), "p1_x": int(t.p1_x), "m0_x": int(t.m0_x),
        "m1_x": int(t.m1_x), "bl_x": int(t.bl_x),
        "grp0_old": int(t.grp0_old), "grp1_old": int(t.grp1_old),
        "enabl_old": int(t.enabl_old),
        "hmove_blank": bool(t.hmove_blank_pending),
        "p0_skip": bool(t.p0_skip_first), "p1_skip": bool(t.p1_skip_first),
        "cosmic_line": int(t.m0_cosmic_line), "pf_reflect": bool(t.pf_reflect),
        "vblank_d1_carry": bool(t.vblank_d1_carry),
        "inpt": np.asarray(t.inpt, np.uint8),
    }


def _record_instructions(con, n):
    from jaxtari.console import console_step  # noqa: PLC0415
    cart = con.bus.cart
    rec = {k: [] for k in FIELDS}
    c = con
    for _ in range(n):
        c = console_step(c)
        for k in ("A", "X", "Y", "SP", "PC", "P"):
            rec[k].append(int(getattr(c.cpu, k)))
        rec["cycles"].append(int(c.cpu.cycles) & 0xFFFFFFFF)
        rec["ram"].append(np.asarray(c.bus.ram, dtype=np.uint8))
        t = c.bus.tia
        for k in ("scanline_cycle", "color_clock", "scanline", "frame"):
            rec[k].append(int(getattr(t, k)))
        rec["bank"].append(int(cart.current_bank))
        rec["slices"].append(list(cart.slice_slots) or [0, 0, 0])
        rec["sc_ram"].append(np.frombuffer(bytes(cart.ram), np.uint8).copy()
                             if len(cart.ram) else np.zeros(128, np.uint8))
        for k, v in _tia_snapshot(t).items():
            rec[k].append(v)
    return {k: np.asarray(v) for k, v in rec.items()}


@pytest.fixture(scope="module")
def cache_dir(request) -> Path:
    return Path(request.config.cache.mkdir("fasthard_stage3"))


def _instr_case(game, n, cache_dir):
    _need_rom(game)
    ref = R.load(game)
    con = ref["console"]
    S0 = from_console(con, ref["left_paddle"])
    kind = int(con.bus.cart.kind)
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    key = hashlib.sha256((R.ROMS / f"{game}.bin").read_bytes()).hexdigest()[:12]
    f = cache_dir / f"{game}_{key}_{R.eager_hash()}_{n}.npz"
    if f.exists():
        z = np.load(f)
        tr = {k: z[k] for k in FIELDS}
    else:
        tr = _record_instructions(con, n)
        np.savez_compressed(f, **tr)
    return S0, tr, rom, kind


@pytest.mark.parametrize("game", INSTR_GAMES)
def test_per_instruction(game, cache_dir):
    S0, ref, rom, kind = _instr_case(game, N_INSTR, cache_dir)
    step = make_step(rom, kind)
    _, trace = jax.jit(lambda s: run(step, s, N_INSTR, FIELDS))(S0)
    first = _first_divergence(trace, ref, N_INSTR, FIELDS)
    if game in KNOWN_DIVERGENCE:
        assert first is not None and (first[0], first[1], first[3], first[4]) == \
            KNOWN_DIVERGENCE[game], f"{game}: pinned divergence moved: {first}"
        return
    assert first is None, (
        f"{game}: first divergence at instruction {first[0]} field {first[1]} "
        f"cols {first[2]} fast {first[3]} eager {first[4]}")


def _env(game, rom, kind):
    cfg = EnvConfig.from_settings(R.settings_for(game))
    step = make_step(rom, kind)
    return cfg, make_env_step(make_frame(step), cfg)


def run_steps(env_step, S, actions):
    def body(s, a):
        s = env_step(s, a)
        return s, (s.ram, s.framebuffer, s.framebuffer_prev, s.frame, s.PC,
                   s.buffer_swap_pending, s.pw_overflow)
    return jax.lax.scan(body, S, jnp.asarray(actions, jnp.int32))


@pytest.mark.parametrize("game", FRAME_GAMES)
def test_per_frame(game):
    _need_rom(game)
    ref = R.load(game, N_STEPS)
    con = ref["console"]
    S0 = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    cfg, env_step = _env(game, rom, int(con.bus.cart.kind))
    acts = ref["actions"][:N_STEPS]
    st = ref["steps"]
    assert not st["terminal"][:N_STEPS].any(), "eager env went terminal in the window"
    _, (ram, fb, fbp, frame, pc, swap, over) = jax.jit(
        lambda s: run_steps(env_step, s, acts))(S0)
    assert not np.asarray(over).any(), "pending-write queue overflow"
    for i in range(N_STEPS):
        for name, a, b in (("ram", ram[i], st["ram"][i]), ("frame", frame[i], st["frame"][i]),
                           ("PC", pc[i], st["PC"][i]), ("swap", swap[i], st["swap"][i]),
                           ("framebuffer", fb[i], st["fb"][i]),
                           ("framebuffer_prev", fbp[i], st["fb_prev"][i])):
            a, b = np.asarray(a), np.asarray(b)
            if not np.array_equal(a, b):
                d = np.argwhere(a != b)
                pytest.fail(f"{game}: env step {i + 1} field {name} differs at "
                            f"{len(d)} positions, first {d[:4].tolist()}: "
                            f"fast {a[tuple(d[0])] if a.ndim else a} "
                            f"eager {b[tuple(d[0])] if b.ndim else b}")


def _template(rom):
    from jaxtari.console import console_reset, initial_console  # noqa: PLC0415
    return from_console(console_reset(initial_console(jnp.asarray(rom))))


@pytest.mark.parametrize("game", ("pong", "pitfall", "qbert", "elevator_action"))
def test_fast_boot(game):
    _need_rom(game)
    ref = R.load(game, N_STEPS)
    con = ref["console"]
    E = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    kind = int(con.bus.cart.kind)
    cfg = EnvConfig.from_settings(R.settings_for(game))
    frame_j = jax.jit(make_frame(make_step(rom, kind)))
    S = boot(_template(rom), cfg, frame_j, 60, 4, construction_probe=False)
    n = int(E.pw_n)
    for k in FastState._fields:
        a, b = np.asarray(getattr(S, k)), np.asarray(getattr(E, k))
        if k in ("pw_act", "pw_reg", "pw_val"):
            a, b = a[:n], b[:n]
        assert np.array_equal(a, b), (
            f"{game}: boot field {k} differs: fast {a if a.size < 9 else np.argwhere(a != b)[:4]} "
            f"eager {b if b.size < 9 else ''}")
    assert PW_CAP >= 1


def test_vmap_env_steps():
    """vmap over 4 action streams == 4 separate runs (pong, 6 env steps)."""
    game = "pong"
    _need_rom(game)
    ref = R.load(game, N_STEPS)
    con = ref["console"]
    S0 = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    _, env_step = _env(game, rom, int(con.bus.cart.kind))
    rng = np.random.default_rng(1)
    acts = rng.integers(0, 18, size=(4, 6)).astype(np.int32)
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 4), S0)
    one = jax.jit(lambda s, a: run_steps(env_step, s, a))
    _, tb = jax.jit(jax.vmap(lambda s, a: run_steps(env_step, s, a)))(batch, jnp.asarray(acts))
    for b in range(4):
        _, t1 = one(S0, jnp.asarray(acts[b]))
        for j, (x, y) in enumerate(zip(tb, t1)):
            np.testing.assert_array_equal(np.asarray(x[b]), np.asarray(y),
                                          err_msg=f"lane {b} output {j}")
