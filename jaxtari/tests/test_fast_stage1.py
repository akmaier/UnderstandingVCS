"""FASTHARD stage 1 — per-instruction bit-exactness against the eager machine.

For each game: boot the eager env exactly as
`tools/p1_gradient_calibration/record_scene.py` (StellaEnvironment with the
conformance-harness RomSettings, `reset(boot_noop_steps=60, boot_reset_steps=4)`),
convert the console with `jaxtari.fast.from_console`, step the eager machine
`N` instructions (`console_step`) recording A/X/Y/SP/PC/P/cycles, all 128 RAM
bytes and the TIA timing fields, and compare with a jitted `lax.scan` of the
FASTHARD step after EVERY instruction.

The eager boot renders 64 frames (~7 min per game on a laptop), so the booted
FastState and the eager trace are cached in the pytest cache
(`.pytest_cache/d/fasthard_stage1/`), keyed by the ROM bytes, N and a hash of
the eager engine sources; later runs take seconds. The ROMs are untracked
(`tools/rom_sweep/roms/`); a game whose ROM is missing is skipped.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jax
import jax.numpy as jnp

REPO = Path(__file__).resolve().parents[2]
ROMS = REPO / "tools" / "rom_sweep" / "roms"
JAXTARI = REPO / "jaxtari" / "jaxtari"

from jaxtari.fast import (  # noqa: E402
    FastState, from_console, make_step, mapper_defaults, run, TRACE_FIELDS)

# 2K / 4K games (cart/system.py _SIZE_TO_KIND): pong, breakout, freeway are 2K,
# space_invaders and seaquest 4K.
GAMES = ("pong", "breakout", "freeway", "space_invaders", "seaquest")
N_INSTR = 20_000

# Divergences caused by what stage 1 deliberately stubs (collision latches need
# the renderer, stage 3). Pinned exactly so any change is noticed:
#   seaquest @ instruction 2180: `BIT $03` (CXP1FB) at PC $F3A7, scanline 114 —
#   the eager renderer has latched a P1-ball collision (D6 -> V flag), the stub
#   latch is 0: P fast $35 vs eager $75. Everything before is bit-exact.
KNOWN_STUB_DIVERGENCE = {"seaquest": (2180, "P", [0x35], [0x75])}


def _eager_hash() -> str:
    h = hashlib.sha256()
    for sub in ("cpu", "bus", "cart", "riot", "tia", "env", "games", "io"):
        for p in sorted((JAXTARI / sub).glob("*.py")):
            h.update(p.read_bytes())
    h.update((JAXTARI / "console.py").read_bytes())
    h.update((REPO / "tools" / "jaxtari_dump.py").read_bytes())
    return h.hexdigest()[:16]


def _record_eager(game: str, n: int, fields=TRACE_FIELDS):
    """Boot as record_scene.py, then step the eager console n instructions.
    `fields` may add the stage-2 mapper fields (`bank`, `slices`, `sc_ram`)."""
    sys.path.insert(0, str(REPO / "tools"))
    import jaxtari_dump  # noqa: PLC0415
    from jaxtari.console import console_step  # noqa: PLC0415
    from jaxtari.env.stella_environment import StellaEnvironment  # noqa: PLC0415

    rom_path = ROMS / f"{game}.bin"
    rom = np.frombuffer(rom_path.read_bytes(), dtype=np.uint8)
    env = StellaEnvironment(rom, jaxtari_dump._settings_for_rom(rom_path))
    env.reset(boot_noop_steps=60, boot_reset_steps=4)
    con = env._console
    S0 = from_console(con)
    kind = int(con.bus.cart.kind)
    rec = {k: [] for k in fields}
    cart = con.bus.cart                 # mutable, shared by every Console
    c = con
    for _ in range(n):
        c = console_step(c)
        for k in ("A", "X", "Y", "SP", "PC", "P"):
            rec[k].append(int(getattr(c.cpu, k)))
        rec["cycles"].append(int(c.cpu.cycles) & 0xFFFFFFFF)
        rec["ram"].append(np.asarray(c.bus.ram, dtype=np.uint8))
        for k in ("scanline_cycle", "color_clock", "scanline", "frame"):
            rec[k].append(int(getattr(c.bus.tia, k)))
        if "bank" in rec:
            rec["bank"].append(int(cart.current_bank))
        if "slices" in rec:
            rec["slices"].append(list(cart.slice_slots) or [0, 0, 0])
        if "sc_ram" in rec:
            rec["sc_ram"].append(np.frombuffer(bytes(cart.ram), np.uint8).copy()
                                 if len(cart.ram) else np.zeros(128, np.uint8))
    ref = {k: np.asarray(v) for k, v in rec.items()}
    return S0, ref, np.asarray(rom), kind


def _load_case(game: str, n: int, cache_dir: Path, fields=TRACE_FIELDS):
    rom_path = ROMS / f"{game}.bin"
    if not rom_path.exists():
        pytest.skip(f"ROM {rom_path} not present (untracked)")
    key = hashlib.sha256(rom_path.read_bytes()).hexdigest()[:12]
    f = cache_dir / f"{game}_{key}_{_eager_hash()}_{n}.npz"
    if f.exists():
        z = np.load(f)
        # Caches written before stage 2 lack the mapper fields: a 2K/4K cart
        # has none, so its power-on defaults are exact.
        dflt = mapper_defaults(int(z["kind"]))
        S0 = FastState(**{k: jnp.asarray(z["S0_" + k]) if "S0_" + k in z.files
                          else dflt[k] for k in FastState._fields})
        ref = {k: z["ref_" + k] for k in fields}
        return S0, ref, z["rom"], int(z["kind"])
    S0, ref, rom, kind = _record_eager(game, n, fields)
    np.savez(f, rom=rom, kind=kind,
             **{"S0_" + k: np.asarray(getattr(S0, k)) for k in FastState._fields},
             **{"ref_" + k: v for k, v in ref.items()})
    return S0, ref, rom, kind


@pytest.fixture(scope="module")
def cache_dir(request) -> Path:
    return Path(request.config.cache.mkdir("fasthard_stage1"))


def _first_divergence(trace, ref, n, fields=TRACE_FIELDS):
    first = None
    for k in fields:
        a = np.asarray(trace[k]).astype(np.int64).reshape(n, -1)
        b = np.asarray(ref[k]).astype(np.int64).reshape(n, -1)
        bad = np.nonzero((a != b).any(axis=1))[0]
        if len(bad) and (first is None or bad[0] < first[0]):
            i = int(bad[0])
            cols = np.nonzero(a[i] != b[i])[0]
            first = (i, k, cols.tolist(), a[i][cols].tolist(), b[i][cols].tolist())
    return first


@pytest.mark.parametrize("game", GAMES)
def test_fast_matches_eager_per_instruction(game, cache_dir):
    S0, ref, rom, kind = _load_case(game, N_INSTR, cache_dir)
    step = make_step(rom, kind)
    _, trace = jax.jit(lambda s: run(step, s, N_INSTR))(S0)
    first = _first_divergence(trace, ref, N_INSTR)
    if game in KNOWN_STUB_DIVERGENCE:
        idx, field, fast_v, eager_v = KNOWN_STUB_DIVERGENCE[game]
        assert first is not None and (first[0], first[1], first[3], first[4]) == \
            (idx, field, fast_v, eager_v), f"{game}: expected stub divergence moved: {first}"
        return
    assert first is None, (
        f"{game}: first divergence at instruction {first[0]} field {first[1]} "
        f"cols {first[2]} fast {first[3]} eager {first[4]}")


def test_vmap_equals_separate_runs():
    """vmap over 4 copies with different RAM == 4 separate jitted runs."""
    from jaxtari.console import console_reset, initial_console  # noqa: PLC0415

    rom_path = ROMS / "pong.bin"
    if not rom_path.exists():
        pytest.skip("pong ROM not present (untracked)")
    rom = np.frombuffer(rom_path.read_bytes(), dtype=np.uint8)
    con = console_reset(initial_console(jnp.asarray(rom)))
    S0 = from_console(con)
    rng = np.random.default_rng(0)
    rams = rng.integers(0, 256, size=(4, 128), dtype=np.uint8)
    rams[0] = np.asarray(S0.ram)
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 4), S0)
    batch = batch._replace(ram=jnp.asarray(rams))
    step = make_step(rom, int(con.bus.cart.kind))
    n = 3000
    run_one = jax.jit(lambda s: run(step, s, n))
    _, tb = jax.jit(jax.vmap(lambda s: run(step, s, n)))(batch)
    for b in range(4):
        _, t1 = run_one(S0._replace(ram=jnp.asarray(rams[b])))
        for k in TRACE_FIELDS:
            np.testing.assert_array_equal(np.asarray(tb[k][b]), np.asarray(t1[k]),
                                          err_msg=f"copy {b} field {k}")
