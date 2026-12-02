"""FASTHARD stage 2 — all cartridge mappers, bit-exact against the eager machine.

Three layers:

1. `test_bus_ops_match_eager` — every mapper kind of `cart/system.py` (2K, 4K,
   F8, F6, F4, F8SC, F6SC, F4SC, E0, FE) on a random ROM image: 4,000 random cart
   accesses (reads and writes, biased to the hotspot and Superchip windows, with
   random A13-A15 so FE's A13 banking is exercised) through the eager
   `bus.peek` / `bus.poke` and the FASTHARD `peek` / `poke`; value, data bus,
   bank, E0 slices and SC RAM compared after every access.
2. `test_synthetic_program_matches_eager` — every mapper kind, a small program
   (identical code in every 4K bank, bank-specific data) that switches banks
   through LDA/STA abs,X / abs,Y (incl. the wrong-page dummy reads), an RMW
   triple access of a hotspot, JSR/RTS into FE's upper bank, SC RAM writes and
   reads; 4,000 instructions from `console_reset`, compared per instruction
   (registers, cycles, RAM, TIA timing, bank, slices, SC RAM). This is the only
   coverage of F4 / F6SC / F4SC: none of the 64 sweep ROMs uses them.
3. `test_game_matches_eager` — one sweep game per mapper kind that the 64 ROMs
   contain (F8, F6, F8SC, E0, FE), booted exactly as stage 1
   (`tests/test_fast_stage1.py`, cached the same way under
   `.pytest_cache/d/fasthard_stage2/`), 20,000 instructions compared per
   instruction including the mapper state.

Run serially: `.venv/bin/python -m pytest -n 0 tests/test_fast_stage2.py`.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jaxtari.cart.system import (
    KIND_2K, KIND_4K, KIND_E0, KIND_F4, KIND_F4SC, KIND_F6, KIND_F6SC, KIND_F8,
    KIND_F8SC, KIND_FE,
)
from jaxtari.fast import MAPPER_FIELDS, TRACE_FIELDS, from_console, make_step, run
from jaxtari.fast.bus import peek as fpeek, poke as fpoke
from jaxtari.fast.cart import ROM_SIZE, make_mapper

from tests.test_fast_stage1 import _first_divergence, _load_case

KINDS = {"2K": KIND_2K, "4K": KIND_4K, "F8": KIND_F8, "F6": KIND_F6, "F4": KIND_F4,
         "F8SC": KIND_F8SC, "F6SC": KIND_F6SC, "F4SC": KIND_F4SC, "E0": KIND_E0,
         "FE": KIND_FE}
FIELDS = TRACE_FIELDS + MAPPER_FIELDS

# One sweep game per mapper kind present among the 64 ROMs (cart/system.py
# `_autodetect_kind`): F8 17 games, F6 3, F8SC 1, E0 3, FE 1; no F4/F6SC/F4SC.
GAMES = {"F8": "ms_pacman", "F6": "road_runner", "F8SC": "elevator_action",
         "E0": "montezuma_revenge", "FE": "robotank"}
N_INSTR = 20_000

# Divergences caused by the stage-1 stubs (collisions / rendering), pinned as in
# stage 1: game -> (instruction, field, fast, eager).
#   robotank (FE, the only FE sweep ROM) @ instruction 5711: `LDA $04` (CXM0FB) at
#   PC $F618, scanline 10: the eager renderer has latched an M0-playfield
#   collision (D7), the stub latch is 0 -> A fast $04 vs eager $84. Everything
#   before (incl. the A13 banking) is bit-exact; with the collision latch
#   injected at each collision read, the run is bit-exact to 20,000
#   (`test_robotank_clean_with_collision_reads_injected`).
KNOWN_STUB_DIVERGENCE = {"robotank": (5711, "A", [0x04], [0x84])}


def _eager_console(img: np.ndarray, kind: int):
    from jaxtari.bus import initial_bus  # noqa: PLC0415
    from jaxtari.console import Console  # noqa: PLC0415
    from jaxtari.types import initial_cpu_state  # noqa: PLC0415
    return Console(cpu=initial_cpu_state(),
                   bus=initial_bus(jnp.asarray(img), cart_kind=kind))


def _mapper_snapshot(cart):
    return (int(cart.current_bank),
            list(cart.slice_slots) or [0, 0, 0],
            np.frombuffer(bytes(cart.ram), np.uint8).copy()
            if len(cart.ram) else np.zeros(128, np.uint8))


# ------------------------------------------------------------ 1. bus ops -- #

@pytest.mark.parametrize("name", list(KINDS))
def test_bus_ops_match_eager(name):
    from jaxtari.bus import peek, poke  # noqa: PLC0415

    kind = KINDS[name]
    rng = np.random.default_rng(kind)
    img = rng.integers(0, 256, ROM_SIZE[kind], dtype=np.uint8)
    con = _eager_console(img, kind)
    S = from_console(con)
    n = 4000
    pick = rng.integers(0, 4, n)
    low = np.where(pick == 0, rng.integers(0x1FE0, 0x2000, n),
          np.where(pick == 1, rng.integers(0x1000, 0x1100, n),
                   rng.integers(0x1000, 0x2000, n)))
    addrs = (low | (rng.integers(0, 8, n) << 13)).astype(np.int32)
    writes = rng.integers(0, 2, n).astype(bool)
    vals = rng.integers(0, 256, n).astype(np.int32)

    mapper = make_mapper(img, kind)

    def body(s, x):
        a, w, v = x
        rv, s_r = fpeek(s, a, mapper)
        s_w = fpoke(s, a, v, mapper)
        s = jax.tree_util.tree_map(lambda p, q: jnp.where(w, p, q), s_w, s_r)
        return s, (jnp.where(w, -1, rv), s.data_bus, s.bank, s.slices, s.sc_ram)

    _, (fv, fdb, fb, fsl, fsc) = jax.jit(lambda s: jax.lax.scan(
        body, s, (jnp.asarray(addrs), jnp.asarray(writes), jnp.asarray(vals))))(S)
    fv, fdb, fb, fsl, fsc = map(np.asarray, (fv, fdb, fb, fsl, fsc))

    bus = con.bus
    for i in range(n):
        a = int(addrs[i])
        if writes[i]:
            bus = poke(bus, a, int(vals[i]))
            ev = -1
        else:
            ev, bus = peek(bus, a)
        bank, slices, sc = _mapper_snapshot(bus.cart)
        got = (int(fv[i]), int(fdb[i]), int(fb[i]), fsl[i].tolist())
        exp = (ev, bus.data_bus_state & 0xFF, bank, slices)
        assert got == exp and np.array_equal(fsc[i], sc), (
            f"{name} op {i} {'poke' if writes[i] else 'peek'} ${a:04X}: "
            f"fast {got} eager {exp}")


# --------------------------------------------------- 2. synthetic program -- #

# Assembled at $FD00 (bank offset $D00) in EVERY 4K bank; the rest of each bank
# is bank-specific random data; reset vector -> $FD00. Touches no TIA/RIOT.
_PROG = bytes.fromhex(
    "a2ff"        # FD00 LDX #$FF
    "9a"          # FD02 TXS
    "a000"        # FD03 LDY #$00
    "b900f2"      # FD05 LDA $F200,Y   bank-specific table
    "990010"      # FD08 STA $1000,Y   SC write window (+ always wrong-page read)
    "598010"      # FD0B EOR $1080,Y   SC read window
    "8580"        # FD0E STA $80
    "2907"        # FD10 AND #$07
    "aa"          # FD12 TAX
    "bdf41f"      # FD13 LDA $1FF4,X   F4 / F6 / F8 / E0-slot-2 hotspots
    "6581"        # FD16 ADC $81
    "8581"        # FD18 STA $81
    "bde01f"      # FD1A LDA $1FE0,X   E0 slot 0
    "5de81f"      # FD1D EOR $1FE8,X   E0 slot 1
    "8582"        # FD20 STA $82
    "a580"        # FD22 LDA $80
    "291f"        # FD24 AND #$1F
    "d003"        # FD26 BNE $FD2B
    "eef61f"      # FD28 INC $1FF6     RMW: read + dummy write + write, all hot
    "98"          # FD2B TYA
    "690b"        # FD2C ADC #$0B
    "a8"          # FD2E TAY
    "2040dd"      # FD2F JSR $DD40     FE: upper 4K (A13 = 0)
    "b900d2"      # FD32 LDA $D200,Y   FE: upper-bank table
    "8583"        # FD35 STA $83
    "4c05fd"      # FD37 JMP $FD05
)
_SUB = bytes.fromhex(
    "b9f81e"      # FD40 LDA $1EF8,Y   page cross into $1Fxx (wrong-page dummy)
    "9df01f"      # FD43 STA $1FF0,X   store to hotspots (always wrong-page read)
    "4584"        # FD46 EOR $84
    "8584"        # FD48 STA $84
    "60"          # FD4A RTS
)


def _synthetic_image(kind: int) -> np.ndarray:
    size = ROM_SIZE[kind]
    rng = np.random.default_rng(1000 + kind)
    img = rng.integers(0, 256, size, dtype=np.uint8)
    bank = min(size, 4096)
    for base in range(0, size, bank):
        m = bank - 1
        img[base + (0xD00 & m): base + (0xD00 & m) + len(_PROG)] = list(_PROG)
        img[base + (0xD40 & m): base + (0xD40 & m) + len(_SUB)] = list(_SUB)
        img[base + (0xFFC & m)] = 0x00
        img[base + (0xFFD & m)] = 0xFD
    return img


def _record_console(con, n):
    from jaxtari.console import console_step  # noqa: PLC0415
    rec = {k: [] for k in FIELDS}
    cart = con.bus.cart
    c = con
    for _ in range(n):
        c = console_step(c)
        for k in ("A", "X", "Y", "SP", "PC", "P"):
            rec[k].append(int(getattr(c.cpu, k)))
        rec["cycles"].append(int(c.cpu.cycles) & 0xFFFFFFFF)
        rec["ram"].append(np.asarray(c.bus.ram, dtype=np.uint8))
        for k in ("scanline_cycle", "color_clock", "scanline", "frame"):
            rec[k].append(int(getattr(c.bus.tia, k)))
        bank, slices, sc = _mapper_snapshot(cart)
        rec["bank"].append(bank)
        rec["slices"].append(slices)
        rec["sc_ram"].append(sc)
    return {k: np.asarray(v) for k, v in rec.items()}


@pytest.mark.parametrize("name", list(KINDS))
def test_synthetic_program_matches_eager(name):
    from jaxtari.console import console_reset  # noqa: PLC0415

    kind = KINDS[name]
    img = _synthetic_image(kind)
    con = console_reset(_eager_console(img, kind))
    S0 = from_console(con)
    n = 4000
    ref = _record_console(con, n)
    step = make_step(img, kind)
    _, trace = jax.jit(lambda s: run(step, s, n, FIELDS))(S0)
    first = _first_divergence(trace, ref, n, FIELDS)
    assert first is None, f"{name}: first divergence {first}"
    if kind not in (KIND_2K, KIND_4K, KIND_FE):    # the program does bank switch
        sw = np.asarray(ref["slices" if kind == KIND_E0 else "bank"])
        assert len(np.unique(sw.reshape(n, -1), axis=0)) > 1, f"{name}: no switch"
    if kind in (KIND_F8SC, KIND_F6SC, KIND_F4SC):
        assert not np.array_equal(ref["sc_ram"][0], ref["sc_ram"][-1])


# ------------------------------------------------------------- 3. games -- #

@pytest.fixture(scope="module")
def cache_dir(request) -> Path:
    return Path(request.config.cache.mkdir("fasthard_stage2"))


@pytest.mark.parametrize("mapper", list(GAMES))
def test_game_matches_eager(mapper, cache_dir):
    game = GAMES[mapper]
    S0, ref, rom, kind = _load_case(game, N_INSTR, cache_dir, FIELDS)
    assert kind == KINDS[mapper], f"{game}: eager cart kind {kind}"
    step = make_step(rom, kind)
    _, trace = jax.jit(lambda s: run(step, s, N_INSTR, FIELDS))(S0)
    first = _first_divergence(trace, ref, N_INSTR, FIELDS)
    if game in KNOWN_STUB_DIVERGENCE:
        idx, field, fast_v, eager_v = KNOWN_STUB_DIVERGENCE[game]
        assert first is not None and (first[0], first[1], first[3], first[4]) == \
            (idx, field, fast_v, eager_v), f"{game}: expected stub divergence moved: {first}"
        return
    assert first is None, (
        f"{game}: first divergence at instruction {first[0]} field {first[1]} "
        f"cols {first[2]} fast {first[3]} eager {first[4]}")


def _first_div_from(trace, ref, start, n):
    return _first_divergence(trace, {k: v[start:start + n] for k, v in ref.items()},
                             n, FIELDS)


def test_robotank_clean_with_collision_reads_injected(cache_dir):
    """The robotank divergence is ONLY the stubbed collision latches: run until
    the first divergence, require it to be a zero-page collision read
    (LDA/LDX/LDY/BIT/ORA/AND $00-$07), set that latch to the D7/D6 bits that
    reproduce the eager A/X/Y/P, and continue. Must reach 20,000 with every
    other divergence of the same kind (6 reads at PCs $F618 / $F641)."""
    S, ref, rom, kind = _load_case("robotank", N_INSTR, cache_dir, FIELDS)
    step = make_step(rom, kind)
    run_n = jax.jit(lambda s, n: run(step, s, n, FIELDS), static_argnums=1)
    done, injected = 0, []
    while True:
        n = N_INSTR - done
        _, trace = run_n(S, n)
        first = _first_div_from(trace, ref, done, n)
        if first is None:
            break
        m, field = first[0], first[1]
        i = done + m                                   # absolute 0-based index
        pc = int(ref["PC"][i - 1])
        off = (pc & 0x0FFF) + (0x1000 if (pc & 0x2000) == 0 else 0)
        op, zp = int(rom[off]), int(rom[off + 1])
        assert op in (0xA5, 0xA6, 0xA4, 0x24, 0x05, 0x25) and zp < 8 and \
            field in ("A", "X", "Y", "P"), f"non-collision divergence at {i}: {first}"
        S2, _ = run_n(S, m) if m else (S, None)
        for bits in (0x80, 0x40, 0xC0, 0x00):
            c = np.asarray(S2.collisions).copy()
            c[zp] = bits
            S3 = S2._replace(collisions=jnp.asarray(c))
            S4 = step(S3)
            if all(int(getattr(S4, r)) == int(ref[r][i]) for r in "AXYP"):
                break
        else:
            pytest.fail(f"no collision latch reproduces eager at {i} (PC ${pc:04X})")
        injected.append((i, pc, zp, bits))
        S, done = S3, i
        assert len(injected) <= 12, injected
    assert [(i, pc) for i, pc, _, _ in injected][:2] == [(5711, 0xF618), (5715, 0xF641)]
