"""Boundary-term pass (`jaxtari.diff.soft_boundary`, tools/p1_gradient_calibration/BOUNDARY.md).

Small programs in a 2K ROM, run on the hard console. For a unit step d of the cause
u, Delta_hat_d = d * J_d[o, u] + the effect of every decision the step flips, each
flip run on the hard console (the Python mirror of flip_core.jl). Each case checks
Delta_hat against the exact intervention RAM[u] += d:

  1. LDA $80; CMP #$10; BCS; INC $81   RAM[$80]=$0F: d=+1 flips BCS (-1), d=-1 none
  2. DEC $80; BNE; INC $81             RAM[$80]=1: both signs flip BNE (zero crossing)
  3. LDA $80; BMI; INC $81             RAM[$80]=$7F: d=+1 flips BMI (bit 7)
  4. LDX $80; LDA $90,X; STA $81       indexed read: one-sided differences, no decision
  5. JMP ($80)                         the pointer's high byte moves the jump target
                                       ($F200 -> $F300 / $F100; a target that re-runs
                                       the jump would be a repeated flip, not first order)
  6. LDX $80; STA $90,X                a store to a moved address is a decision (X override)
  7. LDA SWCHA; BMI; INC $81           the joystick as a cause (hold RIGHT = -128 on SWCHA)
"""

from __future__ import annotations

import copy
import importlib

import jax.numpy as jnp
import numpy as np
import pytest

from jaxtari.console import console_reset, console_step, initial_console
from jaxtari.diff.soft_boundary import K_BRANCH, K_PC, K_X, K_Y, boundary_pass
from jaxtari.diff.soft_replay import record_soft_trace
from jaxtari.diff.soft_system import soft_system_init

ss = importlib.import_module("jaxtari.diff.soft_step")   # the module (the package re-exports the function)

_N = 12


def _console(prog: dict, ram_init: dict):
    """2K ROM with `prog` = {cpu address: bytes}; reset vector $F000."""
    rom = np.zeros(2048, np.uint8)
    for addr, code in prog.items():
        rom[(addr & 0x7FF):(addr & 0x7FF) + len(code)] = code
    rom[0x7FC], rom[0x7FD] = 0x00, 0xF0
    c = console_reset(initial_console(jnp.asarray(rom)))
    ram = np.asarray(c.bus.ram).copy()
    for k, v in ram_init.items():
        ram[k - 0x80] = v
    return c._replace(bus=c.bus._replace(ram=jnp.asarray(ram, c.bus.ram.dtype)))


def _run(c, n, flip=None):
    """RAM after n instructions; `flip` = (i, kind, value) flips instruction i."""
    for i in range(n):
        if flip is not None and i == flip[0]:
            kind, value = flip[1], flip[2]
            reg = {K_BRANCH: "P", K_X: "X", K_Y: "Y"}.get(kind)
            if reg is not None:
                old = getattr(c.cpu, reg)
                c = c._replace(cpu=c.cpu._replace(**{reg: type(old)(value) if not hasattr(old, "dtype") else jnp.asarray(value, old.dtype)}))
                c = console_step(c)
                c = c._replace(cpu=c.cpu._replace(**{reg: old}))
            else:
                c = console_step(c)
                c = c._replace(cpu=c.cpu._replace(PC=jnp.asarray(value, jnp.asarray(c.cpu.PC).dtype)))
        else:
            c = console_step(c)
    return np.asarray(c.bus.ram).astype(np.int64)


def _signed(a):
    return ((np.asarray(a, np.int64) + 128) % 256) - 128


def _delta_hat(prog, ram_init, u, d):
    c0 = _console(prog, ram_init)
    state, bus = soft_system_init(c0)
    trace, _ = record_soft_trace(copy.deepcopy(c0), _N)
    ss.set_relaxation(addr_onesided=d)
    try:
        out = boundary_pass(state, bus, trace, [_N], d)
    finally:
        ss.set_relaxation()
    base = _run(copy.deepcopy(c0), _N)
    dh = d * out["J"][0][:, u - 0x80].astype(np.float64)
    flips = []
    for i in np.nonzero(out["code"][:, u - 0x80])[0]:
        code = int(out["code"][i, u - 0x80])
        flips.append((int(i), code >> 16))
        dh = dh + _signed(_run(copy.deepcopy(c0), _N, (int(i), code >> 16, code & 0xFFFF)) - base)
    return _signed(np.round(dh)), flips


def _exact(prog, ram_init, u, d):
    c0 = _console(prog, ram_init)
    base = _run(copy.deepcopy(c0), _N)
    moved = dict(ram_init)
    moved[u] = (ram_init.get(u, 0) + d) % 256
    return _signed(_run(_console(prog, moved), _N) - base)


LOOP = [0x4C]          # JMP abs to itself, appended with its own address


def _with_loop(code, at=0xF000):
    end = at + len(code)
    return list(code) + LOOP + [end & 0xFF, end >> 8]


CASES = {
    "bcs_after_cmp": ({0xF000: _with_loop([0xA5, 0x80, 0xC9, 0x10, 0xB0, 0x02, 0xE6, 0x81])},
                      {0x80: 0x0F}, 0x80, {1: [K_BRANCH], -1: []}),
    "bne_after_dec": ({0xF000: _with_loop([0xC6, 0x80, 0xD0, 0x02, 0xE6, 0x81])},
                      {0x80: 0x01}, 0x80, {1: [K_BRANCH], -1: [K_BRANCH]}),
    "bmi_after_lda": ({0xF000: _with_loop([0xA5, 0x80, 0x30, 0x02, 0xE6, 0x81])},
                      {0x80: 0x7F}, 0x80, {1: [K_BRANCH], -1: []}),
    "indexed_read": ({0xF000: _with_loop([0xA6, 0x80, 0xB5, 0x90, 0x85, 0x81])},
                     {0x80: 2, 0x91: 5, 0x92: 10, 0x93: 30}, 0x80, {1: [], -1: []}),
    "jmp_indirect": ({0xF000: [0x6C, 0x80, 0x00],
                      0xF100: _with_loop([0xE6, 0x82], 0xF100),
                      0xF200: _with_loop([0xE6, 0x83], 0xF200),
                      0xF300: _with_loop([0xE6, 0x84], 0xF300)},
                     {0x80: 0x00, 0x81: 0xF2}, 0x81, {1: [K_PC], -1: [K_PC]}),
    "indexed_store": ({0xF000: _with_loop([0xA9, 0x07, 0xA6, 0x80, 0x95, 0x90])},
                      {0x80: 2}, 0x80, {1: [K_X], -1: [K_X]}),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("d", [1, -1])
def test_boundary_matches_exact_unit_intervention(name, d):
    prog, ram_init, u, kinds = CASES[name]
    dh, flips = _delta_hat(prog, ram_init, u, d)
    ex = _exact(prog, ram_init, u, d)
    assert [k for _, k in flips] == kinds[d]
    off = np.arange(128) != (u - 0x80)
    np.testing.assert_array_equal(dh[off], ex[off])


def test_interior_alone_misses_the_branch():
    """Without the boundary term the dependency carried by the branch is invisible."""
    prog, ram_init, u, _ = CASES["bcs_after_cmp"]
    c0 = _console(prog, ram_init)
    state, bus = soft_system_init(c0)
    trace, _ = record_soft_trace(copy.deepcopy(c0), _N)
    ss.set_relaxation(addr_onesided=1)
    try:
        out = boundary_pass(state, bus, trace, [_N], 1)
    finally:
        ss.set_relaxation()
    assert out["J"][0][0x81 - 0x80, u - 0x80] == 0
    assert _exact(prog, ram_init, u, 1)[0x81 - 0x80] == -1


def test_joystick_cause_flips_the_branch_on_swcha():
    """LDA SWCHA; BMI; INC $81. NOOP reads $FF (BMI taken); holding RIGHT clears bit 7
    (a step of -128 on every SWCHA read), the branch flips and $81 increments."""
    from jaxtari.io.action import Action, apply_action
    prog = {0xF000: _with_loop([0xAD, 0x80, 0x02, 0x30, 0x02, 0xE6, 0x81])}
    c0 = _console(prog, {})
    state, bus = soft_system_init(c0)
    trace, _ = record_soft_trace(copy.deepcopy(c0), _N)
    ss.set_relaxation(addr_onesided=-1)
    try:
        out = boundary_pass(state, bus, trace, [_N], -1, joy_steps=(-128,))
    finally:
        ss.set_relaxation()
    assert out["J"].shape == (1, 128, 129)
    flips = [(int(i), int(out["code"][i, 128])) for i in np.nonzero(out["code"][:, 128])[0]]
    assert [(i, c >> 16) for i, c in flips] == [(1, K_BRANCH)]
    base = _run(copy.deepcopy(c0), _N)
    dh = _signed(_run(copy.deepcopy(c0), _N, (flips[0][0], K_BRANCH, flips[0][1] & 0xFFFF)) - base)
    exact = _signed(_run(apply_action(copy.deepcopy(c0), int(Action.RIGHT)), _N) - base)
    assert exact[0x81 - 0x80] == 1
    np.testing.assert_array_equal(dh, exact)
