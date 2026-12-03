"""Exact difference propagation (`jaxtari.diff.shadow`, todo.md section 5).

Delta_hat_d = (lane RAM - base RAM along the recorded path) + the effect of every
decision the step flips (each flip run on the hard console, as in
test_soft_boundary). Each case must equal the exact intervention RAM[u] += d on every
cell, the cause's own cell included. New against section 3: shifts, masks and carries
(the soft step has no value gradient through them), and the joystick decoded through
shifts.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from tests import test_soft_boundary as tsb
from jaxtari.diff.shadow import shadow_pass
from jaxtari.diff.soft_replay import record_soft_trace
from jaxtari.diff.soft_replay import SoftTrace

N = tsb._N


def _rec(c0):
    trace, _ = record_soft_trace(copy.deepcopy(c0), N)
    rec = {k: np.asarray(getattr(trace, k)).astype(np.int64) for k in SoftTrace._fields}
    for k in ("A", "X", "Y", "SP", "PC", "P"):
        rec[f"init_{k}"] = int(np.asarray(getattr(c0.cpu, k)))
    rec["ram0"] = np.asarray(c0.bus.ram).astype(np.int64)
    rec["rom"] = np.asarray(c0.bus.cart.rom).astype(np.int64)
    return rec


def _check_forward(rec, out):
    np.testing.assert_array_equal(out["base_ram"][-1], rec["ram"][N - 1])


def _delta_hat(prog, ram_init, u, d):
    c0 = tsb._console(prog, ram_init)
    rec = _rec(c0)
    delta = np.zeros((1, 128), np.int64)
    delta[0, u - 0x80] = d
    out = shadow_pass(rec, [N], delta)
    _check_forward(rec, out)
    base = tsb._run(copy.deepcopy(c0), N)
    dh = out["D"][0][:, 0].astype(np.int64)
    flips = []
    for i, _, code in out["dec"]:
        flips.append((int(i), int(code) >> 16))
        dh = dh + tsb._signed(tsb._run(copy.deepcopy(c0), N, (int(i), int(code) >> 16, int(code) & 0xFFFF)) - base)
    return tsb._signed(dh), flips


LSR, CLC = [0x4A], [0x18]
CASES = dict(tsb.CASES)
CASES.update({
    "lsr_lsr": ({0xF000: tsb._with_loop([0xA5, 0x80] + LSR * 2 + [0x85, 0x81])},
                {0x80: 0x07}, 0x80, {1: [], -1: []}),
    "and_mask": ({0xF000: tsb._with_loop([0xA5, 0x80, 0x29, 0x0F, 0x85, 0x81])},
                 {0x80: 0x0F}, 0x80, {1: [], -1: []}),
    "adc_carry_out": ({0xF000: tsb._with_loop([0xA5, 0x80] + CLC + [0x69, 0xF0, 0x85, 0x81,
                                                                    0xA9, 0x00, 0x69, 0x00, 0x85, 0x82])},
                      {0x80: 0x0F}, 0x80, {1: [], -1: []}),
})


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("d", [1, -1])
def test_shadow_matches_exact_unit_intervention(name, d):
    prog, ram_init, u, kinds = CASES[name]
    dh, flips = _delta_hat(prog, ram_init, u, d)
    ex = tsb._exact(prog, ram_init, u, d)
    assert [k for _, k in flips] == kinds[d]
    np.testing.assert_array_equal(dh, ex)


def test_shift_and_mask_are_not_zero():
    """The soft step's interior is 0 through LSR and AND; the shadow interior is not."""
    dh, flips = _delta_hat(*CASES["lsr_lsr"][:3], 1)
    assert flips == [] and dh[0x81 - 0x80] == 1
    dh, flips = _delta_hat(*CASES["and_mask"][:3], 1)
    assert flips == [] and dh[0x81 - 0x80] == -15


def test_joystick_decoded_through_shifts():
    """LDA SWCHA; LSR x4; STA $81 (seaquest's decode). Holding RIGHT clears bit 7:
    $FF -> $7F, so $81 goes $0F -> $07, a change of -8 with no decision."""
    from jaxtari.io.action import Action, apply_action
    prog = {0xF000: tsb._with_loop([0xAD, 0x80, 0x02] + LSR * 4 + [0x85, 0x81])}
    c0 = tsb._console(prog, {})
    rec = _rec(c0)
    out = shadow_pass(rec, [N], np.zeros((1, 128), np.int64), joy_clear=[0x80])
    _check_forward(rec, out)
    base = tsb._run(copy.deepcopy(c0), N)
    exact = tsb._signed(tsb._run(apply_action(copy.deepcopy(c0), int(Action.RIGHT)), N) - base)
    assert exact[0x81 - 0x80] == -8
    assert len(out["dec"]) == 0
    np.testing.assert_array_equal(out["D"][0][:, 0], exact)
