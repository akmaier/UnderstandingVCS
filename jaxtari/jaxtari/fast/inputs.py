"""FASTHARD stage 3 — inputs: actions -> SWCHA / INPT4-5, paddles, console switches.

Traceable ports of `jaxtari/io/action.py::apply_action` / `console_switches`
and `env/stella_environment.py::_apply_paddle_action`. The action is a traced
int (0..17); the per-ROM choices (player, paddle mode, swap) are static.

Paddles: the eager env keeps the left paddle as a Python int resistance and
writes it into the TIA dump-pot threshold `int(1.6*r*0.01e-6*1.19e6)` (a
float64 expression). The positions an action stream can reach form a small
finite set (+-23,000 steps from the centre, clamped to [27,450, 790,196]), so
FASTHARD stores the position as an index into `PADDLE_VALUES` and looks the
threshold up in a table computed with exactly the eager float expression.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxtari.env import stella_environment as _E
from jaxtari.fast.state import paddle_needed_cycles
from jaxtari.io import action as _A


def _reachable():
    lo, hi, dl, d0 = _E._PADDLE_MIN, _E._PADDLE_MAX, _E._PADDLE_DELTA, _E._PADDLE_DEFAULT
    seen, todo = {d0}, [d0]
    while todo:
        v = todo.pop()
        for w in (min(max(v + dl, lo), hi), min(max(v - dl, lo), hi)):
            if w not in seen:
                seen.add(w)
                todo.append(w)
    vals = sorted(seen)
    pos = {v: i for i, v in enumerate(vals)}
    inc = [pos[min(max(v + dl, lo), hi)] for v in vals]
    dec = [pos[min(max(v - dl, lo), hi)] for v in vals]
    return vals, pos, inc, dec


PADDLE_VALUES, _PADDLE_POS, _INC, _DEC = _reachable()
PADDLE_INC_T = jnp.asarray(np.array(_INC, np.int32))
PADDLE_DEC_T = jnp.asarray(np.array(_DEC, np.int32))
PADDLE_NEEDED_T = jnp.asarray(np.array([paddle_needed_cycles(v) for v in PADDLE_VALUES],
                                       np.int32))
NEEDED_DEFAULT = paddle_needed_cycles(_E._PADDLE_DEFAULT)

_ACTS = [_A.Action(a) for a in range(_A.NUM_ACTIONS)]
LEFT_INC_T = jnp.asarray(np.array([a in _E._ACTIONS_LEFT_PADDLE_INC for a in _ACTS]))
LEFT_DEC_T = jnp.asarray(np.array([a in _E._ACTIONS_LEFT_PADDLE_DEC for a in _ACTS]))
FIRE_T = jnp.asarray(np.array([_A._action_bits_for_player(a, 0)[1] for a in range(18)]))
PRESSED_T = jnp.asarray(np.array(
    [[_A._action_bits_for_player(a, p)[0] for a in range(18)] for p in (0, 1)], np.int32))


def paddle_index(resistance: int | None) -> int:
    """Index of a (reachable) paddle resistance in `PADDLE_VALUES`."""
    r = _E._PADDLE_DEFAULT if resistance is None else int(resistance)
    if r not in _PADDLE_POS:
        raise ValueError(f"paddle resistance {r} not reachable from the default")
    return _PADDLE_POS[r]


def paddle_action(S, action, swap: bool):
    """`StellaEnvironment._apply_paddle_action(action)` (right paddle = default)."""
    a = jnp.asarray(action, jnp.int32)
    pos = S.paddle_pos
    pos = jnp.where(LEFT_INC_T[a], PADDLE_INC_T[pos],
                    jnp.where(LEFT_DEC_T[a], PADDLE_DEC_T[pos], pos))
    left = PADDLE_NEEDED_T[pos]
    right = jnp.int32(NEEDED_DEFAULT)
    pin0, pin1 = (right, left) if swap else (left, right)
    needed = S.paddle_needed.at[0].set(pin0).at[1].set(pin1)
    dump = S.paddle_dump.at[0].set(True).at[1].set(True)
    return S._replace(paddle_pos=pos, paddle_needed=needed, paddle_dump=dump)


def apply_action(S, action, player: int = 0, paddle_mode: bool = False,
                 swap_paddles: bool = False):
    """`io/action.py::apply_action` with a traced `action`."""
    a = jnp.asarray(action, jnp.int32)
    fire = FIRE_T[a]
    prev = S.swcha_in.astype(jnp.int32)
    if paddle_mode:
        if swap_paddles:
            bit = 0x40 if player == 0 else 0x80
        else:
            bit = 0x80 if player == 0 else 0x40
        p = prev | bit
        p = jnp.where(fire, p & (~bit & 0xFF), p)
        return S._replace(swcha_in=(p & 0xFF).astype(jnp.uint8))
    mask = 0xF0 if player == 0 else 0x0F
    p = (prev & (~mask & 0xFF)) | (mask & ~PRESSED_T[player, a])
    inpt = S.inpt.at[4 + player].set(jnp.where(fire, 0x00, 0x80).astype(jnp.uint8))
    return S._replace(swcha_in=(p & 0xFF).astype(jnp.uint8), inpt=inpt)


def switches_byte(select_pressed=False, reset_pressed=False, color=True,
                  p0_difficulty_a=False, p1_difficulty_a=False) -> int:
    """The SWCHB input byte `io/action.py::console_switches` builds."""
    b = 0xFF
    if select_pressed:
        b &= ~_A._SWCHB_SELECT
    if reset_pressed:
        b &= ~_A._SWCHB_RESET
    if not color:
        b &= ~_A._SWCHB_COLOR_OR_BW
    if not p0_difficulty_a:
        b &= ~_A._SWCHB_P0_DIFFICULTY
    if not p1_difficulty_a:
        b &= ~_A._SWCHB_P1_DIFFICULTY
    return b & 0xFF


def console_switches(S, **kw):
    return S._replace(swchb_in=jnp.asarray(switches_byte(**kw), jnp.uint8)
                      + jnp.zeros_like(S.swchb_in))
