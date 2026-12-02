"""FASTHARD RIOT — traceable port of `jaxtari/riot/system.py` (lazy xitari M6532).

All timer arithmetic is uint32 with wrap, then reinterpreted as int32 where
the eager code applies `_i32` — identical to the eager Python-int `_u32`/`_i32`
formulation because every operation involved (+, -, <<, >> of a u32) is a ring
operation mod 2**32 (the right shift is applied to an already-u32 `delta`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

_SHIFT = jnp.array([0, 3, 6, 10], dtype=jnp.uint32)


def _i32(x_u32):
    return jax.lax.bitcast_convert_type(x_u32, jnp.int32)


def riot_read(S, a, cur):
    """`riot_peek(riot, a, cur)` for a 13-bit address `a` (int32) and the
    monotonic cycle count `cur` (uint32, includes this bus op).
    Returns `(value int32, read_after_int, cycles_when_int_reset)` — the two
    latch fields are the values the eager read leaves (changed only by a
    timer-output read in the expired branch)."""
    reg = a & 0x07
    one = jnp.uint32(1)
    cyc = cur - one
    delta = cyc - S.cycles_when_set
    sh = S.interval_shift
    mt = S.my_timer
    dsh = delta >> sh
    t1 = _i32(mt - dsh - one)
    t2 = _i32((mt << sh) - delta - one)
    expired = t1 < 0
    latch = expired & (t2 <= -2) & (~S.read_after_int)
    rai2 = S.read_after_int | latch
    cwir2 = jnp.where(latch, cur, S.cycles_when_int_reset)
    off = cwir2 - (S.cycles_when_set + (mt << sh))          # u32 (== eager _i32 mod 2**32)
    t3 = _i32(mt - dsh - off)
    timer = jnp.where(expired, jnp.where(rai2, t3, t2), t1)
    timer_v = timer & 0xFF
    instat = jnp.where((t1 >= 0) | S.read_after_int, 0, 0x80)

    swcha_out = S.swcha_out.astype(jnp.int32)
    swacnt = S.swacnt.astype(jnp.int32)
    swcha_in = S.swcha_in.astype(jnp.int32)
    swchb_out = S.swchb_out.astype(jnp.int32)
    swbcnt = S.swbcnt.astype(jnp.int32)
    swchb_in = S.swchb_in.astype(jnp.int32)
    port_a = ((swcha_out & swacnt) | (swcha_in & (~swacnt & 0xFF))) & 0xFF
    port_b = ((swchb_out & swbcnt) | (swchb_in & (~swbcnt & 0xFF))) & 0xFF
    is_timer = (reg == 4) | (reg == 6)
    value = jnp.select(
        [reg == 0, reg == 1, reg == 2, reg == 3, is_timer],
        [port_a, swacnt, port_b, swbcnt, timer_v],
        instat)
    rai_out = jnp.where(is_timer, rai2, S.read_after_int)
    cwir_out = jnp.where(is_timer, cwir2, S.cycles_when_int_reset)
    return value.astype(jnp.int32), rai_out, cwir_out


def riot_write_fields(S, a, v, cur, enable):
    """`riot_poke(riot, a, v, cur)`; returns the dict of changed RIOT fields,
    applied only where `enable` (bool) holds."""
    v8 = v.astype(jnp.uint8)
    is_timer = enable & ((a & 0x14) == 0x14)
    reg = a & 0x07
    port = enable & ~((a & 0x14) == 0x14)
    return dict(
        my_timer=jnp.where(is_timer, v.astype(jnp.uint32), S.my_timer),
        interval_shift=jnp.where(is_timer, _SHIFT[a & 0x03], S.interval_shift),
        cycles_when_set=jnp.where(is_timer, cur, S.cycles_when_set),
        read_after_int=jnp.where(is_timer, False, S.read_after_int),
        swcha_out=jnp.where(port & (reg == 0), v8, S.swcha_out),
        swacnt=jnp.where(port & (reg == 1), v8, S.swacnt),
        swchb_out=jnp.where(port & (reg == 2), v8, S.swchb_out),
        swbcnt=jnp.where(port & (reg == 3), v8, S.swbcnt),
    )
