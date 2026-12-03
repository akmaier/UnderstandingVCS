"""FASTHARD bus — traceable port of `jaxtari/bus/system.py` peek / poke /
pending_tick (stage 1; all cartridge mappers since stage 2, see `fast/cart.py`).

Every bus op bumps `pending` (the eager `pending_tia_cycles`) and sets
`data_bus` to the byte that crossed the bus. The region decode is computed
branch-free (all four candidate reads, then a select), so a peek/poke is a
fixed small graph that vmaps without control flow.

* cart  (A12=1): the static mapper's `read(S, raw, a)` / `write(S, a, v)`
  (`fast/cart.py`); its bank / slice / SC-RAM updates are applied only when
  the access decodes to the cart. As in the eager bus, a read passes the
  un-masked address (FE banks on A13), a write the 13-bit one.
* TIA   (A7=0):  `tia_peek` value masked by the driven bits, OR'd with the
  low 6 bits of the previous `data_bus` (the floating-bus noise). Writes apply
  the timing side effects at the sub-instruction beam
  `color_clock + pending*3` (pending includes this op), exactly the
  `beam_cc` the eager `_bus_poke` passes to `tia_poke`.
* RIOT  (A7=1, A9=1): lazy timer at `total_cycles + pending`.
* RAM   (A7=1, A9=0): `ram[a & 0x7F]`.
"""
from __future__ import annotations

import jax.numpy as jnp

from jaxtari.fast.riot import riot_read, riot_write_fields
from jaxtari.fast.tia_timing import cx_catch_up, tia_read, tia_write_fields


def _regions(a):
    is_cart = (a & 0x1000) != 0
    is_tia = (~is_cart) & ((a & 0x80) == 0)
    is_riot = (~is_cart) & (~is_tia) & ((a & 0x200) != 0)
    is_ram = (~is_cart) & (~is_tia) & (~is_riot)
    return is_cart, is_tia, is_riot, is_ram


def _apply_cart(S, is_cart, upd):
    return {k: jnp.where(is_cart, v, getattr(S, k)) for k, v in upd.items()}


def peek(S, addr, mapper, cx=None):
    """Returns `(value int32, S)`. `mapper` = `(read, write)` of `make_mapper`.
    `cx` = `(table, ready)` for the collision catch-up of a CXxx read (stage 3,
    see `tia_timing.cx_catch_up`); None = no catch-up (bus-only tests)."""
    raw = jnp.asarray(addr, jnp.int32)
    a = raw & 0x1FFF
    np_ = S.pending + 1
    is_cart, is_tia, is_riot, is_ram = _regions(a)
    cart_v, cart_upd = mapper[0](S, raw, a)
    ram_v = S.ram[a & 0x7F].astype(jnp.int32)
    coll, miss = cx_catch_up(S, a, np_, cx)
    coll = jnp.where(is_tia, coll, S.collisions)
    S = S._replace(collisions=coll, cx_miss=S.cx_miss | (is_tia & miss))
    tia_v = tia_read(S, a, np_)
    cur = S.total_cycles + np_.astype(jnp.uint32)
    riot_v, rai, cwir = riot_read(S, a, cur)
    value = jnp.where(is_cart, cart_v,
            jnp.where(is_tia, tia_v,
            jnp.where(is_riot, riot_v, ram_v)))
    S = S._replace(
        data_bus=value.astype(jnp.uint8),
        pending=np_,
        read_after_int=jnp.where(is_riot, rai, S.read_after_int),
        cycles_when_int_reset=jnp.where(is_riot, cwir, S.cycles_when_int_reset),
        **_apply_cart(S, is_cart, cart_upd),
    )
    return value, S


def poke(S, addr, value, mapper):
    a = jnp.asarray(addr, jnp.int32) & 0x1FFF
    v = jnp.asarray(value, jnp.int32) & 0xFF
    np_ = S.pending + 1
    is_cart, is_tia, is_riot, is_ram = _regions(a)
    cart_f = _apply_cart(S, is_cart, mapper[1](S, a, v))
    ri = a & 0x7F
    ram = S.ram.at[ri].set(jnp.where(is_ram, v.astype(jnp.uint8), S.ram[ri]))
    beam_cc = S.color_clock + np_ * 3
    beam_sc = S.scanline_cycle + np_
    tia_f = tia_write_fields(S, a, v, beam_cc, beam_sc, is_tia, np_)
    cur = S.total_cycles + np_.astype(jnp.uint32)
    riot_f = riot_write_fields(S, a, v, cur, is_riot)
    return S._replace(ram=ram, data_bus=v.astype(jnp.uint8), pending=np_,
                      **tia_f, **riot_f, **cart_f)


def tick(S):
    """`pending_tick`: one counted internal cycle, no bus traffic."""
    return S._replace(pending=S.pending + 1)


SLOT_NONE, SLOT_TICK, SLOT_READ, SLOT_WRITE = 0, 1, 2, 3


def access(S, addr, wval, kind, mapper, cx=None, can_write=True):
    """One micro-op slot of the stage-4 CPU (`fast/cpu.py make_cpu`):
    `kind` 0 = nothing, 1 = `tick`, 2 = `peek(addr)`, 3 = `poke(addr, wval)`.
    Both bus paths are evaluated and the changed fields selected (branch-free,
    so it vmaps without evaluating extra branches). Returns `(value, S)`."""
    is_rd = kind == SLOT_READ
    is_wr = kind == SLOT_WRITE
    v, Sr = peek(S, addr, mapper, cx)
    Sw = poke(S, addr, wval, mapper) if can_write else S
    out = {}
    for k in S._fields:
        a, r, w = getattr(S, k), getattr(Sr, k), getattr(Sw, k)
        if r is a and w is a:
            continue
        out[k] = jnp.where(is_wr, w, jnp.where(is_rd, r, a))
    out["pending"] = S.pending + (kind > 0).astype(S.pending.dtype)
    return v, S._replace(**out)
