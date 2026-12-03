"""FASTHARD TIA timing + register writes (stage 1, render side since stage 3) —
traceable port of the timing parts of `jaxtari/tia/system.py`:

* `tia_advance` (scanline_cycle / color_clock / scanline / lines_since_frame /
  total_cycles, and the end-of-advance drain of a deferred frame end:
  frame+1, scanline=0, hold-gate rebase, colour-loss, buffer-swap arm),
* `tia_apply_wsync` (stall to the next scanline boundary),
* the timing side effects of `tia_poke`: the poke-time max-scanlines cutoff,
  WSYNC, the VSYNC hold-gate (`vsync_finish_clock`), VBLANK D1 and the D7
  dump-pot edges, CXCLR,
* `tia_peek` + the bus noise OR of `bus/system.py::_bus_peek`.

Stage 3: `tia_advance` renders the completed scanline (`fast/tia.py
render_line`, under `lax.cond`), `tia_write_fields` adds the render-side
register effects (`fast/tia.py tia_write_render_fields`), and `tia_read` ORs in
the collision catch-up of the current line prefix (table from
`fast/tia.py catch_up_table`, see `fast/step.py`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxtari.fast.state import VSYNC_FINISH_NEVER
from jaxtari.fast.tia import render_line, tia_write_render_fields

CYCLES_PER_LINE = 76
CLOCKS_PER_LINE = 228

W_VSYNC, W_VBLANK, W_WSYNC, W_CXCLR = 0x00, 0x01, 0x02, 0x2C

# bus/system.py _TIA_PEEK_DRIVEN_MASK
_DRIVEN_MASK = jnp.array([0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0x80, 0xC0,
                          0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00],
                         dtype=jnp.int32)


def tia_advance(S, n):
    """`tia_advance(tia, n)`. `n` int32 >= 0; the eager step never advances
    more than one scanline per call (instruction <= 8 cycles, WSYNC stall to
    the line end), so at most one line is rendered."""
    la0 = (S.scanline_cycle + n) // CYCLES_PER_LINE
    S = jax.lax.cond(la0 > 0, lambda s: s._replace(**render_line(s)), lambda s: s, S)
    return advance_timing(S, n)


def line_ends(S, n):
    """Does advancing by `n` complete the current scanline (render needed)?"""
    return (S.scanline_cycle + n) // CYCLES_PER_LINE > 0


def advance_timing(S, n):
    """The timing part of `tia_advance` (after the line render, if any)."""
    total = S.scanline_cycle + n
    new_sc = total % CYCLES_PER_LINE
    la = total // CYCLES_PER_LINE
    cc = (S.color_clock + n * 3) % CLOCKS_PER_LINE
    line = (S.scanline + la) % S.scanlines_per_frame
    lsf = S.lines_since_frame + la
    vrp = S.vsync_reset_pending
    cla = jnp.where(vrp, S.color_loss_enabled & ((lsf & 1) == 1), S.color_loss_active)
    vfc = jnp.where(vrp & (S.vsync_finish_clock != VSYNC_FINISH_NEVER),
                    S.vsync_finish_clock - lsf * CLOCKS_PER_LINE,
                    S.vsync_finish_clock)
    return S._replace(
        scanline_cycle=new_sc,
        color_clock=cc,
        scanline=jnp.where(vrp, 0, line),
        lines_since_frame=jnp.where(vrp, 0, lsf),
        frame=S.frame + vrp.astype(jnp.int32),
        vsync_finish_clock=vfc,
        vsync_reset_pending=jnp.zeros_like(vrp),
        buffer_swap_pending=S.buffer_swap_pending | vrp,
        color_loss_active=cla,
        total_cycles=S.total_cycles + n.astype(jnp.uint32),
    )


def tia_post_step(S, delta):
    """`_tia_post_step`: advance by the instruction's cycles, then resolve a
    pending WSYNC (stall to the next line). Returns `(S, stall)`."""
    def phase(k, c):
        S, stall = c
        st = jnp.where(S.wsync_pending,
                       (CYCLES_PER_LINE - S.scanline_cycle) % CYCLES_PER_LINE, 0)
        n = jnp.where(k == 0, delta, st)
        S = tia_advance(S, n)          # stall == 0 is a no-op (drain already done)
        return S, jnp.where(k == 0, stall, st)

    S, stall = jax.lax.fori_loop(0, 2, phase, (S, jnp.int32(0)))
    S = S._replace(wsync_pending=jnp.zeros_like(S.wsync_pending))
    return S, stall


def cx_catch_up(S, a, np_, cx):
    """`_tia_catch_up_collisions` before a collision-register read at bus op
    `np_` (beam `color_clock + np_*3`). `cx = (table, ready)`: the prefix table
    of `fast/tia.py catch_up_table` for the instruction-start state. Returns
    `(collisions, miss)`; `miss` = the read needs the table but it is not
    ready (the step then recomputes it and re-executes the instruction)."""
    end = S.color_clock + np_ * 3
    need = ((a & 0x0F) < 8) & (end > 68) & (~S.vblank_active)
    if cx is None:
        return S.collisions, need & False
    tab, ready = cx
    row = tab[jnp.clip(jnp.minimum(end, 228) - 69, 0, 159)]
    coll = jnp.where(need & ready, S.collisions | row.astype(jnp.uint8), S.collisions)
    return coll, need & ~ready


def tia_read(S, a, np_):
    """`tia_peek(tia, a, np_)` + driven mask + floating-bus noise (bus/system.py).
    `np_` = the bus's new pending count: the dump-pot check uses the exact cycle
    of this bus op, `total_cycles + np_` (jutari Task #98, eager 0b7a390d)."""
    reg = a & 0x0F
    coll = S.collisions[reg & 7].astype(jnp.int32)
    pi = jnp.clip(reg - 8, 0, 3)
    ii = jnp.clip(reg - 8, 0, 5)
    # eager: total_cycles + np_ > dump_disabled_cycle + needed (Python ints);
    # exact here while the difference is < 2**31.
    now = S.total_cycles + jnp.asarray(np_).astype(jnp.uint32)
    elapsed = jax.lax.bitcast_convert_type(now - S.dump_disabled_cycle, jnp.int32)
    charged = elapsed > S.paddle_needed[pi]
    dump_v = jnp.where(S.dump_enabled, 0, jnp.where(charged, 0x80, 0))
    inpt_v = S.inpt[ii].astype(jnp.int32)
    raw = jnp.where(reg < 8, coll,
          jnp.where(reg < 12, jnp.where(S.paddle_dump[pi], dump_v, inpt_v),
          jnp.where(reg < 14, inpt_v, 0)))
    noise = S.data_bus.astype(jnp.int32) & 0x3F
    return ((raw & _DRIVEN_MASK[reg]) | noise) & 0xFF


def tia_write_fields(S, a, v, beam_cc, beam_sc, enable, np_):
    """`tia_poke(tia, a, v, beam_cc, beam_sc, np_)`; returns the dict of changed
    fields, applied only where `enable` holds. The VBLANK dump-pot release is
    stamped at the exact cycle of this bus op, `total_cycles + np_`."""
    reg = a & 0x3F
    is_colu = (reg >= 0x06) & (reg <= 0x09)
    v8 = jnp.where(is_colu, v & 0xFE, v) & 0xFF
    render = tia_write_render_fields(S, reg, v8, beam_cc, beam_sc, enable)
    fc = S.lines_since_frame * CLOCKS_PER_LINE + beam_cc
    # poke-time max-scanlines cutoff (every TIA register)
    cut = enable & (fc // CLOCKS_PER_LINE > S.max_scanlines) & (~S.vsync_reset_pending)
    vrp = S.vsync_reset_pending | cut
    vfc = jnp.where(cut, VSYNC_FINISH_NEVER, S.vsync_finish_clock)
    vsa = S.vsync_active
    # VSYNC hold-gate
    is_vs = enable & (reg == W_VSYNC)
    vset = (v & 0x02) != 0
    vend = is_vs & (~vset) & (fc >= vfc)
    vfc = jnp.where(is_vs & vset, fc + CLOCKS_PER_LINE,
                    jnp.where(vend, VSYNC_FINISH_NEVER, vfc))
    vrp = vrp | vend
    vsa = jnp.where(is_vs, vset, vsa)
    # VBLANK (D1 flag + D7 dump-pot edges)
    is_vb = enable & (reg == W_VBLANK)
    new_dump = (v & 0x80) != 0
    fall = is_vb & S.dump_enabled & (~new_dump)
    rise = is_vb & new_dump & (~S.dump_enabled)
    return dict(
        **render,
        vsync_reset_pending=vrp,
        vsync_finish_clock=vfc,
        vsync_active=vsa,
        wsync_pending=S.wsync_pending | (enable & (reg == W_WSYNC)),
        vblank_active=jnp.where(is_vb, (v & 0x02) != 0, S.vblank_active),
        dump_enabled=jnp.where(fall, False, jnp.where(rise, True, S.dump_enabled)),
        dump_disabled_cycle=jnp.where(
            fall, S.total_cycles + jnp.asarray(np_).astype(jnp.uint32),
            S.dump_disabled_cycle),
        collisions=jnp.where(enable & (reg == W_CXCLR),
                             jnp.zeros_like(S.collisions), S.collisions),
    )
