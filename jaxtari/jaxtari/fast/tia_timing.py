"""FASTHARD TIA, timing only (stage 1) — traceable port of the timing parts of
`jaxtari/tia/system.py`:

* `tia_advance` (scanline_cycle / color_clock / scanline / lines_since_frame /
  total_cycles, and the end-of-advance drain of a deferred frame end:
  frame+1, scanline=0, hold-gate rebase, colour-loss, buffer-swap arm),
* `tia_apply_wsync` (stall to the next scanline boundary),
* the timing side effects of `tia_poke`: the poke-time max-scanlines cutoff,
  WSYNC, the VSYNC hold-gate (`vsync_finish_clock`), VBLANK D1 and the D7
  dump-pot edges, CXCLR,
* `tia_peek` + the bus noise OR of `bus/system.py::_bus_peek`.

NOT modelled (stage 3): the register file, deferred `pending_writes`, object
positions, HMOVE, rendering and therefore collision detection. Collision
latches are STUBBED: they hold the value `from_console` copied and are only
cleared by CXCLR; the eager machine additionally ORs in the collisions its
renderer finds (incl. the partial-scanline catch-up on a CXxx read).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxtari.fast.state import VSYNC_FINISH_NEVER

CYCLES_PER_LINE = 76
CLOCKS_PER_LINE = 228

W_VSYNC, W_VBLANK, W_WSYNC, W_CXCLR = 0x00, 0x01, 0x02, 0x2C

# bus/system.py _TIA_PEEK_DRIVEN_MASK
_DRIVEN_MASK = jnp.array([0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0x80, 0xC0,
                          0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00],
                         dtype=jnp.int32)


def tia_advance(S, n):
    """`tia_advance(tia, n)` restricted to the timing fields. `n` int32 >= 0."""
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
    S = tia_advance(S, delta)
    stall = jnp.where(S.wsync_pending,
                      (CYCLES_PER_LINE - S.scanline_cycle) % CYCLES_PER_LINE, 0)
    S = tia_advance(S, stall)          # stall == 0 is a no-op (drain already done)
    S = S._replace(wsync_pending=jnp.zeros_like(S.wsync_pending))
    return S, stall


def tia_read(S, a):
    """`tia_peek` + driven mask + floating-bus noise (bus/system.py)."""
    reg = a & 0x0F
    coll = S.collisions[reg & 7].astype(jnp.int32)
    pi = jnp.clip(reg - 8, 0, 3)
    ii = jnp.clip(reg - 8, 0, 5)
    # eager: total_cycles > dump_disabled_cycle + needed (Python ints); exact
    # here while total_cycles - dump_disabled_cycle < 2**31.
    elapsed = jax.lax.bitcast_convert_type(S.total_cycles - S.dump_disabled_cycle,
                                           jnp.int32)
    charged = elapsed > S.paddle_needed[pi]
    dump_v = jnp.where(S.dump_enabled, 0, jnp.where(charged, 0x80, 0))
    inpt_v = S.inpt[ii].astype(jnp.int32)
    raw = jnp.where(reg < 8, coll,
          jnp.where(reg < 12, jnp.where(S.paddle_dump[pi], dump_v, inpt_v),
          jnp.where(reg < 14, inpt_v, 0)))
    noise = S.data_bus.astype(jnp.int32) & 0x3F
    return ((raw & _DRIVEN_MASK[reg]) | noise) & 0xFF


def tia_write_fields(S, a, v, beam_cc, enable):
    """Timing side effects of `tia_poke(tia, a, v, beam_cc, ...)`; returns the
    dict of changed fields, applied only where `enable` holds."""
    reg = a & 0x3F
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
        vsync_reset_pending=vrp,
        vsync_finish_clock=vfc,
        vsync_active=vsa,
        wsync_pending=S.wsync_pending | (enable & (reg == W_WSYNC)),
        vblank_active=jnp.where(is_vb, (v & 0x02) != 0, S.vblank_active),
        dump_enabled=jnp.where(fall, False, jnp.where(rise, True, S.dump_enabled)),
        dump_disabled_cycle=jnp.where(fall, S.total_cycles, S.dump_disabled_cycle),
        collisions=jnp.where(enable & (reg == W_CXCLR),
                             jnp.zeros_like(S.collisions), S.collisions),
    )
