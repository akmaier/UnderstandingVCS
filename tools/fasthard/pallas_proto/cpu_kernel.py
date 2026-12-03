"""Pallas feasibility prototype for option (d): one kernel runs a BLOCK of lanes
through N instructions with the whole per-lane state held in the kernel.

Scope = FASTHARD stage-1 semantics (CPU + RAM + 2K/4K ROM + RIOT + TIA timing:
cycle / colour-clock / scanline / frame counters, WSYNC, the VSYNC hold gate, the
max-scanlines cutoff, VBLANK + dump-pot edges, CXCLR; TIA reads with held
collision latches; no rendering, no queued TIA render writes). The CPU is the
stage-4 table-driven micro-op CPU of `jaxtari/fast/cpu.py make_cpu` (7 bus slots
per opcode from the same tables), rewritten for a block of lanes:

* the state is PACKED: all scalar fields in one int32[B, NF] array (uint32 fields
  bit-cast), RAM int32[B, 128], the small TIA-read arrays in int32[B, 32]
  (option (a) of FASTHARD.md "Kernel reduction");
* inside the kernel every field is an int32/uint32 vector over the L lanes of
  the program instance; per-lane RAM indexing is a one-hot select / reduce over
  the 128 bytes (no gather), ROM and the decode tables are indexed loads from
  refs (`rom_ref[idx]`, `tab_ref[op]`) — Pallas kernels may not capture array
  constants, so every table is an input;
* `lax.fori_loop` over N instructions inside the kernel; a per-instruction trace
  (PC, A, X, Y, SP, P, cycles, scanline, frame, RAM hash) is written to an output
  ref for the bit-exactness check.

Only `interpret=True` is executed here (no GPU). `lower_for_gpu.py` tries the
Triton and Mosaic-GPU lowerings without a device.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from jaxtari.fast import cpu as C

# ------------------------------------------------------------ packed state
U32 = ("cycles", "total_cycles", "dump_disabled_cycle", "my_timer", "interval_shift",
       "cycles_when_set", "cycles_when_int_reset")
FIELDS = ("A", "X", "Y", "SP", "PC", "P", "cycles", "data_bus", "pending",
          "scanline_cycle", "color_clock", "scanline", "frame", "lines_since_frame",
          "total_cycles", "wsync_pending", "vsync_active", "vsync_finish_clock",
          "vsync_reset_pending", "vblank_active", "buffer_swap_pending",
          "color_loss_enabled", "color_loss_active", "max_scanlines", "scanlines_per_frame",
          "dump_enabled", "dump_disabled_cycle", "my_timer", "interval_shift",
          "cycles_when_set", "read_after_int", "cycles_when_int_reset", "swcha_in",
          "swchb_in", "swacnt", "swbcnt", "swcha_out", "swchb_out")
FI = {k: i for i, k in enumerate(FIELDS)}
NF = 64          # padded to a power of 2 (Triton block shapes)
assert len(FIELDS) <= NF
# aux int32[B, 32]: collisions 0..7, inpt 8..13, paddle_dump 16..19, paddle_needed 20..23
A_COLL, A_INPT, A_PDUMP, A_PNEED = 0, 8, 16, 20
TRACE = ("PC", "A", "X", "Y", "SP", "P", "cycles", "scanline", "frame", "ramhash")
TW = 16          # trace width padded to a power of 2

VSYNC_NEVER = 0x7FFFFFFF
CPL, CLK = 76, 228


def pack(S):
    """Batched FastState (leading axis B) -> (fields int32[B,NF], ram int32[B,128], aux int32[B,32])."""
    cols = []
    for k in FIELDS:
        x = getattr(S, k)
        x = jax.lax.bitcast_convert_type(x, jnp.int32) if k in U32 else x.astype(jnp.int32)
        cols.append(x)
    f = jnp.stack(cols, axis=1)
    B = f.shape[0]
    f = jnp.concatenate([f, jnp.zeros((B, NF - f.shape[1]), jnp.int32)], axis=1)
    aux = jnp.zeros((B, 32), jnp.int32)
    aux = aux.at[:, A_COLL:A_COLL + 8].set(S.collisions.astype(jnp.int32))
    aux = aux.at[:, A_INPT:A_INPT + 6].set(S.inpt.astype(jnp.int32))
    aux = aux.at[:, A_PDUMP:A_PDUMP + 4].set(S.paddle_dump.astype(jnp.int32))
    aux = aux.at[:, A_PNEED:A_PNEED + 4].set(S.paddle_needed.astype(jnp.int32))
    return f, S.ram.astype(jnp.int32), aux


def tables():
    """int32[256, 33]: cls, sub, rk, len, base cycles, then 7 slots x (kind, addr, dest, wval)."""
    t = [np.asarray(x) for x in (C.CLS_T, C.SUB_T, C.RK_T, C.LEN_T, C.CYC_T)]
    t += [np.asarray(x) for x in (C.MKIND_T, C.MADDR_T, C.MDEST_T, C.MWVAL_T)]
    cols = [x[:, None] for x in t[:5]]
    for s in range(C.N_SLOTS):
        cols += [t[5][:, s:s + 1], t[6][:, s:s + 1], t[7][:, s:s + 1], t[8][:, s:s + 1]]
    t = np.concatenate(cols, axis=1).astype(np.int32)
    t = np.concatenate([t, np.zeros((256, TABW - t.shape[1]), np.int32)], axis=1)
    return jnp.asarray(t)


TABW = 64


# ------------------------------------------------------------ in-kernel helpers
def _u(x):
    return jax.lax.bitcast_convert_type(x, jnp.uint32)


def _s(x):
    return jax.lax.bitcast_convert_type(x, jnp.int32)


def _onehot_get(arr, idx, n):
    """arr int32[L, n], idx int32[L] -> arr[l, idx[l]] (one-hot reduce, no gather)."""
    io = jax.lax.broadcasted_iota(jnp.int32, arr.shape, 1)
    return jnp.sum(jnp.where(io == idx[:, None], arr, 0), axis=1)


def _onehot_set(arr, idx, val, en):
    io = jax.lax.broadcasted_iota(jnp.int32, arr.shape, 1)
    return jnp.where((io == idx[:, None]) & en[:, None], val[:, None], arr)


def _sel(conds_vals, default):
    out = default
    for c, v in reversed(conds_vals):
        out = jnp.where(c, v, out)
    return out


def _shift_ops(p, v, sub):
    """cpu.py shift_ops without jnp.select (which lowers to stack + argmax)."""
    c_in = p & C.FLAG_C
    res = _sel([(sub == 0, (v << 1) & 0xFF), (sub == 1, (v >> 1) & 0x7F),
                (sub == 2, ((v << 1) | c_in) & 0xFF)], ((v >> 1) | (c_in << 7)) & 0xFF)
    c_out = jnp.where((sub == 0) | (sub == 2), (v >> 7) & 1, v & 1)
    p = p & (0xFF ^ C.FLAG_C ^ C.FLAG_Z ^ C.FLAG_N)
    p = p | c_out | jnp.where(res == 0, C.FLAG_Z, 0) | (res & 0x80)
    return res, (p | C.FLAG_U) & 0xFF


def _riot_read(st, a, cur):
    """jaxtari/fast/riot.py riot_read on lane vectors (u32 arithmetic)."""
    reg = a & 7
    one = jnp.uint32(1)
    delta = (cur - one) - _u(st["cycles_when_set"])
    sh = _u(st["interval_shift"])
    mt = _u(st["my_timer"])
    rai = st["read_after_int"] != 0
    dsh = delta >> sh
    t1 = _s(mt - dsh - one)
    t2 = _s((mt << sh) - delta - one)
    expired = t1 < 0
    latch = expired & (t2 <= -2) & (~rai)
    rai2 = rai | latch
    cwir2 = jnp.where(latch, cur, _u(st["cycles_when_int_reset"]))
    off = cwir2 - (_u(st["cycles_when_set"]) + (mt << sh))
    t3 = _s(mt - dsh - off)
    timer = jnp.where(expired, jnp.where(rai2, t3, t2), t1)
    instat = jnp.where((t1 >= 0) | rai, 0, 0x80)
    pa = ((st["swcha_out"] & st["swacnt"]) | (st["swcha_in"] & (~st["swacnt"] & 0xFF))) & 0xFF
    pb = ((st["swchb_out"] & st["swbcnt"]) | (st["swchb_in"] & (~st["swbcnt"] & 0xFF))) & 0xFF
    is_timer = (reg == 4) | (reg == 6)
    val = _sel([(reg == 0, pa), (reg == 1, st["swacnt"]), (reg == 2, pb),
                (reg == 3, st["swbcnt"]), (is_timer, timer & 0xFF)], instat)
    rai_o = jnp.where(is_timer, rai2, rai).astype(jnp.int32)
    cwir_o = _s(jnp.where(is_timer, cwir2, _u(st["cycles_when_int_reset"])))
    return val, rai_o, cwir_o


DRIVEN = (0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0x80, 0xC0,
          0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00)


def _tia_read(st, aux, a, np_):
    """Dump-pot check at the exact bus-op cycle total_cycles + np_ (eager 0b7a390d)."""
    reg = a & 0x0F
    coll = _onehot_get(aux, A_COLL + (reg & 7), 32)
    pi = jnp.clip(reg - 8, 0, 3)
    ii = jnp.clip(reg - 8, 0, 5)
    elapsed = _s(_u(st["total_cycles"]) + _u(np_) - _u(st["dump_disabled_cycle"]))
    charged = elapsed > _onehot_get(aux, A_PNEED + pi, 32)
    dump_v = jnp.where(st["dump_enabled"] != 0, 0, jnp.where(charged, 0x80, 0))
    inpt_v = _onehot_get(aux, A_INPT + ii, 32)
    pdump = _onehot_get(aux, A_PDUMP + pi, 32) != 0
    raw = jnp.where(reg < 8, coll, jnp.where(reg < 12, jnp.where(pdump, dump_v, inpt_v),
                                             jnp.where(reg < 14, inpt_v, 0)))
    mask = _sel([(reg == i, m) for i, m in enumerate(DRIVEN)], 0)
    return ((raw & mask) | (st["data_bus"] & 0x3F)) & 0xFF


def _regions(a):
    is_cart = (a & 0x1000) != 0
    is_tia = (~is_cart) & ((a & 0x80) == 0)
    is_riot = (~is_cart) & (~is_tia) & ((a & 0x200) != 0)
    return is_cart, is_tia, is_riot, (~is_cart) & (~is_tia) & (~is_riot)


def _access(st, ram, aux, rom_ref, rom_mask, addr, wv, kind, can_write):
    """One bus slot for all lanes: kind 0 none, 1 tick, 2 read, 3 write."""
    raw = addr
    a = raw & 0x1FFF
    is_rd, is_wr = kind == 2, kind == 3
    np_ = st["pending"] + 1
    is_cart, is_tia, is_riot, is_ram = _regions(a)
    # ---- read path
    cart_v = rom_ref[a & rom_mask]
    ram_v = _onehot_get(ram, a & 0x7F, 128)
    tia_v = _tia_read(st, aux, a, np_)
    cur = _u(st["total_cycles"]) + _u(np_)
    riot_v, rai, cwir = _riot_read(st, a, cur)
    rv = jnp.where(is_cart, cart_v, jnp.where(is_tia, tia_v, jnp.where(is_riot, riot_v, ram_v)))
    new = dict(st)
    rr = is_rd & is_riot
    new["read_after_int"] = jnp.where(rr, rai, st["read_after_int"])
    new["cycles_when_int_reset"] = jnp.where(rr, cwir, st["cycles_when_int_reset"])
    db = jnp.where(is_rd, rv, st["data_bus"])
    if can_write:
        v = wv & 0xFF
        ram = _onehot_set(ram, a & 0x7F, v, is_wr & is_ram)
        db = jnp.where(is_wr, v, db)
        # ---- TIA write: timing side effects only (stage 1)
        en = is_wr & is_tia
        reg = a & 0x3F
        beam_cc = st["color_clock"] + np_ * 3
        fc = st["lines_since_frame"] * CLK + beam_cc
        vrp0 = st["vsync_reset_pending"] != 0
        cut = en & (fc // CLK > st["max_scanlines"]) & (~vrp0)
        vrp = vrp0 | cut
        vfc = jnp.where(cut, VSYNC_NEVER, st["vsync_finish_clock"])
        is_vs = en & (reg == 0x00)
        vset = (v & 2) != 0
        vend = is_vs & (~vset) & (fc >= vfc)
        vfc = jnp.where(is_vs & vset, fc + CLK, jnp.where(vend, VSYNC_NEVER, vfc))
        new["vsync_reset_pending"] = (vrp | vend).astype(jnp.int32)
        new["vsync_finish_clock"] = vfc
        new["vsync_active"] = jnp.where(is_vs, vset.astype(jnp.int32), st["vsync_active"])
        new["wsync_pending"] = st["wsync_pending"] | (en & (reg == 0x02)).astype(jnp.int32)
        is_vb = en & (reg == 0x01)
        dump = st["dump_enabled"] != 0
        nd = (v & 0x80) != 0
        fall = is_vb & dump & (~nd)
        rise = is_vb & nd & (~dump)
        new["vblank_active"] = jnp.where(is_vb, vset.astype(jnp.int32), st["vblank_active"])
        new["dump_enabled"] = jnp.where(fall, 0, jnp.where(rise, 1, st["dump_enabled"]))
        new["dump_disabled_cycle"] = jnp.where(
            fall, _s(_u(st["total_cycles"]) + _u(np_)), st["dump_disabled_cycle"])
        cxclr = en & (reg == 0x2C)
        io = jax.lax.broadcasted_iota(jnp.int32, aux.shape, 1)
        aux = jnp.where(cxclr[:, None] & (io < 8), 0, aux)
        # ---- RIOT write
        ew = is_wr & is_riot
        is_t = ew & ((a & 0x14) == 0x14)
        port = ew & ~((a & 0x14) == 0x14)
        r7 = a & 7
        sh = _sel([((a & 3) == 1, 3), ((a & 3) == 2, 6), ((a & 3) == 3, 10)], 0)
        new["my_timer"] = jnp.where(is_t, v, st["my_timer"])
        new["interval_shift"] = jnp.where(is_t, sh, st["interval_shift"])
        new["cycles_when_set"] = jnp.where(is_t, _s(cur), st["cycles_when_set"])
        new["read_after_int"] = jnp.where(is_t, 0, new["read_after_int"])
        for k, r in (("swcha_out", 0), ("swacnt", 1), ("swchb_out", 2), ("swbcnt", 3)):
            new[k] = jnp.where(port & (r7 == r), v, st[k])
    new["data_bus"] = db
    new["pending"] = st["pending"] + (kind > 0).astype(jnp.int32)
    return rv, new, ram, aux


def _advance(st, n):
    total = st["scanline_cycle"] + n
    la = total // CPL
    lsf = st["lines_since_frame"] + la
    vrp = st["vsync_reset_pending"] != 0
    out = dict(st)
    out["scanline_cycle"] = total % CPL
    out["color_clock"] = (st["color_clock"] + n * 3) % CLK
    out["scanline"] = jnp.where(vrp, 0, (st["scanline"] + la) % st["scanlines_per_frame"])
    out["lines_since_frame"] = jnp.where(vrp, 0, lsf)
    out["frame"] = st["frame"] + vrp.astype(jnp.int32)
    out["vsync_finish_clock"] = jnp.where(
        vrp & (st["vsync_finish_clock"] != VSYNC_NEVER),
        st["vsync_finish_clock"] - lsf * CLK, st["vsync_finish_clock"])
    out["vsync_reset_pending"] = jnp.zeros_like(st["vsync_reset_pending"])
    out["buffer_swap_pending"] = st["buffer_swap_pending"] | vrp.astype(jnp.int32)
    out["color_loss_active"] = jnp.where(
        vrp, ((st["color_loss_enabled"] != 0) & ((lsf & 1) == 1)).astype(jnp.int32),
        st["color_loss_active"])
    out["total_cycles"] = _s(_u(st["total_cycles"]) + _u(n))
    return out


def _instruction(st, ram, aux, rom_ref, tab_ref, rom_mask):
    """`make_cpu(...)` exec_instruction + the post-step, for a block of lanes."""
    pc = st["PC"]
    A, X, Y, SP, P = st["A"], st["X"], st["Y"], st["SP"], st["P"]
    two = jnp.full_like(pc, 2)
    op, st, ram, aux = _access(st, ram, aux, rom_ref, rom_mask, pc, pc, two, False)
    def col(i):                                         # per-lane table load (gather)
        return tab_ref[op, i]
    cls, sub, rk, ln, base = (col(i) for i in range(5))
    idx = jnp.where((rk == C.RK_ABSX) | (rk == C.RK_ZPX) | (rk == C.RK_INDX), X, Y)
    idx_mode = (rk == C.RK_ABSX) | (rk == C.RK_ABSY) | (rk == C.RK_INDY)
    bflag = _sel([((op >> 6) & 3 == 0, C.FLAG_N), ((op >> 6) & 3 == 1, C.FLAG_V),
                  ((op >> 6) & 3 == 2, C.FLAG_C)], C.FLAG_Z)
    take = ((P & bflag) != 0) == (((op >> 5) & 1) == 1)
    br_base = (pc + 2) & 0xFFFF
    ret = br_base
    z = jnp.zeros_like(pc)
    t0 = t1 = lo = hi = v = z

    def derived(t0, t1, lo, hi):
        ptr = t0 | (t1 << 8)
        lohi = lo | (hi << 8)
        ibase = jnp.where(rk == C.RK_INDY, lohi, ptr)
        ieff = (ibase + idx) & 0xFFFF
        crossed = ((ibase & 0xFF00) != (ieff & 0xFF00)) & idx_mode
        eff = _sel([(rk == C.RK_IMM, (pc + 1) & 0xFFFF), (rk == C.RK_ZP, t0),
                    ((rk == C.RK_ZPX) | (rk == C.RK_ZPY), (t0 + idx) & 0xFF),
                    (rk == C.RK_ABS, ptr),
                    ((rk == C.RK_ABSX) | (rk == C.RK_ABSY) | (rk == C.RK_INDY), ieff),
                    ((rk == C.RK_IND) | (rk == C.RK_INDX), lohi)], z)
        wrong = (ibase & 0xFF00) | (ieff & 0xFF)
        target = (br_base + C._s8(t0)) & 0xFFFF
        xr = (br_base & 0xFF00) != (target & 0xFF00)
        return ptr, lohi, eff, wrong, crossed, target, xr

    for s in range(1, C.N_SLOTS):
        ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
        mk, ma, md, mw = (col(5 + 4 * s + j) for j in range(4))
        kind = _sel([(mk == C.MK_TICK, 1), (mk == C.MK_READ, 2), (mk == C.MK_WRITE, 3),
                     (mk == C.MK_READ_IF_CROSSED, jnp.where(crossed, 2, 0)),
                     (mk == C.MK_READ_IF_TAKE, jnp.where(take, 2, 0)),
                     (mk == C.MK_READ_IF_TAKE_XR, jnp.where(take & xr, 2, 0))], 0)
        cands = [(pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF, t0, (t0 + X) & 0xFF, (t0 + X + 1) & 0xFF,
                 (t0 + 1) & 0xFF, ptr, (ptr & 0xFF00) | ((ptr + 1) & 0xFF), wrong, eff,
                 br_base, (br_base & 0xFF00) | (target & 0xFF),
                 0x100 + ((SP - 2) & 0xFF), 0x100 + ((SP - 1) & 0xFF), 0x100 + SP,
                 0x100 + ((SP + 1) & 0xFF), 0x100 + ((SP + 2) & 0xFF), 0x100 + ((SP + 3) & 0xFF),
                 jnp.full_like(pc, 0xFFFE), jnp.full_like(pc, 0xFFFF), lohi]
        addr = _sel([(ma == i, c) for i, c in enumerate(cands)], z)
        sh_v, _ = _shift_ops(P, v, jnp.minimum(sub, 3))
        rmw_v = jnp.where(sub <= 3, sh_v, jnp.where(sub == 4, v + 1, v - 1) & 0xFF)
        wv = _sel([(mw == C.MW_STORE, _sel([(sub == 0, A), (sub == 1, X), (sub == 2, Y)], A & X)),
                   (mw == C.MW_V, v), (mw == C.MW_RMW, rmw_v), (mw == C.MW_RETHI, (ret >> 8) & 0xFF),
                   (mw == C.MW_RETLO, ret & 0xFF), (mw == C.MW_PBU, P | C.FLAG_B | C.FLAG_U),
                   (mw == C.MW_PUSH, jnp.where(sub == 0, A, P | C.FLAG_B | C.FLAG_U))], z)
        val, st, ram, aux = _access(st, ram, aux, rom_ref, rom_mask, addr, wv, kind,
                                    C.SLOT_CAN_WRITE[s])
        t0 = jnp.where(md == C.MD_T0, val, t0)
        t1 = jnp.where(md == C.MD_T1, val, t1)
        lo = jnp.where(md == C.MD_LO, val, lo)
        hi = jnp.where(md == C.MD_HI, val, hi)
        v = jnp.where(md == C.MD_V, val, v)

    ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
    s = sub
    a_adc, p_adc = C.adc(P, A, v)
    a_sbc, p_sbc = C.sbc(P, A, v)
    r_A = _sel([((s == 0) | (s == 3), v), (s == 4, A & v), (s == 5, A | v), (s == 6, A ^ v),
                (s == 7, a_adc), (s == 8, a_sbc)], A)
    r_X = jnp.where((s == 1) | (s == 3), v, X)
    r_Y = jnp.where(s == 2, v, Y)
    r_P = _sel([(s <= 3, C.set_zn(P, v)), (s == 4, C.set_zn(P, A & v)), (s == 5, C.set_zn(P, A | v)),
                (s == 6, C.set_zn(P, A ^ v)), (s == 7, p_adc), (s == 8, p_sbc),
                (s == 9, C.compare(P, A, v)), (s == 10, C.compare(P, X, v)),
                (s == 11, C.compare(P, Y, v)), (s == 12, C.bit_flags(P, A, v))], P)
    sv, sp_ = _shift_ops(P, v, jnp.minimum(s, 3))
    incdec = jnp.where(s == 4, v + 1, v - 1) & 0xFF
    m_P = jnp.where(s <= 3, sp_, C.set_zn(P, incdec))
    fl = _sel([(s <= 7, C.FLAG_C), (s <= 9, C.FLAG_I), (s == 10, C.FLAG_V)], C.FLAG_D)
    is_set = (s == 7) | (s == 9) | (s == 12)
    p_flag = (jnp.where(is_set, P | fl, P & (~fl & 0xFF)) | C.FLAG_U) & 0xFF
    inx, iny, dex, dey = (X + 1) & 0xFF, (Y + 1) & 0xFF, (X - 1) & 0xFF, (Y - 1) & 0xFF
    sh_v, sh_p = _shift_ops(P, A, jnp.clip(s - 18, 0, 3))
    is_flag = (s >= 6) & (s <= 12)
    i_A = _sel([(s == 2, X), (s == 3, Y), (s >= 18, sh_v)], A)
    i_X = _sel([(s == 0, A), (s == 4, SP), (s == 14, inx), (s == 16, dex)], X)
    i_Y = _sel([(s == 1, A), (s == 15, iny), (s == 17, dey)], Y)
    i_SP = jnp.where(s == 5, X, SP)
    i_P = _sel([(s == 0, C.set_zn(P, A)), (s == 1, C.set_zn(P, A)), (s == 2, C.set_zn(P, X)),
                (s == 3, C.set_zn(P, Y)), (s == 4, C.set_zn(P, SP)), (s == 5, P | C.FLAG_U),
                (is_flag, p_flag), (s == 13, P), (s == 14, C.set_zn(P, inx)),
                (s == 15, C.set_zn(P, iny)), (s == 16, C.set_zn(P, dex)),
                (s == 17, C.set_zn(P, dey))], sh_p)
    c = cls
    st = dict(st)
    st["A"] = _sel([(c == C.C_READ, r_A), (c == C.C_IMPLIED, i_A), ((c == C.C_PULL) & (s == 0), v)], A) & 0xFF
    st["X"] = _sel([(c == C.C_READ, r_X), (c == C.C_IMPLIED, i_X)], X) & 0xFF
    st["Y"] = _sel([(c == C.C_READ, r_Y), (c == C.C_IMPLIED, i_Y)], Y) & 0xFF
    st["SP"] = _sel([(c == C.C_IMPLIED, i_SP), (c == C.C_JSR, SP - 2), (c == C.C_RTS, SP + 2),
                     (c == C.C_PUSH, SP - 1), (c == C.C_PULL, SP + 1), (c == C.C_BRK, SP - 3),
                     (c == C.C_RTI, SP + 3)], SP) & 0xFF
    st["P"] = _sel([(c == C.C_READ, r_P), (c == C.C_RMW, m_P), (c == C.C_IMPLIED, i_P),
                    (c == C.C_PULL, jnp.where(s == 0, C.set_zn(P, v), v | C.FLAG_U | C.FLAG_B)),
                    (c == C.C_BRK, P | C.FLAG_I | C.FLAG_U), (c == C.C_RTI, v | C.FLAG_U | C.FLAG_B)],
                   P) & 0xFF
    st["PC"] = _sel([((c == C.C_STUB) | (c == C.C_IMPLIED) | (c == C.C_PUSH) | (c == C.C_PULL), pc + 1),
                     (c == C.C_BRANCH, jnp.where(take, target, br_base)),
                     ((c == C.C_JMP) | (c == C.C_JSR), eff), (c == C.C_RTS, lohi + 1),
                     ((c == C.C_BRK) | (c == C.C_RTI), lohi)], pc + ln) & 0xFFFF
    extra = _sel([(c == C.C_READ, crossed.astype(jnp.int32)),
                  (c == C.C_BRANCH, jnp.where(take, 1 + xr.astype(jnp.int32), 0))], 0)
    delta = base + extra
    st["cycles"] = _s(_u(st["cycles"]) + _u(delta))
    # ---- post-step (fast/batch.py order): advance, WSYNC stall, advance
    st = _advance(st, delta)
    stall = jnp.where(st["wsync_pending"] != 0, (CPL - st["scanline_cycle"]) % CPL, 0)
    st = _advance(st, stall)
    st["wsync_pending"] = jnp.zeros_like(stall)
    st["cycles"] = _s(_u(st["cycles"]) + _u(stall))
    st["pending"] = jnp.zeros_like(stall)
    return st, ram, aux


def make_kernel_run(rom, n_instr: int, lanes_per_block: int = 8, interpret=True,
                    trace: bool = True):
    """Return run(fields, ram, aux) -> (fields, ram, aux, trace int32[N, B, len(TRACE)])."""
    rom = np.asarray(rom, np.uint8)
    rom_mask = {2048: 0x07FF, 4096: 0x0FFF}[rom.shape[0]]
    rom_j = jnp.asarray(rom.astype(np.int32))
    tab = tables()
    L = lanes_per_block
    T = TW
    NT = n_instr if trace else 1          # trace=False: a dummy [1, B, TW] output

    def kernel(f_ref, ram_ref, aux_ref, rom_ref, tab_ref, fo_ref, ramo_ref, auxo_ref, tr_ref):
        st = {k: f_ref[:, i] for k, i in FI.items()}
        ram, aux = ram_ref[...], aux_ref[...]
        w = jax.lax.broadcasted_iota(jnp.int32, ram.shape, 1) * 2 + 1

        def body(i, carry):
            st, ram, aux = carry
            st, ram, aux = _instruction(st, ram, aux, rom_ref, tab_ref, rom_mask)
            if trace:
                rh = jnp.sum(ram * w, axis=1)
                for j, k in enumerate(TRACE[:-1]):
                    tr_ref[i, :, j] = st[k]
                tr_ref[i, :, len(TRACE) - 1] = rh
            return st, ram, aux

        st, ram, aux = jax.lax.fori_loop(0, n_instr, body, (st, ram, aux))
        fo_ref[...] = f_ref[...]
        for k, i in FI.items():
            fo_ref[:, i] = st[k]
        ramo_ref[...] = ram
        auxo_ref[...] = aux

    def run(fields, ram, aux):
        B = fields.shape[0]
        assert B % L == 0
        return pl.pallas_call(
            kernel,
            grid=(B // L,),
            in_specs=[pl.BlockSpec((L, NF), lambda b: (b, 0)),
                      pl.BlockSpec((L, 128), lambda b: (b, 0)),
                      pl.BlockSpec((L, 32), lambda b: (b, 0)),
                      pl.BlockSpec(rom_j.shape, lambda b: (0,)),
                      pl.BlockSpec(tab.shape, lambda b: (0, 0))],
            out_specs=[pl.BlockSpec((L, NF), lambda b: (b, 0)),
                       pl.BlockSpec((L, 128), lambda b: (b, 0)),
                       pl.BlockSpec((L, 32), lambda b: (b, 0)),
                       pl.BlockSpec((NT, L, T), lambda b: (0, b, 0))],
            out_shape=[jax.ShapeDtypeStruct((B, NF), jnp.int32),
                       jax.ShapeDtypeStruct((B, 128), jnp.int32),
                       jax.ShapeDtypeStruct((B, 32), jnp.int32),
                       jax.ShapeDtypeStruct((NT, B, T), jnp.int32)],
            interpret=interpret,
        )(fields, ram, aux, rom_j, tab)

    return run, (rom_j, tab)

