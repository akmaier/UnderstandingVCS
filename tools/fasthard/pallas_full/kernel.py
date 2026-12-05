"""Full-system single-kernel FASTHARD engine (todo.md section 6): one Pallas call runs a
block of L lanes through H frames each — CPU, RAM, all cartridge mappers, RIOT, TIA
timing, TIA register writes and the deferred-write queue, the scanline renderer,
collisions (incl. the mid-line catch-up), the frame loop with actions / paddles / buffer
swap, and the boundary-method flips — with the per-lane state held in the kernel.

The spec is the XLA batched engine `jaxtari/fast/batch.py make_batched_rollout` (itself
bit-exact against the eager machine and xitari): `make_kernel_rollout(...)` returns a
`roll(SB, actions, horizon=None, flips=None, start=None)` with the same arguments and
results (RAM / screen hash / instruction count per frame, the final FastState).

Structure (differences from the XLA engine, all exact):
* Lane state: scalar fields int32[L, NF] (uint32 counters bit-cast), RAM / Superchip RAM
  int32[L, 128], TIA registers int32[L, 64], the write queue as three int32[L, 64]
  arrays (capacity PW_CAP = 48 as in fast/tia.py), small arrays in int32[L, 32].
* The line renderer does not sort the queue: each segment takes the smallest remaining
  key `act * 64 + insertion index` (= the stable argsort order of fast/tia.py), and the
  segment loop runs max(n) + 1 times with per-lane masking. Pixels are [L, 256] (160
  used).
* Frames are synchronised per block: an outer loop over frames, an inner loop over
  instructions until every lane of the block has ended the frame (lanes that ended it
  are frozen). Frame-end records then use a uniform frame index.
* The collision catch-up re-executes the instruction only if some lane read a collision
  register mid-line (block-level `lax.cond`), with the pair hits of the
  instruction-start state — as batch.py.
* Screen: per-row hashes in a global scratch ref; the screen hash of each buffer is
  kept incrementally (row hash change x line constant). Mode "fb" also keeps the
  pixels in a global scratch ref (per-lane row stores).

Triton rules (FASTHARD.md section 3 and the probes of section 6): power-of-2 shapes, no
slicing of computed tensors (columns come from refs or one-hot reductions), no
`jnp.select` / `jnp.any` / stacks of more than 2, every table a kernel input.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from jaxtari.cart.system import (
    E0_FIXED_SLICE, KIND_2K, KIND_4K, KIND_E0, KIND_F4, KIND_F4SC, KIND_F6, KIND_F6SC, KIND_F8,
    KIND_F8SC, KIND_FE)
from jaxtari.env import stella_environment as _E
from jaxtari.fast import cpu as C
from jaxtari.fast import inputs as I
from jaxtari.fast import tia as TT
from jaxtari.fast.batch import LINE_C, ROW_C, row_hash, screen_hash
from jaxtari.fast.frame import BUDGET
from jaxtari.fast.state import FastState, paddle_needed_cycles
from jaxtari.tia import system as _T

SH = TT.SCREEN_HEIGHT        # 312
W = 160
WP = 256                     # padded pixel width
HB = 68
CPL, CLK = 76, 228
VSYNC_NEVER = 0x7FFFFFFF
PW_CAP = TT.PW_CAP           # 48
PWP = 64                     # padded queue width
BIG = 0x7FFFFFFF
YP = 512                     # padded screen rows

# --------------------------------------------------------------------- fields
U32 = {"cycles", "total_cycles", "dump_disabled_cycle", "my_timer", "interval_shift",
       "cycles_when_set", "cycles_when_int_reset"}
STATE_SCALARS = (
    "A", "X", "Y", "SP", "PC", "P", "cycles", "data_bus", "pending",
    "scanline_cycle", "color_clock", "scanline", "frame", "lines_since_frame", "total_cycles",
    "wsync_pending", "vsync_active", "vsync_finish_clock", "vsync_reset_pending", "vblank_active",
    "buffer_swap_pending", "color_loss_enabled", "color_loss_active", "max_scanlines",
    "scanlines_per_frame", "dump_enabled", "dump_disabled_cycle", "my_timer", "interval_shift",
    "cycles_when_set", "read_after_int", "cycles_when_int_reset", "swcha_in", "swchb_in",
    "swacnt", "swbcnt", "swcha_out", "swchb_out", "bank", "pw_n", "pw_overflow",
    "p0_x", "p1_x", "m0_x", "m1_x", "bl_x", "grp0_old", "grp1_old", "enabl_old",
    "hmove_blank", "hmove_blank_next", "p0_skip", "p1_skip", "last_hmove_clock",
    "cosmic_ark", "cosmic_counter", "cosmic_line", "pf_reflect", "vblank_d1_carry",
    "allow_hmove_blanks", "y_start_row", "screen_height_rows", "paddle_pos")
ROLL = ("cur", "h", "k", "n", "fstart", "fk", "fv", "fi", "horizon", "fdone",
        "hsh00", "hsh01", "hsh10", "hsh11")          # hsh<buffer><component>
FIELDS = STATE_SCALARS + ROLL
FI = {k: i for i, k in enumerate(FIELDS)}
NF = 128
assert len(FIELDS) <= NF
A_COLL, A_INPT, A_PDUMP, A_PNEED, A_HMN, A_SLICES = 0, 8, 16, 20, 24, 29
ARRAYS = ("aux", "ram", "scr", "regs", "pwa", "pwr", "pwv")
AW = {"aux": 32, "ram": 128, "scr": 128, "regs": 64, "pwa": PWP, "pwr": PWP, "pwv": PWP}

# TIA register numbers
WR = {k: getattr(_T, "W_" + k) for k in (
    "VSYNC", "VBLANK", "WSYNC", "NUSIZ0", "NUSIZ1", "COLUP0", "COLUP1", "COLUPF", "COLUBK",
    "CTRLPF", "REFP0", "REFP1", "PF0", "PF1", "PF2", "RESP0", "RESP1", "RESM0", "RESM1",
    "RESBL", "GRP0", "GRP1", "ENAM0", "ENAM1", "ENABL", "HMP0", "HMP1", "HMM0", "HMM1",
    "HMBL", "VDELP0", "VDELP1", "VDELBL", "RESMP0", "RESMP1", "HMOVE", "HMCLR", "CXCLR")}
PEND_RESP0, PEND_RESP1 = TT.PEND_RESP0, TT.PEND_RESP1


# --------------------------------------------------------------------- tables
def _tables(cfg):
    """One flat int32 table (power-of-2 length) + {name: offset}."""
    parts = {}
    parts["DEFER"] = np.asarray(TT.DEFER_T).astype(np.int32)
    parts["DELAY"] = np.asarray(TT.DELAY_T).astype(np.int32)
    parts["PFDYN"] = np.asarray(TT.PFDYN_T).astype(np.int32)
    parts["HMB"] = np.asarray(TT.HMB_T).astype(np.int32)
    parts["MOTION"] = np.asarray(TT.MOTION_T).astype(np.int32).reshape(-1)       # [128*16]
    parts["COSMIC"] = np.asarray(TT.COSMIC_T).astype(np.int32)
    parts["RESETW"] = np.asarray(TT.RESET_WHEN_T).astype(np.int32).reshape(-1)   # [8*160*160]
    offs = np.zeros((8, 4), np.int32)
    val = np.zeros((8, 4), np.int32)
    offs[:, :3] = np.asarray(TT.OFFS_T)
    val[:, :3] = np.asarray(TT.VALID_T)
    parts["OFFS"], parts["VALID"] = offs.reshape(-1), val.reshape(-1)
    parts["SCALE"] = np.asarray(TT.SCALE_T).astype(np.int32)
    pfr = np.zeros((2, WP), np.int32)
    pfb = np.zeros((2, WP), np.int32)
    pfr[:, :W] = np.asarray(TT.PF_REG_T)
    pfb[:, :W] = np.asarray(TT.PF_BIT_T)
    parts["PFREG"], parts["PFBIT"] = pfr.reshape(-1), pfb.reshape(-1)
    parts["DRIVEN"] = np.array([0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0x80, 0xC0,
                                0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00], np.int32)
    legal = np.zeros(32, np.int32)
    legal[:18] = cfg.legal
    parts["LEGAL"] = legal
    parts["PINC"] = np.asarray(I.PADDLE_INC_T).astype(np.int32)
    parts["PDEC"] = np.asarray(I.PADDLE_DEC_T).astype(np.int32)
    parts["PNEED"] = np.asarray(I.PADDLE_NEEDED_T).astype(np.int32)
    for k, t in (("LINC", I.LEFT_INC_T), ("LDEC", I.LEFT_DEC_T), ("FIRE", I.FIRE_T)):
        a = np.zeros(32, np.int32)
        a[:18] = np.asarray(t).astype(np.int32)
        parts[k] = a
    pr = np.zeros((2, 32), np.int32)
    pr[:, :18] = np.asarray(I.PRESSED_T)
    parts["PRESSED"] = pr.reshape(-1)
    rc = np.zeros((2, WP), np.int64)
    rc[:, :W] = np.asarray(ROW_C).astype(np.int64)
    parts["ROWC"] = rc.astype(np.uint32).view(np.int32).reshape(-1)
    lc = np.zeros((2, YP), np.int64)
    lc[:, :SH] = np.asarray(LINE_C).astype(np.int64)
    parts["LINEC"] = lc.astype(np.uint32).view(np.int32).reshape(-1)
    off, chunks, pos = {}, [], 0
    for k, a in parts.items():
        off[k] = pos
        chunks.append(np.asarray(a, np.int32).reshape(-1))
        pos += chunks[-1].size
    n = 1 << int(np.ceil(np.log2(pos)))
    flat = np.zeros(n, np.int32)
    flat[:pos] = np.concatenate(chunks)
    return flat, off


def decode_table():
    """int32[256, 64]: cls, sub, rk, len, base cycles, then 7 slots x (kind, addr, dest, wval)."""
    t = [np.asarray(x) for x in (C.CLS_T, C.SUB_T, C.RK_T, C.LEN_T, C.CYC_T)]
    t += [np.asarray(x) for x in (C.MKIND_T, C.MADDR_T, C.MDEST_T, C.MWVAL_T)]
    cols = [x[:, None] for x in t[:5]]
    for s in range(C.N_SLOTS):
        cols += [t[5][:, s:s + 1], t[6][:, s:s + 1], t[7][:, s:s + 1], t[8][:, s:s + 1]]
    t = np.concatenate(cols, axis=1).astype(np.int32)
    return np.concatenate([t, np.zeros((256, 64 - t.shape[1]), np.int32)], axis=1)


# ------------------------------------------------------------- lane helpers
def _u(x):
    return jax.lax.bitcast_convert_type(x, jnp.uint32)


def _s(x):
    return jax.lax.bitcast_convert_type(x, jnp.int32)


def _i(b):
    return b.astype(jnp.int32)


def _b(x):
    return x != 0


def _io(shape):
    return jax.lax.broadcasted_iota(jnp.int32, shape, 1)


def ohget(arr, idx):
    """arr int32[L, n], idx int32[L] -> arr[l, idx[l]]."""
    return jnp.sum(jnp.where(_io(arr.shape) == idx[:, None], arr, 0), axis=1)


def ohset(arr, idx, val, en):
    return jnp.where((_io(arr.shape) == idx[:, None]) & en[:, None], val[:, None], arr)


def col(arr, j: int):
    return jnp.sum(jnp.where(_io(arr.shape) == j, arr, 0), axis=1)


def anyv(m):
    return jnp.max(_i(m)) > 0


def rowany(m):
    return jnp.max(_i(m), axis=1) > 0


def _sel(conds_vals, default):
    out = default
    for c, v in reversed(conds_vals):
        out = jnp.where(c, v, out)
    return out


def mod160(v):
    """Floor-mod 160 for v in (-480, 480)."""
    v = jnp.where(v < 0, v + 160, v)
    v = jnp.where(v < 0, v + 160, v)
    v = jnp.where(v < 0, v + 160, v)
    v = jnp.where(v >= 160, v - 160, v)
    v = jnp.where(v >= 160, v - 160, v)
    return jnp.where(v >= 160, v - 160, v)


def _shift_ops(p, v, sub):
    c_in = p & C.FLAG_C
    res = _sel([(sub == 0, (v << 1) & 0xFF), (sub == 1, (v >> 1) & 0x7F),
                (sub == 2, ((v << 1) | c_in) & 0xFF)], ((v >> 1) | (c_in << 7)) & 0xFF)
    c_out = jnp.where((sub == 0) | (sub == 2), (v >> 7) & 1, v & 1)
    p = p & (0xFF ^ C.FLAG_C ^ C.FLAG_Z ^ C.FLAG_N)
    p = p | c_out | jnp.where(res == 0, C.FLAG_Z, 0) | (res & 0x80)
    return res, (p | C.FLAG_U) & 0xFF


def tree_where(m, a, b):
    """Select dict-of-arrays a where lane mask m (bool[L]) else b."""
    out = {}
    for k in a:
        x, y = a[k], b[k]
        mm = m if x.ndim == 1 else m[:, None]
        out[k] = jnp.where(mm, x, y)
    return out


# ============================================================== the kernel
class Ctx:
    """Static per-ROM configuration and the table refs, closed over by the kernel."""

    def __init__(self, kind, cfg, rom_size, off, budget, mode, record_fb, y0, height):
        self.kind, self.cfg, self.rom_size, self.off = kind, cfg, rom_size, off
        self.budget, self.mode, self.record_fb = budget, mode, record_fb
        self.y0, self.height = y0, height
        self.T = self.rom = self.tab = None

    def tg(self, name, idx):
        return self.T[self.off[name] + idx]


# ---------------------------------------------------------------- mappers
def mapper_read(X, st, raw, a):
    """-> (value, upd dict of mapper fields)."""
    kind, rom = X.kind, X.rom
    if kind in (KIND_2K, KIND_4K):
        return rom[a & (0x07FF if kind == KIND_2K else 0x0FFF)], {}
    if kind == KIND_FE:
        return rom[(raw & 0x0FFF) + jnp.where((raw & 0x2000) == 0, 0x1000, 0)], {}
    if kind == KIND_E0:
        aux = st["aux"]
        slot = (a - 0x1000) >> 10
        sl = jnp.where(slot < 3, ohget(aux, A_SLICES + jnp.clip(slot, 0, 2)), E0_FIXED_SLICE)
        return rom[sl * 0x400 + (a & 0x3FF)], _e0_switch(st, a)
    lo, hi = {KIND_F8: (0x1FF8, 0x1FF9), KIND_F8SC: (0x1FF8, 0x1FF9),
              KIND_F6: (0x1FF6, 0x1FF9), KIND_F6SC: (0x1FF6, 0x1FF9),
              KIND_F4: (0x1FF4, 0x1FFB), KIND_F4SC: (0x1FF4, 0x1FFB)}[kind]
    hot = (a >= lo) & (a <= hi)
    bank = jnp.where(hot, a - lo, st["bank"])
    rom_v = rom[st["bank"] * 0x1000 + (a & 0x0FFF)]
    if kind in (KIND_F8SC, KIND_F6SC, KIND_F4SC):
        in_rd = (a & 0x1F80) == 0x1080
        v = jnp.where(in_rd, ohget(st["scr"], a & 0x7F), rom_v)
        return v, {"bank": jnp.where(in_rd, st["bank"], bank)}
    return rom_v, {"bank": bank}


def _e0_switch(st, a):
    hot = (a >= 0x1FE0) & (a <= 0x1FF7)
    slot = (a - 0x1FE0) >> 3
    aux = st["aux"]
    io = _io(aux.shape)
    sel = hot[:, None] & (io == (A_SLICES + slot)[:, None])
    return {"aux": jnp.where(sel, (a & 7)[:, None], aux)}


def mapper_write(X, st, a, v):
    kind = X.kind
    if kind in (KIND_2K, KIND_4K, KIND_FE):
        return {}
    if kind == KIND_E0:
        return _e0_switch(st, a)
    lo, hi = {KIND_F8: (0x1FF8, 0x1FF9), KIND_F8SC: (0x1FF8, 0x1FF9),
              KIND_F6: (0x1FF6, 0x1FF9), KIND_F6SC: (0x1FF6, 0x1FF9),
              KIND_F4: (0x1FF4, 0x1FFB), KIND_F4SC: (0x1FF4, 0x1FFB)}[kind]
    hot = (a >= lo) & (a <= hi)
    bank = jnp.where(hot, a - lo, st["bank"])
    if kind in (KIND_F8SC, KIND_F6SC, KIND_F4SC):
        in_wr = (a & 0x1F80) == 0x1000
        return {"bank": jnp.where(in_wr, st["bank"], bank),
                "scr": ohset(st["scr"], a & 0x7F, v, in_wr)}
    return {"bank": bank}


# ------------------------------------------------------------------ RIOT
def riot_read(st, a, cur):
    reg = a & 7
    one = jnp.uint32(1)
    delta = (cur - one) - _u(st["cycles_when_set"])
    sh = _u(st["interval_shift"])
    mt = _u(st["my_timer"])
    rai = _b(st["read_after_int"])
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
    return val, _i(jnp.where(is_timer, rai2, rai)), _s(jnp.where(is_timer, cwir2,
                                                                 _u(st["cycles_when_int_reset"])))


def riot_write(st, a, v, cur, en):
    is_t = en & ((a & 0x14) == 0x14)
    port = en & ~((a & 0x14) == 0x14)
    r7 = a & 7
    sh = _sel([((a & 3) == 1, 3), ((a & 3) == 2, 6), ((a & 3) == 3, 10)], 0)
    out = {"my_timer": jnp.where(is_t, v, st["my_timer"]),
           "interval_shift": jnp.where(is_t, sh, st["interval_shift"]),
           "cycles_when_set": jnp.where(is_t, _s(cur), st["cycles_when_set"]),
           "read_after_int": jnp.where(is_t, 0, st["read_after_int"])}
    for k, r in (("swcha_out", 0), ("swacnt", 1), ("swchb_out", 2), ("swbcnt", 3)):
        out[k] = jnp.where(port & (r7 == r), v, st[k])
    return out


# ------------------------------------------------------- render primitives
def object_masks(X, R):
    """fast/tia.py object_masks for a block: six bool[L, 256] masks (x < 160)."""
    regs = R["regs"]
    L = regs.shape[0]
    x = _io((L, WP))
    inside_w = x < W
    refl = _i(_b(R["pf_reflect"]))
    pr = X.tg("PFREG", refl[:, None] * WP + x)
    pbit = X.tg("PFBIT", refl[:, None] * WP + x)
    pfv = jnp.where(pr == 0, col(regs, WR["PF0"])[:, None],
                    jnp.where(pr == 1, col(regs, WR["PF1"])[:, None], col(regs, WR["PF2"])[:, None]))
    pf = (((pfv >> pbit) & 1) == 1) & inside_w
    ctrlpf = col(regs, WR["CTRLPF"])
    ena = jnp.where((col(regs, WR["VDELBL"]) & 1) != 0, R["enabl_old"], col(regs, WR["ENABL"]))
    bsize = jnp.left_shift(1, (ctrlpf >> 4) & 3)
    bl = ((ena & 2) != 0)[:, None] & (mod160(x - R["bl_x"][:, None]) < bsize[:, None]) & inside_w

    def player(k):
        g, rp, nu, vd = (("GRP0", "REFP0", "NUSIZ0", "VDELP0") if k == 0
                         else ("GRP1", "REFP1", "NUSIZ1", "VDELP1"))
        old = R["grp0_old"] if k == 0 else R["grp1_old"]
        grp = jnp.where((col(regs, WR[vd]) & 1) != 0, old, col(regs, WR[g]))
        refl_p = (col(regs, WR[rp]) & 0x08) != 0
        mode = col(regs, WR[nu]) & 7
        scale = X.tg("SCALE", mode)
        lsc = jnp.where(scale == 4, 2, jnp.where(scale == 2, 1, 0))
        noff = _i(scale > 1)
        px = R["p0_x"] if k == 0 else R["p1_x"]
        skip = _b(R["p0_skip"] if k == 0 else R["p1_skip"])
        out = jnp.zeros((L, WP), bool)
        for ci in range(3):
            ok = X.tg("VALID", mode * 4 + ci) != 0
            if ci == 0:
                ok = ok & (~skip)
            d = mod160(x - (px + X.tg("OFFS", mode * 4 + ci) + noff)[:, None])
            ins = d < (8 * scale)[:, None]
            i = jnp.where(ins, d >> lsc[:, None], 0)
            bit = jnp.where(refl_p[:, None], i, 7 - i)
            out = out | (ok[:, None] & ins & (((grp[:, None] >> bit) & 1) == 1))
        return out & inside_w

    def missile(k):
        en_r, nu, rm = (("ENAM0", "NUSIZ0", "RESMP0") if k == 0 else ("ENAM1", "NUSIZ1", "RESMP1"))
        cosmic = R["cosmic_line"] if k == 0 else jnp.full((L,), -1, jnp.int32)
        nusiz = col(regs, WR[nu])
        en = ((col(regs, WR[en_r]) & 2) != 0) & ((col(regs, WR[rm]) & 2) == 0) & (cosmic != 2)
        sc = ((nusiz >> 4) & 3) | jnp.where(cosmic == 1, 1, 0)
        width = jnp.left_shift(1, sc)
        mode = nusiz & 7
        mx = R["m0_x"] if k == 0 else R["m1_x"]
        out = jnp.zeros((L, WP), bool)
        for ci in range(3):
            d = mod160(x - (mx + X.tg("OFFS", mode * 4 + ci))[:, None])
            out = out | ((X.tg("VALID", mode * 4 + ci) != 0)[:, None] & (d < width[:, None]))
        return en[:, None] & out & inside_w

    return {"pf": pf, "bl": bl, "p0": player(0), "p1": player(1), "m0": missile(0),
            "m1": missile(1)}


def colorize(R, m):
    regs = R["regs"]
    L = regs.shape[0]
    x = _io((L, WP))
    bk, pfc = col(regs, WR["COLUBK"])[:, None], col(regs, WR["COLUPF"])[:, None]
    c0, c1 = col(regs, WR["COLUP0"])[:, None], col(regs, WR["COLUP1"])[:, None]
    ctrlpf = col(regs, WR["CTRLPF"])
    pfp = ((ctrlpf & 4) != 0)[:, None]
    score = ((ctrlpf & 2) != 0)[:, None]
    pf_col = jnp.where(score, jnp.where(x < 80, c0, c1), pfc)
    d = jnp.zeros((L, WP), jnp.int32) + bk
    for key, cl in (("pf", pf_col), ("bl", pfc), ("m1", c1), ("p1", c1), ("m0", c0), ("p0", c0)):
        d = jnp.where(m[key], cl, d)
    p = jnp.zeros((L, WP), jnp.int32) + bk
    for key, cl in (("m1", c1), ("p1", c1), ("m0", c0), ("p0", c0), ("pf", pf_col), ("bl", pfc)):
        p = jnp.where(m[key], cl, p)
    return jnp.where(pfp, p, d)


def pair_bytes(m, seg):
    """Collision-latch bytes int32[L] x 8 of the pairs present in `seg` (bool[L,256])."""
    by = [None] * 8
    for a_, b_, byte, bit in TT.PAIRS:
        hit = rowany(m[a_] & m[b_] & seg)
        v = jnp.where(hit, bit, 0)
        by[byte] = v if by[byte] is None else (by[byte] | v)
    return by


def or_collisions(aux, by, en):
    io = _io(aux.shape)
    for b in range(8):
        aux = jnp.where((io == A_COLL + b) & en[:, None], aux | by[b][:, None], aux)
    return aux


R_KEYS = ("p0_x", "p1_x", "m0_x", "m1_x", "bl_x", "grp0_old", "grp1_old", "enabl_old",
          "p0_skip", "p1_skip", "pf_reflect", "cosmic_line")


def render_view(st):
    R = {k: st[k] for k in R_KEYS}
    R["regs"] = st["regs"]
    return R


def apply_write(X, R, reg, val, act, live):
    regs = R["regs"]
    is_r0, is_r1, normal = reg == PEND_RESP0, reg == PEND_RESP1, reg < 64
    ri = reg & 63
    nregs = ohset(regs, ri, val, normal)
    out = dict(R)
    out["regs"] = nregs
    vc = jnp.clip(val, 0, W - 1)
    rw0 = X.tg("RESETW", (col(regs, WR["NUSIZ0"]) & 7) * 25600 + R["p0_x"] * 160 + vc)
    rw1 = X.tg("RESETW", (col(regs, WR["NUSIZ1"]) & 7) * 25600 + R["p1_x"] * 160 + vc)
    out["p0_x"] = jnp.where(is_r0, val, R["p0_x"])
    out["p1_x"] = jnp.where(is_r1, val, R["p1_x"])
    out["p0_skip"] = jnp.where(is_r0, _i(rw0 != -1),
                               jnp.where(normal & (reg == WR["NUSIZ0"]), 0, R["p0_skip"]))
    out["p1_skip"] = jnp.where(is_r1, _i(rw1 != -1),
                               jnp.where(normal & (reg == WR["NUSIZ1"]), 0, R["p1_skip"]))
    g0, g1 = normal & (reg == WR["GRP0"]), normal & (reg == WR["GRP1"])
    out["grp1_old"] = jnp.where(g0, col(nregs, WR["GRP1"]), R["grp1_old"])
    out["grp0_old"] = jnp.where(g1, col(nregs, WR["GRP0"]), R["grp0_old"])
    out["enabl_old"] = jnp.where(g1, col(nregs, WR["ENABL"]), R["enabl_old"])
    out["pf_reflect"] = jnp.where(live & (reg == WR["CTRLPF"]) & (act < HB + 79),
                                  _i((val & 1) == 1), R["pf_reflect"])
    return out


def render_lines(X, st, rm, px_ref, rh_ref, lane0):
    """fast/tia.py render_line_core for the lanes in `rm` (bool[L]), storing the rows
    into the screen buffers. Returns the updated state dict."""
    regs, n = st["regs"], st["pw_n"]
    L = n.shape[0]
    pwa, pwr, pwv = st["pwa"], st["pwr"], st["pwv"]
    idx = _io((L, PWP))
    valid = idx < n[:, None]
    key = jnp.where(valid, pwa * 64 + idx, BIG)
    vb_clear = rowany(valid & (pwr == WR["VBLANK"]) & ((pwv & 2) == 0))
    vis = ~(_b(st["vblank_d1_carry"]) & ~vb_clear)
    R0 = render_view(st)
    R0["pf_reflect"] = jnp.where(vis, col(regs, WR["CTRLPF"]) & 1, R0["pf_reflect"])
    hb = _b(st["hmove_blank"])
    loss = jnp.where(_b(st["color_loss_active"]), 1, 0)
    x = _io((L, WP))
    cc = x + HB
    nmax = jnp.max(jnp.where(rm, n, 0))

    def body(i, c):
        lo, prev, R, vpx, row, cb = c
        has = i < n
        cand = jnp.where(key > prev[:, None], key, BIG)
        kmin = jnp.min(cand, axis=1)
        sel = (key == kmin[:, None]) & has[:, None]
        act = jnp.sum(jnp.where(sel, pwa, 0), axis=1)
        reg = jnp.sum(jnp.where(sel, pwr, 0), axis=1)
        val = jnp.sum(jnp.where(sel, pwv, 0), axis=1)
        hi = jnp.where(has, jnp.clip(act, HB, HB + W), HB + W)
        m = object_masks(X, R)
        seg = (cc >= lo[:, None]) & (cc < hi[:, None]) & (x < W)
        pxv = colorize(R, m) | loss[:, None]
        blank = (hb[:, None] & (x < 8)) | vpx[:, None]
        pxv = jnp.where(blank, 0, pxv)
        row = jnp.where(seg & vis[:, None], pxv, row)
        by = pair_bytes(m, seg)
        cb = [cb[b] | jnp.where(vis, by[b], 0) for b in range(8)]
        R2 = apply_write(X, R, reg, val, act, vis)
        R = tree_where(has, R2, R)
        vpx = jnp.where(has & (reg == WR["VBLANK"]), (val & 2) != 0, vpx)
        return (jnp.maximum(lo, hi), jnp.where(has, kmin, prev), R, vpx, row, cb)

    z = jnp.zeros((L,), jnp.int32)
    init = (z + HB, z - 1, R0, _b(st["vblank_d1_carry"]), jnp.zeros((L, WP), jnp.int32),
            [z] * 8)
    _, _, R, _, row, cb = jax.lax.fori_loop(0, nmax + 1, body, init)

    line = st["scanline"]
    wrote = line >= st["y_start_row"]
    new_row = jnp.where(vis[:, None], row, 0)
    out = dict(st)
    out["aux"] = or_collisions(st["aux"], cb, rm)
    aux = st["aux"]
    mn = [col(aux, A_HMN + j) for j in range(5)]
    m0_x = mod160(R["m0_x"] - mn[2])
    cnt = (st["cosmic_counter"] + 1) & 3
    ca = _b(st["cosmic_ark"])
    m0_x = jnp.where(ca, mod160(m0_x - X.tg("COSMIC", cnt)), m0_x)
    upd = dict(
        regs=R["regs"], p0_x=mod160(R["p0_x"] - mn[0]), p1_x=mod160(R["p1_x"] - mn[1]),
        m0_x=m0_x, m1_x=mod160(R["m1_x"] - mn[3]), bl_x=mod160(R["bl_x"] - mn[4]),
        cosmic_counter=jnp.where(ca, cnt, st["cosmic_counter"]),
        cosmic_line=jnp.where(ca, cnt, st["cosmic_line"]),
        grp0_old=R["grp0_old"], grp1_old=R["grp1_old"], enabl_old=R["enabl_old"],
        p0_skip=z, p1_skip=z, pf_reflect=R["pf_reflect"],
        vblank_d1_carry=_i((col(R["regs"], WR["VBLANK"]) & 2) != 0),
        hmove_blank=_i((~wrote & hb) | _b(st["hmove_blank_next"])),
        hmove_blank_next=z, pw_n=z)
    for k, v in upd.items():
        out[k] = jnp.where(rm[:, None] if v.ndim == 2 else rm, v, st[k])
    io32 = _io(aux.shape)
    out["aux"] = jnp.where(rm[:, None] & (io32 >= A_HMN) & (io32 < A_HMN + 5), 0, out["aux"])

    # ---- store the row: per-row hash (both modes), pixels (mode fb), screen hash
    st_row = rm & wrote
    li = jnp.clip(line, 0, SH - 1)
    lanes = lane0 + jax.lax.broadcasted_iota(jnp.int32, (L,), 0)
    cur = st["cur"]
    r1 = _u(new_row + 1)
    newh = [_s(jnp.sum(r1 * _u(X.tg("ROWC", k * WP + x)), axis=1)) for k in range(2)]
    in_scr = (li >= X.y0) & (li < X.y0 + X.height)
    for k in range(2):
        kk = jnp.zeros((L,), jnp.int32) + k
        old = rh_ref[lanes, cur, li, kk]
        rh_ref[lanes, cur, li, kk] = jnp.where(st_row, newh[k], old)
        lc = _u(X.tg("LINEC", k * YP + li))
        dlt = _s((_u(newh[k]) - _u(old)) * lc)
        dlt = jnp.where(st_row & in_scr, dlt, 0)
        for b in range(2):
            f = f"hsh{b}{k}"
            out[f] = jnp.where(cur == b, _s(_u(out[f]) + _u(dlt)), out[f])
    if X.mode == "fb":
        l2 = lanes[:, None] + jnp.zeros((L, WP), jnp.int32)
        c2 = cur[:, None] + jnp.zeros((L, WP), jnp.int32)
        y2 = li[:, None] + jnp.zeros((L, WP), jnp.int32)
        old = px_ref[l2, c2, y2, x]
        px_ref[l2, c2, y2, x] = jnp.where(st_row[:, None] & (x < W), new_row, old)
    return out


# ------------------------------------------------------------------ TIA bus
def tia_read(X, st, a, np_, cx):
    """(value, aux with catch-up collisions, miss) for a read of TIA address a."""
    reg = a & 0x0F
    aux = st["aux"]
    end = st["color_clock"] + np_ * 3
    need = (reg < 8) & (end > HB) & (~_b(st["vblank_active"]))
    fh, ready = cx
    miss = need & ~ready
    e = jnp.clip(jnp.minimum(end, CLK) - 69, 0, W - 1)
    by = [None] * 8
    for k, (_, _, byte, bit) in enumerate(TT.PAIRS):        # pair k hit at some pixel <= e
        v = jnp.where(fh[k] <= e, bit, 0)
        by[byte] = v if by[byte] is None else (by[byte] | v)
    aux = or_collisions(aux, by, need & ready)
    coll = ohget(aux, A_COLL + (reg & 7))
    pi = jnp.clip(reg - 8, 0, 3)
    ii = jnp.clip(reg - 8, 0, 5)
    elapsed = _s(_u(st["total_cycles"]) + _u(np_) - _u(st["dump_disabled_cycle"]))
    charged = elapsed > ohget(aux, A_PNEED + pi)
    dump_v = jnp.where(_b(st["dump_enabled"]), 0, jnp.where(charged, 0x80, 0))
    inpt_v = ohget(aux, A_INPT + ii)
    pdump = ohget(aux, A_PDUMP + pi) != 0
    raw = jnp.where(reg < 8, coll, jnp.where(reg < 12, jnp.where(pdump, dump_v, inpt_v),
                                             jnp.where(reg < 14, inpt_v, 0)))
    v = ((raw & X.tg("DRIVEN", reg)) | (st["data_bus"] & 0x3F)) & 0xFF
    return v, aux, miss


def tia_write(X, st, a, v, beam_cc, beam_sc, en, np_):
    """fast/tia_timing.py tia_write_fields + fast/tia.py tia_write_render_fields."""
    reg = a & 0x3F
    is_colu = (reg >= 0x06) & (reg <= 0x09)
    v8 = jnp.where(is_colu, v & 0xFE, v) & 0xFF
    out = {}
    regs = st["regs"]
    L = reg.shape[0]
    vis = beam_cc >= HB
    defer = en & vis & (X.tg("DEFER", reg) != 0)
    is_resp = (reg == WR["RESP0"]) | (reg == WR["RESP1"])
    resp_vis = en & vis & is_resp
    imm = en & ~defer & ~resp_vis
    lsf_clock = st["lines_since_frame"] * CLK + beam_cc
    # queue entry
    d = X.tg("DELAY", reg)
    d = jnp.where(d == -1, X.tg("PFDYN", (beam_cc // 3) & 3), d)
    p1 = reg == WR["RESP1"]
    mode_p = jnp.where(p1, col(regs, WR["NUSIZ1"]), col(regs, WR["NUSIZ0"])) & 7
    oldx = jnp.where(p1, st["p1_x"], st["p0_x"])
    newx = mod160(beam_cc - HB + 5)
    when = X.tg("RESETW", mode_p * 25600 + oldx * 160 + newx)
    vb_echo = imm & (reg == WR["VBLANK"]) & vis
    app = defer | resp_vis | vb_echo
    e_act = jnp.where(resp_vis, beam_cc + jnp.where(when == 1, 11, 0),
                      jnp.where(vb_echo, beam_cc + 1, beam_cc + d))
    e_reg = jnp.where(resp_vis, jnp.where(p1, PEND_RESP1, PEND_RESP0), reg)
    e_val = jnp.where(resp_vis, newx, v8)
    n = st["pw_n"]
    slot = jnp.minimum(n, PW_CAP - 1)
    put = app & (n < PW_CAP)
    out["pwa"] = ohset(st["pwa"], slot, e_act, put)
    out["pwr"] = ohset(st["pwr"], slot, e_reg, put)
    out["pwv"] = ohset(st["pwv"], slot, e_val, put)
    out["pw_n"] = n + _i(put)
    out["pw_overflow"] = _i(_b(st["pw_overflow"]) | (app & (n >= PW_CAP)))
    # immediate store + side effects
    old_v = ohget(regs, reg)
    nregs = ohset(regs, reg, v8, imm)
    hmclr = imm & (reg == WR["HMCLR"])
    io = _io(regs.shape)
    hmr = ((io == WR["HMP0"]) | (io == WR["HMP1"]) | (io == WR["HMM0"]) | (io == WR["HMM1"])
           | (io == WR["HMBL"]))
    nregs = jnp.where(hmclr[:, None] & hmr, 0, nregs)
    p0_x, p1_x, m0_x, m1_x, bl_x = (st[k] for k in ("p0_x", "p1_x", "m0_x", "m1_x", "bl_x"))
    p0_skip, p1_skip = st["p0_skip"], st["p1_skip"]

    def middle(nus):
        lo3 = nus & 7
        return jnp.where(lo3 == 5, 8, jnp.where(lo3 == 7, 16, 4))
    rel = en & ((old_v & 2) != 0) & ((v8 & 2) == 0)
    m0_x = jnp.where(rel & (reg == WR["RESMP0"]), mod160(p0_x + middle(col(regs, WR["NUSIZ0"]))), m0_x)
    m1_x = jnp.where(rel & (reg == WR["RESMP1"]), mod160(p1_x + middle(col(regs, WR["NUSIZ1"]))), m1_x)
    r0, r1 = imm & (reg == WR["RESP0"]), imm & (reg == WR["RESP1"])
    p0_skip = jnp.where(r0, _i(X.tg("RESETW", (col(regs, WR["NUSIZ0"]) & 7) * 25600 + p0_x * 160 + 3)
                               != -1), p0_skip)
    p1_skip = jnp.where(r1, _i(X.tg("RESETW", (col(regs, WR["NUSIZ1"]) & 7) * 25600 + p1_x * 160 + 3)
                               != -1), p1_skip)
    p0_x = jnp.where(r0, 3, p0_x)
    p1_x = jnp.where(r1, 3, p1_x)
    mb = jnp.where(vis, mod160(beam_cc - HB + 4), 2)
    chm = lsf_clock - st["last_hmove_clock"]
    m0_x = jnp.where(imm & (reg == WR["RESM0"]), jnp.where((chm == 60) & (beam_cc == 69), 8, mb), m0_x)
    m1_x = jnp.where(imm & (reg == WR["RESM1"]), jnp.where((chm == 9) & (beam_cc == 18), 3, mb), m1_x)
    blv = _sel([((chm == 54) & ((beam_cc == 60) | (beam_cc == 69)), 10),
                ((chm == 9) & (beam_cc == 18), 3), ((chm == 21) & (beam_cc == 30), 6),
                ((chm == 18) & (beam_cc == 27), 5)], mb)
    bl_x = jnp.where(imm & (reg == WR["RESBL"]), blv, bl_x)
    arm = (imm & (reg == WR["HMM0"]) & (((col(regs, WR["HMM0"]) >> 4) & 15) == 7)
           & (((v8 >> 4) & 15) == 6) & (lsf_clock == st["last_hmove_clock"] + 63))
    cosmic_ark = jnp.where(arm, 1, st["cosmic_ark"])
    cosmic_counter = jnp.where(arm, 0, st["cosmic_counter"])
    cosmic_line = jnp.where(arm, -1, st["cosmic_line"])
    hm = imm & (reg == WR["HMOVE"])
    sc7 = beam_sc & 0x7F
    blank = _b(st["allow_hmove_blanks"]) & (X.tg("HMB", sc7) != 0)
    dl = [X.tg("MOTION", sc7 * 16 + ((col(nregs, WR[r]) >> 4) & 15))
          for r in ("HMP0", "HMP1", "HMM0", "HMM1", "HMBL")]
    late = beam_sc >= CPL
    now, nxt = hm & ~late, hm & late
    p0_x = jnp.where(now, mod160(p0_x - dl[0]), p0_x)
    p1_x = jnp.where(now, mod160(p1_x - dl[1]), p1_x)
    m0_x = jnp.where(now, mod160(m0_x - dl[2]), m0_x)
    m1_x = jnp.where(now, mod160(m1_x - dl[3]), m1_x)
    bl_x = jnp.where(now, mod160(bl_x - dl[4]), bl_x)
    p0_skip = jnp.where(now, 0, p0_skip)
    p1_skip = jnp.where(now, 0, p1_skip)
    out["hmove_blank"] = jnp.where(now, _i(blank), st["hmove_blank"])
    out["hmove_blank_next"] = jnp.where(nxt, _i(blank), st["hmove_blank_next"])
    aux = st["aux"]
    ioa = _io(aux.shape)
    for j in range(5):
        aux = jnp.where(nxt[:, None] & (ioa == A_HMN + j), dl[j][:, None], aux)
    out["last_hmove_clock"] = jnp.where(hm, lsf_clock, st["last_hmove_clock"])
    out["cosmic_ark"] = jnp.where(hm, 0, cosmic_ark)
    out["cosmic_counter"] = cosmic_counter
    out["cosmic_line"] = jnp.where(hm, -1, cosmic_line)
    g0, g1 = imm & (reg == WR["GRP0"]), imm & (reg == WR["GRP1"])
    qi = _io((L, PWP))
    match = (qi < n[:, None]) & (st["pwr"] == WR["ENABL"]) & (st["pwa"] <= beam_cc[:, None])
    last = jnp.max(jnp.where(match, qi, -1), axis=1)
    eff_enabl = jnp.where(last >= 0, ohget(st["pwv"], jnp.maximum(last, 0)), col(regs, WR["ENABL"]))
    out["grp1_old"] = jnp.where(g0, col(regs, WR["GRP1"]), st["grp1_old"])
    out["grp0_old"] = jnp.where(g1, col(regs, WR["GRP0"]), st["grp0_old"])
    out["enabl_old"] = jnp.where(g1, eff_enabl, st["enabl_old"])
    vbh = imm & (reg == WR["VBLANK"]) & ~vis
    out["vblank_d1_carry"] = jnp.where(vbh, _i((v8 & 2) != 0), st["vblank_d1_carry"])
    out.update(regs=nregs, p0_x=p0_x, p1_x=p1_x, m0_x=m0_x, m1_x=m1_x, bl_x=bl_x,
               p0_skip=p0_skip, p1_skip=p1_skip)
    # ---- timing side effects
    fc = st["lines_since_frame"] * CLK + beam_cc
    vrp0 = _b(st["vsync_reset_pending"])
    cut = en & (fc // CLK > st["max_scanlines"]) & (~vrp0)
    vrp = vrp0 | cut
    vfc = jnp.where(cut, VSYNC_NEVER, st["vsync_finish_clock"])
    is_vs = en & (reg == WR["VSYNC"])
    vset = (v & 2) != 0
    vend = is_vs & (~vset) & (fc >= vfc)
    vfc = jnp.where(is_vs & vset, fc + CLK, jnp.where(vend, VSYNC_NEVER, vfc))
    out["vsync_reset_pending"] = _i(vrp | vend)
    out["vsync_finish_clock"] = vfc
    out["vsync_active"] = jnp.where(is_vs, _i(vset), st["vsync_active"])
    out["wsync_pending"] = _i(_b(st["wsync_pending"]) | (en & (reg == WR["WSYNC"])))
    is_vb = en & (reg == WR["VBLANK"])
    dump = _b(st["dump_enabled"])
    nd = (v & 0x80) != 0
    fall, rise = is_vb & dump & (~nd), is_vb & nd & (~dump)
    out["vblank_active"] = jnp.where(is_vb, _i((v & 2) != 0), st["vblank_active"])
    out["dump_enabled"] = jnp.where(fall, 0, jnp.where(rise, 1, st["dump_enabled"]))
    out["dump_disabled_cycle"] = jnp.where(fall, _s(_u(st["total_cycles"]) + _u(np_)),
                                           st["dump_disabled_cycle"])
    cxclr = en & (reg == WR["CXCLR"])
    out["aux"] = jnp.where(cxclr[:, None] & (ioa < 8), 0, aux)
    return out


# ------------------------------------------------------------------- bus
def access(X, st, addr, wv, kind, can_write, cx):
    """One micro-op bus slot for all lanes: kind 0 none, 1 tick, 2 read, 3 write.
    Returns (value, st, miss)."""
    raw = addr
    a = raw & 0x1FFF
    is_rd, is_wr = kind == 2, kind == 3
    np_ = st["pending"] + 1
    is_cart = (a & 0x1000) != 0
    is_tia = (~is_cart) & ((a & 0x80) == 0)
    is_riot = (~is_cart) & (~is_tia) & ((a & 0x200) != 0)
    is_ram = (~is_cart) & (~is_tia) & (~is_riot)
    cart_v, cupd = mapper_read(X, st, raw, a)
    ram_v = ohget(st["ram"], a & 0x7F)
    tia_v, aux_rd, miss = tia_read(X, st, a, np_, cx)
    cur = _u(st["total_cycles"]) + _u(np_)
    riot_v, rai, cwir = riot_read(st, a, cur)
    rv = jnp.where(is_cart, cart_v, jnp.where(is_tia, tia_v, jnp.where(is_riot, riot_v, ram_v)))
    new = dict(st)
    rr = is_rd & is_riot
    new["read_after_int"] = jnp.where(rr, rai, st["read_after_int"])
    new["cycles_when_int_reset"] = jnp.where(rr, cwir, st["cycles_when_int_reset"])
    new["aux"] = jnp.where((is_rd & is_tia)[:, None], aux_rd, st["aux"])
    miss = is_rd & is_tia & miss
    rc = is_rd & is_cart
    for k, v in cupd.items():
        new[k] = jnp.where(rc[:, None] if v.ndim == 2 else rc, v, new[k])
    db = jnp.where(is_rd, rv, st["data_bus"])
    if can_write:
        v = wv & 0xFF
        wc = is_wr & is_cart
        for k, val in mapper_write(X, st, a, v).items():
            new[k] = jnp.where(wc[:, None] if val.ndim == 2 else wc, val, new[k])
        new["ram"] = ohset(st["ram"], a & 0x7F, v, is_wr & is_ram)
        db = jnp.where(is_wr, v, db)
        en = is_wr & is_tia
        tw = tia_write(X, st, a, v, st["color_clock"] + np_ * 3, st["scanline_cycle"] + np_, en, np_)
        for k, val in tw.items():
            if k == "aux":
                new[k] = jnp.where(en[:, None], val, new[k])
            else:
                new[k] = jnp.where(en[:, None] if val.ndim == 2 else en, val, new[k])
        ew = is_wr & is_riot
        rw = riot_write(st, a, v, cur, ew)
        for k, val in rw.items():
            new[k] = jnp.where(ew, val, new[k])
    new["data_bus"] = db
    new["pending"] = st["pending"] + _i(kind > 0)
    return rv, new, miss


# ------------------------------------------------------------ instruction
def instruction(X, st, cx):
    """fast/cpu.py make_cpu exec_instruction for a block. Returns (st, delta, miss)."""
    tab = X.tab
    pc = st["PC"]
    A, Xr, Y, SP, P = st["A"], st["X"], st["Y"], st["SP"], st["P"]
    two = jnp.full_like(pc, 2)
    op, st, miss = access(X, st, pc, pc, two, False, cx)

    def tc(i):
        return tab[op, i]
    cls, sub, rk, ln, base = (tc(i) for i in range(5))
    idx = jnp.where((rk == C.RK_ABSX) | (rk == C.RK_ZPX) | (rk == C.RK_INDX), Xr, Y)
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

    def slot(s, c):
        st, miss, t0, t1, lo, hi, v = c
        ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
        mk, ma, md, mw = (tc(5 + 4 * s + j) for j in range(4))
        kind = _sel([(mk == C.MK_TICK, 1), (mk == C.MK_READ, 2), (mk == C.MK_WRITE, 3),
                     (mk == C.MK_READ_IF_CROSSED, jnp.where(crossed, 2, 0)),
                     (mk == C.MK_READ_IF_TAKE, jnp.where(take, 2, 0)),
                     (mk == C.MK_READ_IF_TAKE_XR, jnp.where(take & xr, 2, 0))], 0)
        cands = [(pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF, t0, (t0 + Xr) & 0xFF, (t0 + Xr + 1) & 0xFF,
                 (t0 + 1) & 0xFF, ptr, (ptr & 0xFF00) | ((ptr + 1) & 0xFF), wrong, eff,
                 br_base, (br_base & 0xFF00) | (target & 0xFF),
                 0x100 + ((SP - 2) & 0xFF), 0x100 + ((SP - 1) & 0xFF), 0x100 + SP,
                 0x100 + ((SP + 1) & 0xFF), 0x100 + ((SP + 2) & 0xFF), 0x100 + ((SP + 3) & 0xFF),
                 jnp.full_like(pc, 0xFFFE), jnp.full_like(pc, 0xFFFF), lohi]
        addr = _sel([(ma == i, c) for i, c in enumerate(cands)], z)
        sh_v, _ = _shift_ops(P, v, jnp.minimum(sub, 3))
        rmw_v = jnp.where(sub <= 3, sh_v, jnp.where(sub == 4, v + 1, v - 1) & 0xFF)
        wv = _sel([(mw == C.MW_STORE, _sel([(sub == 0, A), (sub == 1, Xr), (sub == 2, Y)], A & Xr)),
                   (mw == C.MW_V, v), (mw == C.MW_RMW, rmw_v), (mw == C.MW_RETHI, (ret >> 8) & 0xFF),
                   (mw == C.MW_RETLO, ret & 0xFF), (mw == C.MW_PBU, P | C.FLAG_B | C.FLAG_U),
                   (mw == C.MW_PUSH, jnp.where(sub == 0, A, P | C.FLAG_B | C.FLAG_U))], z)
        val, st, m2 = access(X, st, addr, wv, kind, True, cx)
        miss = miss | m2
        t0 = jnp.where(md == C.MD_T0, val, t0)
        t1 = jnp.where(md == C.MD_T1, val, t1)
        lo = jnp.where(md == C.MD_LO, val, lo)
        hi = jnp.where(md == C.MD_HI, val, hi)
        v = jnp.where(md == C.MD_V, val, v)
        return st, miss, t0, t1, lo, hi, v

    st, miss, t0, t1, lo, hi, v = jax.lax.fori_loop(1, C.N_SLOTS, slot, (st, miss, t0, t1, lo, hi, v))

    ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
    s = sub
    a_adc, p_adc = C.adc(P, A, v)
    a_sbc, p_sbc = C.sbc(P, A, v)
    r_A = _sel([((s == 0) | (s == 3), v), (s == 4, A & v), (s == 5, A | v), (s == 6, A ^ v),
                (s == 7, a_adc), (s == 8, a_sbc)], A)
    r_X = jnp.where((s == 1) | (s == 3), v, Xr)
    r_Y = jnp.where(s == 2, v, Y)
    r_P = _sel([(s <= 3, C.set_zn(P, v)), (s == 4, C.set_zn(P, A & v)), (s == 5, C.set_zn(P, A | v)),
                (s == 6, C.set_zn(P, A ^ v)), (s == 7, p_adc), (s == 8, p_sbc),
                (s == 9, C.compare(P, A, v)), (s == 10, C.compare(P, Xr, v)),
                (s == 11, C.compare(P, Y, v)), (s == 12, C.bit_flags(P, A, v))], P)
    sv, sp_ = _shift_ops(P, v, jnp.minimum(s, 3))
    incdec = jnp.where(s == 4, v + 1, v - 1) & 0xFF
    m_P = jnp.where(s <= 3, sp_, C.set_zn(P, incdec))
    fl = _sel([(s <= 7, C.FLAG_C), (s <= 9, C.FLAG_I), (s == 10, C.FLAG_V)], C.FLAG_D)
    is_set = (s == 7) | (s == 9) | (s == 12)
    p_flag = (jnp.where(is_set, P | fl, P & (~fl & 0xFF)) | C.FLAG_U) & 0xFF
    inx, iny, dex, dey = (Xr + 1) & 0xFF, (Y + 1) & 0xFF, (Xr - 1) & 0xFF, (Y - 1) & 0xFF
    sh_v, sh_p = _shift_ops(P, A, jnp.clip(s - 18, 0, 3))
    is_flag = (s >= 6) & (s <= 12)
    i_A = _sel([(s == 2, Xr), (s == 3, Y), (s >= 18, sh_v)], A)
    i_X = _sel([(s == 0, A), (s == 4, SP), (s == 14, inx), (s == 16, dex)], Xr)
    i_Y = _sel([(s == 1, A), (s == 15, iny), (s == 17, dey)], Y)
    i_SP = jnp.where(s == 5, Xr, SP)
    i_P = _sel([(s == 0, C.set_zn(P, A)), (s == 1, C.set_zn(P, A)), (s == 2, C.set_zn(P, Xr)),
                (s == 3, C.set_zn(P, Y)), (s == 4, C.set_zn(P, SP)), (s == 5, P | C.FLAG_U),
                (is_flag, p_flag), (s == 13, P), (s == 14, C.set_zn(P, inx)),
                (s == 15, C.set_zn(P, iny)), (s == 16, C.set_zn(P, dex)),
                (s == 17, C.set_zn(P, dey))], sh_p)
    c = cls
    st = dict(st)
    st["A"] = _sel([(c == C.C_READ, r_A), (c == C.C_IMPLIED, i_A), ((c == C.C_PULL) & (s == 0), v)], A) & 0xFF
    st["X"] = _sel([(c == C.C_READ, r_X), (c == C.C_IMPLIED, i_X)], Xr) & 0xFF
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
    extra = _sel([(c == C.C_READ, _i(crossed)),
                  (c == C.C_BRANCH, jnp.where(take, 1 + _i(xr), 0))], 0)
    delta = base + extra
    st["cycles"] = _s(_u(st["cycles"]) + _u(delta))
    return st, delta, miss


def advance(st, n):
    total = st["scanline_cycle"] + n
    la = total // CPL
    lsf = st["lines_since_frame"] + la
    vrp = _b(st["vsync_reset_pending"])
    out = dict(st)
    out["scanline_cycle"] = total % CPL
    out["color_clock"] = (st["color_clock"] + n * 3) % CLK
    out["scanline"] = jnp.where(vrp, 0, (st["scanline"] + la) % st["scanlines_per_frame"])
    out["lines_since_frame"] = jnp.where(vrp, 0, lsf)
    out["frame"] = st["frame"] + _i(vrp)
    out["vsync_finish_clock"] = jnp.where(vrp & (st["vsync_finish_clock"] != VSYNC_NEVER),
                                          st["vsync_finish_clock"] - lsf * CLK, st["vsync_finish_clock"])
    out["vsync_reset_pending"] = jnp.zeros_like(st["vsync_reset_pending"])
    out["buffer_swap_pending"] = _i(_b(st["buffer_swap_pending"]) | vrp)
    out["color_loss_active"] = jnp.where(
        vrp, _i(_b(st["color_loss_enabled"]) & ((lsf & 1) == 1)), st["color_loss_active"])
    out["total_cycles"] = _s(_u(st["total_cycles"]) + _u(n))
    return out


def first_hits(X, st):
    """Per collision pair (TT.PAIRS order) the first pixel where it occurs in the
    instruction-start state without the queued writes (W = none): the prefix table of
    fast/tia.py catch_up_table, as 15 int32[L] vectors."""
    m = object_masks(X, render_view(st))
    L = st["A"].shape[0]
    x = _io((L, WP))
    return [jnp.min(jnp.where(m[a_] & m[b_], x, W), axis=1) for a_, b_, _, _ in TT.PAIRS]


def step(X, st, px_ref, rh_ref, lane0):
    """One instruction for every lane of the block that has not ended its frame."""
    active = (st["fdone"] == 0) & (st["h"] < st["horizon"])
    fk = st["fk"]
    doflip = active & (fk != 0) & (st["n"] == st["fi"])
    fv = st["fv"] & 0xFF
    sin = dict(st)
    sin["P"] = jnp.where(doflip & (fk == 1), fv, st["P"])
    sin["X"] = jnp.where(doflip & (fk == 3), fv, st["X"])
    sin["Y"] = jnp.where(doflip & (fk == 4), fv, st["Y"])
    L = st["A"].shape[0]
    fh0 = [jnp.zeros((L,), jnp.int32) + W for _ in TT.PAIRS]
    z = jnp.zeros((L,), jnp.int32)
    # pass 0 without the catch-up table; pass 1 (only if a lane read a collision register
    # mid-line) re-executes with it from the instruction-start state, as batch.py.
    def ipass(c):
        k, s_res, d_res, miss0, fh = c
        s, d, m = instruction(X, sin, (fh, k > 0))
        m = m & active
        s_res = tree_where((k == 0) | miss0, s, s_res)
        d_res = jnp.where((k == 0) | miss0, d, d_res)
        miss0 = jnp.where(k == 0, m, miss0)
        fh = jax.lax.cond((k == 0) & anyv(m), lambda: first_hits(X, sin), lambda: fh)
        return k + 1, s_res, d_res, miss0, fh

    _, s1, delta, _, _ = jax.lax.while_loop(
        lambda c: (c[0] == 0) | ((c[0] == 1) & anyv(c[3])), ipass,
        (jnp.int32(0), sin, z, z > 0, fh0))

    # TIA post-step: render the line the advance completes, advance; then the WSYNC stall
    def phase(p, c):
        s1, stall = c
        n = jnp.where(p == 0, delta,
                      jnp.where(_b(s1["wsync_pending"]), (CPL - s1["scanline_cycle"]) % CPL, 0))
        rm = active & ((s1["scanline_cycle"] + n) // CPL > 0)
        s1 = jax.lax.cond(anyv(rm), lambda s: render_lines(X, s, rm, px_ref, rh_ref, lane0),
                          lambda s: s, s1)
        return advance(s1, n), jnp.where(p == 0, stall, n)
    s1, stall = jax.lax.fori_loop(0, 2, phase, (s1, z))
    s1["wsync_pending"] = jnp.zeros_like(stall)
    s1["cycles"] = _s(_u(s1["cycles"]) + _u(stall))
    s1["pending"] = jnp.zeros_like(stall)
    # undo the flip overrides (flip_core.jl)
    s1["P"] = jnp.where(doflip & (fk == 1), st["P"], s1["P"])
    s1["PC"] = jnp.where(doflip & (fk == 2), st["fv"] & 0xFFFF, s1["PC"])
    s1["X"] = jnp.where(doflip & (fk == 3), st["X"], s1["X"])
    s1["Y"] = jnp.where(doflip & (fk == 4), st["Y"], s1["Y"])
    out = tree_where(active, s1, st)
    one = _i(active)
    out["k"] = st["k"] + one
    out["n"] = st["n"] + one
    out["fk"] = jnp.where(doflip, 0, fk)
    fe = active & ((out["frame"] != st["fstart"]) | (out["k"] >= X.budget))
    out["fdone"] = jnp.where(fe, 1, st["fdone"])
    return out


# --------------------------------------------------------------- inputs
def frame_start(X, st, a, en):
    """batch.py frame_start (legal action, paddle, apply_action, buffer swap) where `en`."""
    cfg = X.cfg
    a = X.tg("LEGAL", a)
    out = dict(st)
    aux = st["aux"]
    io = _io(aux.shape)
    if cfg.uses_paddles:
        pos = st["paddle_pos"]
        pos = jnp.where(X.tg("LINC", a) != 0, X.tg("PINC", pos),
                        jnp.where(X.tg("LDEC", a) != 0, X.tg("PDEC", pos), pos))
        left = X.tg("PNEED", pos)
        right = jnp.zeros_like(left) + paddle_needed_cycles(_E._PADDLE_DEFAULT)
        pin0, pin1 = (right, left) if cfg.swap_paddles else (left, right)
        out["paddle_pos"] = pos
        aux = jnp.where(io == A_PNEED, pin0[:, None], aux)
        aux = jnp.where(io == A_PNEED + 1, pin1[:, None], aux)
        aux = jnp.where((io == A_PDUMP) | (io == A_PDUMP + 1), 1, aux)
    fire = X.tg("FIRE", a) != 0
    prev = st["swcha_in"]
    player = cfg.agent_player
    if cfg.uses_paddles:
        if cfg.swap_paddles:
            bit = 0x40 if player == 0 else 0x80
        else:
            bit = 0x80 if player == 0 else 0x40
        p = prev | bit
        p = jnp.where(fire, p & (~bit & 0xFF), p)
        out["swcha_in"] = p & 0xFF
    else:
        mask = 0xF0 if player == 0 else 0x0F
        p = (prev & (~mask & 0xFF)) | (mask & ~X.tg("PRESSED", player * 32 + a))
        out["swcha_in"] = p & 0xFF
        aux = jnp.where(io == A_INPT + 4 + player, jnp.where(fire, 0, 0x80)[:, None], aux)
    out["aux"] = aux
    swap = _b(st["buffer_swap_pending"])
    out["buffer_swap_pending"] = jnp.zeros_like(st["buffer_swap_pending"])
    out = tree_where(en, out, st)
    out["cur"] = jnp.where(en & swap, 1 - st["cur"], st["cur"])
    out["fstart"] = jnp.where(en, out["frame"], st["fstart"])
    out["k"] = jnp.where(en, 0, st["k"])
    return out


# ------------------------------------------------------------- the call
def make_kernel_rollout(rom, kind: int, cfg, mode: str = "hash", lanes_per_block: int = 8,
                        record_fb: bool = False, budget: int = BUDGET, interpret: bool = True,
                        compiler_params=None):
    """Build `roll(SB, actions, horizon=None, flips=None, start=None) -> dict` with the
    contract of `fast/batch.py make_batched_rollout` (ram, screen_hash, instructions,
    state; with record_fb, fb / fb_prev)."""
    if mode not in ("fb", "hash"):
        raise ValueError(mode)
    if record_fb and mode != "fb":
        raise ValueError("record_fb needs mode='fb'")
    rom = np.asarray(rom, np.uint8)
    rom_j = jnp.asarray(rom.astype(np.int32))
    flat, off = _tables(cfg)
    T_j, tab_j = jnp.asarray(flat), jnp.asarray(decode_table())
    y0, height = int(cfg.y_start), min(int(cfg.screen_height), SH - int(cfg.y_start))
    L = lanes_per_block

    def roll(SB, actions, horizon=None, flips=None, start=None):
        actions = jnp.asarray(actions, jnp.int32)
        B, H = actions.shape
        assert B % L == 0, (B, L)
        HP = 1 << max(0, int(np.ceil(np.log2(max(H, 1)))))
        acts = jnp.zeros((B, HP), jnp.int32).at[:, :H].set(actions)
        hz = jnp.full((B,), H, jnp.int32) if horizon is None else \
            jnp.minimum(jnp.asarray(horizon, jnp.int32), H)
        zi = jnp.zeros((B,), jnp.int32)
        fk, fv, fi = (zi, zi, zi) if flips is None else tuple(jnp.asarray(x, jnp.int32) for x in flips)
        mid = start is not None
        fs, k0 = (zi, zi) if start is None else tuple(jnp.asarray(x, jnp.int32) for x in start)
        fields, arrs, px, rh, rhv = pack(SB, mode)
        hsh = _u(jnp.stack([jax.vmap(lambda r: screen_hash(r, y0, height))(rhv[:, b])
                            for b in range(2)], axis=1))                        # [B, 2, 2]
        hsh = _s(hsh)
        roll_cols = dict(cur=zi, h=zi, k=k0, n=zi, fstart=fs, fk=fk, fv=fv, fi=fi, horizon=hz,
                         fdone=zi, hsh00=hsh[:, 0, 0], hsh01=hsh[:, 0, 1], hsh10=hsh[:, 1, 0],
                         hsh11=hsh[:, 1, 1])
        for k, v in roll_cols.items():
            fields = fields.at[:, FI[k]].set(v)
        X = Ctx(int(kind), cfg, rom.shape[0], off, budget, mode, record_fb, y0, height)
        n_in = 1 + len(ARRAYS) + 6

        def kernel(*refs):
            f_ref = refs[0]
            arr_refs = dict(zip(ARRAYS, refs[1:1 + len(ARRAYS)]))
            i = 1 + len(ARRAYS)
            act_ref, rom_ref, tab_ref, T_ref = refs[i:i + 4]
            # inputs i+4 (rh), i+5 (px) are aliased to the outputs below
            o = refs[n_in:]
            fo_ref = o[0]
            arro = dict(zip(ARRAYS, o[1:1 + len(ARRAYS)]))
            j = 1 + len(ARRAYS)
            rh_ref, px_ref, oram_ref, ohash_ref, on_ref = o[j:j + 5]
            ofb_ref = o[j + 5] if record_fb else None
            X.T, X.rom, X.tab = T_ref, rom_ref, tab_ref
            lane0 = pl.program_id(0) * L
            st = {k: f_ref[:, FI[k]] for k in FIELDS}
            for k in ARRAYS:
                st[k] = arr_refs[k][...]
            loc = jax.lax.broadcasted_iota(jnp.int32, (L,), 0)      # lane within the block
            lanes = lane0 + loc                                     # lane within the batch
            if not mid:
                st = frame_start(X, st, act_ref[loc, jnp.zeros((L,), jnp.int32)], st["horizon"] > 0)

            def frame_iter(hi, st):
                run = st["h"] < st["horizon"]
                st = dict(st)
                st["fdone"] = jnp.where(run, 0, 1)
                st = jax.lax.while_loop(lambda s: anyv(s["fdone"] == 0),
                                        lambda s: step(X, s, px_ref, rh_ref, lane0), st)
                # records
                oram_ref[hi, :, :] = jnp.where(run[:, None], st["ram"], 0)
                cur = st["cur"]
                h0 = jnp.where(cur == 0, st["hsh00"], st["hsh10"])
                h1 = jnp.where(cur == 0, st["hsh01"], st["hsh11"])
                io2 = jax.lax.broadcasted_iota(jnp.int32, (L, 2), 1)
                ohash_ref[hi, :, :] = jnp.where(run[:, None], jnp.where(io2 == 0, h0[:, None], h1[:, None]), 0)
                on_ref[hi, :] = jnp.where(run, st["k"], 0)
                if record_fb:
                    xw = _io((L, WP))
                    l2 = lanes[:, None] + jnp.zeros((L, WP), jnp.int32)
                    c2 = cur[:, None] + jnp.zeros((L, WP), jnp.int32)
                    h2 = jnp.zeros((L, WP), jnp.int32) + hi

                    def cp(y, _):
                        y2 = jnp.zeros((L, WP), jnp.int32) + y
                        for b in range(2):
                            cb = c2 if b == 0 else 1 - c2
                            v = px_ref[l2, cb, y2, xw]
                            bb = jnp.zeros((L, WP), jnp.int32) + b
                            ofb_ref[h2, bb, l2, y2, xw] = jnp.where(run[:, None], v, 0)
                        return 0
                    jax.lax.fori_loop(0, SH, cp, 0)
                h2 = st["h"] + _i(run)
                st["h"] = h2
                nxt = run & (h2 < st["horizon"])
                a = act_ref[loc, jnp.clip(h2, 0, HP - 1)]
                return frame_start(X, st, a, nxt)

            st = jax.lax.fori_loop(0, H, frame_iter, st)
            fo_ref[...] = f_ref[...]
            for k in FIELDS:
                fo_ref[:, FI[k]] = st[k]
            for k in ARRAYS:
                arro[k][...] = st[k]

        lane = lambda b: (b, 0)  # noqa: E731
        lane4 = lambda b: (b, 0, 0, 0)  # noqa: E731
        in_specs = [pl.BlockSpec((L, NF), lane)]
        in_specs += [pl.BlockSpec((L, AW[k]), lane) for k in ARRAYS]
        in_specs += [pl.BlockSpec((L, HP), lane), pl.BlockSpec(rom_j.shape, lambda b: (0,)),
                     pl.BlockSpec(tab_j.shape, lambda b: (0, 0)), pl.BlockSpec(T_j.shape, lambda b: (0,)),
                     pl.BlockSpec((B, 2, YP, 2), lambda b: (0, 0, 0, 0)),
                     pl.BlockSpec(px.shape, lambda b: (0, 0, 0, 0))]
        out_specs = [pl.BlockSpec((L, NF), lane)]
        out_specs += [pl.BlockSpec((L, AW[k]), lane) for k in ARRAYS]
        out_specs += [pl.BlockSpec((B, 2, YP, 2), lambda b: (0, 0, 0, 0)),
                      pl.BlockSpec(px.shape, lambda b: (0, 0, 0, 0)),
                      pl.BlockSpec((HP, L, 128), lambda b: (0, b, 0)),
                      pl.BlockSpec((HP, L, 2), lambda b: (0, b, 0)),
                      pl.BlockSpec((HP, L), lambda b: (0, b))]
        out_shape = [jax.ShapeDtypeStruct((B, NF), jnp.int32)]
        out_shape += [jax.ShapeDtypeStruct((B, AW[k]), jnp.int32) for k in ARRAYS]
        out_shape += [jax.ShapeDtypeStruct(rh.shape, jnp.int32), jax.ShapeDtypeStruct(px.shape, jnp.int32),
                      jax.ShapeDtypeStruct((HP, B, 128), jnp.int32),
                      jax.ShapeDtypeStruct((HP, B, 2), jnp.int32),
                      jax.ShapeDtypeStruct((HP, B), jnp.int32)]
        if record_fb:
            out_specs.append(pl.BlockSpec((HP, 2, B, YP, WP), lambda b: (0, 0, 0, 0, 0)))
            out_shape.append(jax.ShapeDtypeStruct((HP, 2, B, YP, WP), jnp.int32))
        kw = dict(interpret=interpret)
        if compiler_params is not None:
            kw["compiler_params"] = compiler_params
        n_arr = len(ARRAYS)
        res = pl.pallas_call(
            kernel, grid=(B // L,), in_specs=in_specs, out_specs=out_specs, out_shape=out_shape,
            input_output_aliases={1 + n_arr + 4: 1 + n_arr, 1 + n_arr + 5: 2 + n_arr}, **kw,
        )(fields, *[arrs[k] for k in ARRAYS], acts, rom_j, tab_j, T_j, rh, px)
        fo = res[0]
        arro = dict(zip(ARRAYS, res[1:1 + n_arr]))
        rh_o, px_o, oram, ohash, on = res[1 + n_arr:6 + n_arr]
        Sf = unpack(SB, fo, arro, px_o if mode == "fb" else None)
        out = dict(ram=jnp.transpose(oram[:H], (1, 0, 2)).astype(jnp.uint8),
                   screen_hash=_u(jnp.transpose(ohash[:H], (1, 0, 2))),
                   instructions=jnp.transpose(on[:H], (1, 0)), state=Sf, fields=fo)
        if record_fb:
            ofb = res[6 + n_arr]
            fb = jnp.transpose(ofb[:H, 0, :, :SH, :W], (1, 0, 2, 3)).astype(jnp.uint8)
            fbp = jnp.transpose(ofb[:H, 1, :, :SH, :W], (1, 0, 2, 3)).astype(jnp.uint8)
            out["fb"], out["fb_prev"] = fb, fbp
        return out

    return roll


# --------------------------------------------------------- pack / unpack
def pack(SB, mode="fb"):
    """Batched FastState -> (fields int32[B, NF], arrays dict, px, rh, row hashes u32[B,2,312,2]).
    In mode "hash" px is a dummy (the kernel does not touch it)."""
    B = SB.A.shape[0]
    cols = []
    for k in STATE_SCALARS:
        x = getattr(SB, k)
        cols.append(jax.lax.bitcast_convert_type(x, jnp.int32) if k in U32 else x.astype(jnp.int32))
    f = jnp.zeros((B, NF), jnp.int32)
    for i, c in enumerate(cols):
        f = f.at[:, i].set(c)
    aux = jnp.zeros((B, 32), jnp.int32)
    aux = aux.at[:, A_COLL:A_COLL + 8].set(SB.collisions.astype(jnp.int32))
    aux = aux.at[:, A_INPT:A_INPT + 6].set(SB.inpt.astype(jnp.int32))
    aux = aux.at[:, A_PDUMP:A_PDUMP + 4].set(SB.paddle_dump.astype(jnp.int32))
    aux = aux.at[:, A_PNEED:A_PNEED + 4].set(SB.paddle_needed.astype(jnp.int32))
    aux = aux.at[:, A_HMN:A_HMN + 5].set(SB.hmove_motion_next.astype(jnp.int32))
    aux = aux.at[:, A_SLICES:A_SLICES + 3].set(SB.slices.astype(jnp.int32))

    def pad(x, n):
        x = x.astype(jnp.int32)
        return jnp.zeros((B, n), jnp.int32).at[:, :x.shape[1]].set(x)
    arrs = dict(aux=aux, ram=SB.ram.astype(jnp.int32), scr=SB.sc_ram.astype(jnp.int32),
                regs=SB.regs.astype(jnp.int32), pwa=pad(SB.pw_act, PWP), pwr=pad(SB.pw_reg, PWP),
                pwv=pad(SB.pw_val, PWP))
    fbs = jnp.stack([SB.framebuffer, SB.framebuffer_prev], axis=1)          # [B,2,312,160]
    if mode == "fb":
        px = jnp.zeros((B, 2, YP, WP), jnp.int32).at[:, :, :SH, :W].set(fbs.astype(jnp.int32))
    else:
        px = jnp.zeros((1, 1, 1, WP), jnp.int32)
    rhv = jax.vmap(jax.vmap(jax.vmap(row_hash)))(fbs)                       # [B,2,312,2] u32
    rh = jnp.zeros((B, 2, YP, 2), jnp.int32).at[:, :, :SH, :].set(_s(rhv))
    return f, arrs, px, rh, rhv


def unpack(SB, fo, arro, px):
    """Kernel outputs -> FastState (framebuffers from px in mode fb, else SB's)."""
    d = {}
    for i, k in enumerate(STATE_SCALARS):
        ref = getattr(SB, k)
        c = fo[:, i]
        d[k] = jax.lax.bitcast_convert_type(c, jnp.uint32) if k in U32 else c.astype(ref.dtype)
    aux = arro["aux"]
    d["collisions"] = aux[:, A_COLL:A_COLL + 8].astype(jnp.uint8)
    d["inpt"] = aux[:, A_INPT:A_INPT + 6].astype(jnp.uint8)
    d["paddle_dump"] = aux[:, A_PDUMP:A_PDUMP + 4] != 0
    d["paddle_needed"] = aux[:, A_PNEED:A_PNEED + 4]
    d["hmove_motion_next"] = aux[:, A_HMN:A_HMN + 5]
    d["slices"] = aux[:, A_SLICES:A_SLICES + 3]
    d["ram"] = arro["ram"].astype(jnp.uint8)
    d["sc_ram"] = arro["scr"].astype(jnp.uint8)
    d["regs"] = arro["regs"].astype(jnp.uint8)
    d["pw_act"], d["pw_reg"], d["pw_val"] = (arro[k][:, :PW_CAP] for k in ("pwa", "pwr", "pwv"))
    d["cx_miss"] = jnp.zeros_like(SB.cx_miss)
    if px is not None:
        cur = fo[:, FI["cur"]]
        b = jnp.arange(px.shape[0])
        d["framebuffer"] = px[b, cur, :SH, :W].astype(jnp.uint8)
        d["framebuffer_prev"] = px[b, 1 - cur, :SH, :W].astype(jnp.uint8)
    else:
        d["framebuffer"], d["framebuffer_prev"] = SB.framebuffer, SB.framebuffer_prev
    for k in FastState._fields:
        if k not in d:
            d[k] = getattr(SB, k)
        d[k] = jnp.asarray(d[k]).astype(getattr(SB, k).dtype)
    return FastState(**d)
