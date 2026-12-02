"""FASTHARD stage 3 — TIA register file, deferred writes, rendering, collisions.

Traceable port of the render side of `jaxtari/tia/system.py` and of the
collision catch-up in `jaxtari/bus/system.py`. The eager timing model is the
spec, and it is NOT "render as the beam goes":

* A TIA write (`tia_poke`) either applies IMMEDIATELY to the register file /
  object positions (HBLANK writes, RESM/RESBL, HMOVE, HMCLR, VSYNC, ...) or —
  for the render registers written in the visible region (beam_cc >= 68) — is
  queued in `pending_writes` as `(activation_clock, reg, value)` (plus the
  pseudo-registers 0x40/0x41 for a visible-region RESP0/RESP1 and the visible
  VBLANK echo).
* A scanline is rendered in ONE go when an advance crosses its end
  (`tia_advance` with line_advance > 0), from the state at that moment, with the
  queued writes applied at their activation clocks (stable sort by clock), and
  its collisions OR'd in. Immediate writes therefore affect the WHOLE line they
  were made on (incl. pixels left of the write).
* A CPU read of a collision register first ORs in the collisions of the
  current line's pixels [68, beam) computed from the CURRENT state without the
  queued writes (`_tia_catch_up_collisions`), skipped while VBLANK is on.

Vectorised form: the line render is a `lax.while_loop` over the n+1 segments
between the sorted activation clocks; each iteration computes the six object
masks over the 160 pixels (`object_masks`), composes the colours under the
segment mask, ORs the 15 collision pairs of the segment, then applies the next
queued write. The queue is a fixed-capacity array (`PW_CAP` entries per line).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.tia import system as _T

SCREEN_HEIGHT = _T.SCREEN_HEIGHT          # 312
W = 160
HB = _T.HBLANK_COLOR_CLOCKS               # 68
PW_CAP = 48                               # queued writes per scanline (see notes)

(W_VSYNC, W_VBLANK, W_WSYNC, W_NUSIZ0, W_NUSIZ1, W_COLUP0, W_COLUP1, W_COLUPF,
 W_COLUBK, W_CTRLPF, W_REFP0, W_REFP1, W_PF0, W_PF1, W_PF2, W_RESP0, W_RESP1,
 W_RESM0, W_RESM1, W_RESBL, W_GRP0, W_GRP1, W_ENAM0, W_ENAM1, W_ENABL, W_HMP0,
 W_HMP1, W_HMM0, W_HMM1, W_HMBL, W_VDELP0, W_VDELP1, W_VDELBL, W_RESMP0, W_RESMP1,
 W_HMOVE, W_HMCLR, W_CXCLR) = (
    _T.W_VSYNC, _T.W_VBLANK, _T.W_WSYNC, _T.W_NUSIZ0, _T.W_NUSIZ1, _T.W_COLUP0,
    _T.W_COLUP1, _T.W_COLUPF, _T.W_COLUBK, _T.W_CTRLPF, _T.W_REFP0, _T.W_REFP1,
    _T.W_PF0, _T.W_PF1, _T.W_PF2, _T.W_RESP0, _T.W_RESP1, _T.W_RESM0, _T.W_RESM1,
    _T.W_RESBL, _T.W_GRP0, _T.W_GRP1, _T.W_ENAM0, _T.W_ENAM1, _T.W_ENABL,
    _T.W_HMP0, _T.W_HMP1, _T.W_HMM0, _T.W_HMM1, _T.W_HMBL, _T.W_VDELP0,
    _T.W_VDELP1, _T.W_VDELBL, _T.W_RESMP0, _T.W_RESMP1, _T.W_HMOVE, _T.W_HMCLR,
    _T.W_CXCLR)
PEND_RESP0, PEND_RESP1 = _T._PEND_RESP0, _T._PEND_RESP1

# ------------------------------------------------------------------ tables -- #
_DEFER = np.zeros(64, bool)                 # deferred when beam_cc >= 68
for _r in (W_PF0, W_PF1, W_PF2, W_ENAM0, W_ENAM1, W_ENABL, W_NUSIZ0, W_NUSIZ1,
           W_COLUP0, W_COLUP1, W_COLUPF, W_COLUBK, W_CTRLPF, W_REFP0, W_REFP1,
           W_VDELP0, W_VDELP1, W_VDELBL, W_RESMP0, W_RESMP1, W_GRP0, W_GRP1):
    _DEFER[_r] = True
DEFER_T = jnp.asarray(_DEFER)
DELAY_T = jnp.asarray(np.array(_T._POKE_DELAY_TABLE, np.int32))
PFDYN_T = jnp.asarray(np.array(_T._PF_DYNAMIC_DELAY, np.int32))
HMB_T = jnp.asarray(np.array([_T._hmove_blank_enabled_at(s) for s in range(128)], bool))
MOTION_T = jnp.asarray(np.array(
    [[_T._hmove_motion(s, n << 4) for n in range(16)] for s in range(128)], np.int32))
COSMIC_T = jnp.asarray(np.array(_T._COSMIC_ARK_MOTION, np.int32))
_rw = np.zeros((8, W, W), np.int8)
for _m in range(8):
    for _o in range(W):
        for _n in range(W):
            _rw[_m, _o, _n] = _T._player_reset_when(_m, _o, _n)
RESET_WHEN_T = jnp.asarray(_rw)            # [mode, oldx, newx] -> -1 / 0 / 1
_offs = np.zeros((8, 3), np.int32)
_valid = np.zeros((8, 3), bool)
_scale = np.zeros(8, np.int32)
for _m in range(8):
    _o, _s = _T._NUSIZ_PLAYER_LAYOUT[_m]
    _offs[_m, :len(_o)] = _o
    _valid[_m, :len(_o)] = True
    _scale[_m] = _s
OFFS_T, VALID_T, SCALE_T = jnp.asarray(_offs), jnp.asarray(_valid), jnp.asarray(_scale)
# playfield: pixel x -> (register 0..2 = PF0/PF1/PF2, bit) for reflect off / on
_pfr = np.zeros((2, W), np.int32)
_pfb = np.zeros((2, W), np.int32)
for _refl in range(2):
    for _x in range(W):
        _i = _x // 4 if _x < 80 else ((19 - (_x - 80) // 4) if _refl else (_x - 80) // 4)
        _pfr[_refl, _x], _pfb[_refl, _x] = ((0, 4 + _i) if _i < 4 else
                                            (1, 7 - (_i - 4)) if _i < 12 else
                                            (2, _i - 12))
PF_REG_T, PF_BIT_T = jnp.asarray(_pfr), jnp.asarray(_pfb)
# collision pairs (order of `_apply_pixel_collisions`) -> (byte, bit value)
PAIRS = (("m0", "p1", 0, 0x80), ("m0", "p0", 0, 0x40), ("m1", "p0", 1, 0x80),
         ("m1", "p1", 1, 0x40), ("p0", "pf", 2, 0x80), ("p0", "bl", 2, 0x40),
         ("p1", "pf", 3, 0x80), ("p1", "bl", 3, 0x40), ("m0", "pf", 4, 0x80),
         ("m0", "bl", 4, 0x40), ("m1", "pf", 5, 0x80), ("m1", "bl", 5, 0x40),
         ("bl", "pf", 6, 0x80), ("p0", "p1", 7, 0x80), ("m0", "m1", 7, 0x40))
_pm = np.zeros((len(PAIRS), 8), np.int32)
for _k, (_a, _b, _byte, _bit) in enumerate(PAIRS):
    _pm[_k, _byte] = _bit
PAIR_M = jnp.asarray(_pm)
XS = jnp.arange(W, dtype=jnp.int32)


def _i(x):
    return jnp.asarray(x).astype(jnp.int32)


# ------------------------------------------------------- render sub-state -- #
# The per-line render works on a small dict `R` (a pytree) of the fields a
# queued write can change plus the constant inputs.
R_FIELDS = ("regs", "p0_x", "p1_x", "m0_x", "m1_x", "bl_x", "grp0_old", "grp1_old",
            "enabl_old", "p0_skip", "p1_skip", "pf_reflect", "cosmic_line")


def render_view(S) -> dict:
    R = {k: getattr(S, k) for k in R_FIELDS}
    R["regs"] = _i(S.regs)
    return R


def object_masks(R) -> dict:
    """`_object_pixel_sets` as six bool[160] masks."""
    regs = R["regs"]
    x = XS
    refl = R["pf_reflect"].astype(jnp.int32)
    pfv = jnp.stack([regs[W_PF0], regs[W_PF1], regs[W_PF2]])
    pf = ((pfv[PF_REG_T[refl]] >> PF_BIT_T[refl]) & 1) == 1
    ctrlpf = regs[W_CTRLPF]
    ena = jnp.where((regs[W_VDELBL] & 1) != 0, _i(R["enabl_old"]), regs[W_ENABL])
    bsize = 1 << ((ctrlpf >> 4) & 3)
    bl = ((ena & 2) != 0) & (jnp.mod(x - _i(R["bl_x"]), W) < bsize)

    def player(k):
        grp_r, refp_r, nus_r, vdel_r = ((W_GRP0, W_REFP0, W_NUSIZ0, W_VDELP0) if k == 0
                                        else (W_GRP1, W_REFP1, W_NUSIZ1, W_VDELP1))
        old = _i(R["grp0_old"] if k == 0 else R["grp1_old"])
        grp = jnp.where((regs[vdel_r] & 1) != 0, old, regs[grp_r])
        refl_p = (regs[refp_r] & 0x08) != 0
        mode = regs[nus_r] & 7
        scale = SCALE_T[mode]
        noff = (scale > 1).astype(jnp.int32)
        px = _i(R["p0_x"] if k == 0 else R["p1_x"])
        skip = R["p0_skip"] if k == 0 else R["p1_skip"]
        out = jnp.zeros(W, bool)
        for ci in range(3):
            ok = VALID_T[mode, ci]
            if ci == 0:
                ok = ok & (~skip)
            d = jnp.mod(x - (px + OFFS_T[mode, ci] + noff), W)
            inside = d < 8 * scale
            i = jnp.where(inside, d // scale, 0)
            bit = jnp.where(refl_p, i, 7 - i)
            out = out | (ok & inside & (((grp >> bit) & 1) == 1))
        return out

    def missile(k):
        enam_r, nus_r, resmp_r = ((W_ENAM0, W_NUSIZ0, W_RESMP0) if k == 0
                                  else (W_ENAM1, W_NUSIZ1, W_RESMP1))
        cosmic = _i(R["cosmic_line"]) if k == 0 else jnp.int32(-1)
        nusiz = regs[nus_r]
        en = ((regs[enam_r] & 2) != 0) & ((regs[resmp_r] & 2) == 0) & (cosmic != 2)
        sc = ((nusiz >> 4) & 3) | jnp.where(cosmic == 1, 1, 0)
        width = 1 << sc
        mode = nusiz & 7
        mx = _i(R["m0_x"] if k == 0 else R["m1_x"])
        out = jnp.zeros(W, bool)
        for ci in range(3):
            d = jnp.mod(x - (mx + OFFS_T[mode, ci]), W)
            out = out | (VALID_T[mode, ci] & (d < width))
        return en & out

    return {"pf": pf, "bl": bl, "p0": player(0), "p1": player(1),
            "m0": missile(0), "m1": missile(1)}


def pair_hits(m) -> jnp.ndarray:
    """bool[160, 15] — the collision pairs present at each pixel."""
    return jnp.stack([m[a] & m[b] for a, b, _, _ in PAIRS], axis=1)


def pairs_to_bytes(bits) -> jnp.ndarray:
    """bool[..., 15] -> int32[..., 8] collision-latch bits."""
    return (bits.astype(jnp.int32)[..., :, None] * PAIR_M).sum(axis=-2)


def colorize(R, m) -> jnp.ndarray:
    """`render_pixel` for all 160 pixels (int32[160])."""
    regs = R["regs"]
    bk, pfc, c0, c1 = regs[W_COLUBK], regs[W_COLUPF], regs[W_COLUP0], regs[W_COLUP1]
    ctrlpf = regs[W_CTRLPF]
    pfp = (ctrlpf & 4) != 0
    score = (ctrlpf & 2) != 0
    pf_col = jnp.where(score, jnp.where(XS < 80, c0, c1), pfc)
    # default priority: bg <- pf <- bl <- m1 <- p1 <- m0 <- p0
    d = jnp.full(W, bk, jnp.int32)
    for key, col in (("pf", pf_col), ("bl", pfc), ("m1", c1), ("p1", c1),
                     ("m0", c0), ("p0", c0)):
        d = jnp.where(m[key], col, d)
    # PFP: bg <- m1 <- p1 <- m0 <- p0 <- pf <- bl
    p = jnp.full(W, bk, jnp.int32)
    for key, col in (("m1", c1), ("p1", c1), ("m0", c0), ("p0", c0),
                     ("pf", pf_col), ("bl", pfc)):
        p = jnp.where(m[key], col, p)
    return jnp.where(pfp, p, d)


def apply_write(R, reg, val, act, live):
    """`_apply_pending_write` (+ the render-loop CTRLPF-reflect rule when `live`).
    Returns (R, vblank_px_or_None-mask): the caller handles VBLANK."""
    regs = R["regs"]
    is_r0 = reg == PEND_RESP0
    is_r1 = reg == PEND_RESP1
    normal = reg < 64
    ri = reg & 63
    nregs = regs.at[ri].set(jnp.where(normal, val, regs[ri]))
    out = dict(R)
    out["regs"] = nregs
    rw0 = RESET_WHEN_T[regs[W_NUSIZ0] & 7, _i(R["p0_x"]), jnp.clip(val, 0, W - 1)]
    rw1 = RESET_WHEN_T[regs[W_NUSIZ1] & 7, _i(R["p1_x"]), jnp.clip(val, 0, W - 1)]
    out["p0_x"] = jnp.where(is_r0, val, R["p0_x"]).astype(R["p0_x"].dtype)
    out["p1_x"] = jnp.where(is_r1, val, R["p1_x"]).astype(R["p1_x"].dtype)
    out["p0_skip"] = jnp.where(is_r0, rw0 != -1,
                               jnp.where(normal & (reg == W_NUSIZ0), False, R["p0_skip"]))
    out["p1_skip"] = jnp.where(is_r1, rw1 != -1,
                               jnp.where(normal & (reg == W_NUSIZ1), False, R["p1_skip"]))
    g0 = normal & (reg == W_GRP0)
    g1 = normal & (reg == W_GRP1)
    out["grp1_old"] = jnp.where(g0, nregs[W_GRP1], R["grp1_old"]).astype(R["grp1_old"].dtype)
    out["grp0_old"] = jnp.where(g1, nregs[W_GRP0], R["grp0_old"]).astype(R["grp0_old"].dtype)
    out["enabl_old"] = jnp.where(g1, nregs[W_ENABL], R["enabl_old"]).astype(R["enabl_old"].dtype)
    out["pf_reflect"] = jnp.where(live & (reg == W_CTRLPF) & (act < HB + 79),
                                  (val & 1) == 1, R["pf_reflect"])
    return out


def render_line(S):
    """Render the scanline that the current advance completes (eager
    `tia_advance` with line_advance > 0, for line_advance == 1). Returns the
    dict of updated FastState fields (incl. the framebuffer row)."""
    out, row, line, wrote = render_line_core(S)
    out["framebuffer"] = jnp.where(
        wrote, S.framebuffer.at[jnp.clip(line, 0, SCREEN_HEIGHT - 1)].set(row), S.framebuffer)
    return out


def render_line_core(S):
    """`render_line` without the framebuffer: returns `(fields, row uint8[160],
    line int32, wrote bool)`; the caller stores `row` at `line` when `wrote`
    (stage 4: the batched engine scatters rows into its own screen buffers)."""
    R0 = render_view(S)
    n = _i(S.pw_n)
    idx = jnp.arange(PW_CAP, dtype=jnp.int32)
    valid = idx < n
    key = jnp.where(valid, _i(S.pw_act) * 64 + idx, jnp.int32(0x7FFFFFFF))
    order = jnp.argsort(key)
    acts = _i(S.pw_act)[order]
    pregs = _i(S.pw_reg)[order]
    pvals = _i(S.pw_val)[order]
    vb_clear = valid & (_i(S.pw_reg) == W_VBLANK) & ((_i(S.pw_val) & 2) == 0)
    vis = ~(S.vblank_d1_carry & ~jnp.any(vb_clear))
    # visible branch latches pf_reflect from CTRLPF.D0 at line start
    R0["pf_reflect"] = jnp.where(vis, (R0["regs"][W_CTRLPF] & 1) == 1, R0["pf_reflect"])
    hb = S.hmove_blank
    loss = jnp.where(S.color_loss_active, 1, 0)

    def cond(c):
        return c[0] <= n

    def body(c):
        i, lo, R, vpx, row, coll = c
        hi = jnp.where(i < n, jnp.clip(acts[jnp.minimum(i, PW_CAP - 1)], HB, HB + W), HB + W)
        m = object_masks(R)
        cc = XS + HB
        seg = (cc >= lo) & (cc < hi)
        px = colorize(R, m) | loss
        blank = (hb & (XS < 8)) | vpx
        px = jnp.where(blank, 0, px)
        row = jnp.where(seg & vis, px, row)
        coll = coll | (jnp.any(pair_hits(m) & seg[:, None], axis=0) & vis)
        j = jnp.minimum(i, PW_CAP - 1)
        has = i < n
        reg, val, act = pregs[j], pvals[j], acts[j]
        R2 = apply_write(R, reg, val, act, vis)
        R = jax.tree_util.tree_map(lambda a, b: jnp.where(has, a, b), R2, R)
        vpx = jnp.where(has & (reg == W_VBLANK), (val & 2) != 0, vpx)
        return i + 1, jnp.maximum(lo, hi), R, vpx, row, coll

    init = (jnp.int32(0), jnp.int32(HB), R0, S.vblank_d1_carry,
            jnp.zeros(W, jnp.int32), jnp.zeros(len(PAIRS), bool))
    _, _, R, _, row, coll = jax.lax.while_loop(cond, body, init)

    line = _i(S.scanline)
    wrote = line >= _i(S.y_start_row)
    new_row = jnp.where(vis, row, 0).astype(jnp.uint8)
    collisions = (_i(S.collisions) | pairs_to_bytes(coll)).astype(jnp.uint8)
    mn = _i(S.hmove_motion_next)
    m0_x = jnp.mod(_i(R["m0_x"]) - mn[2], W)
    cnt = (_i(S.cosmic_counter) + 1) & 3
    ca = S.cosmic_ark
    m0_x = jnp.where(ca, jnp.mod(m0_x - COSMIC_T[cnt], W), m0_x)
    regs = R["regs"]
    return dict(
        collisions=collisions,
        regs=regs.astype(jnp.uint8),
        p0_x=jnp.mod(_i(R["p0_x"]) - mn[0], W),
        p1_x=jnp.mod(_i(R["p1_x"]) - mn[1], W),
        m0_x=m0_x,
        m1_x=jnp.mod(_i(R["m1_x"]) - mn[3], W),
        bl_x=jnp.mod(_i(R["bl_x"]) - mn[4], W),
        hmove_motion_next=jnp.zeros_like(S.hmove_motion_next),
        cosmic_counter=jnp.where(ca, cnt, _i(S.cosmic_counter)),
        cosmic_line=jnp.where(ca, cnt, _i(S.cosmic_line)),
        grp0_old=_i(R["grp0_old"]), grp1_old=_i(R["grp1_old"]),
        enabl_old=_i(R["enabl_old"]),
        p0_skip=jnp.zeros_like(S.p0_skip),
        p1_skip=jnp.zeros_like(S.p1_skip),
        pf_reflect=R["pf_reflect"],
        vblank_d1_carry=(regs[W_VBLANK] & 2) != 0,
        hmove_blank=jnp.where(wrote, False, S.hmove_blank) | S.hmove_blank_next,
        hmove_blank_next=jnp.zeros_like(S.hmove_blank_next),
        pw_n=jnp.zeros_like(S.pw_n),
    ), new_row, line, wrote


def catch_up_table(S) -> jnp.ndarray:
    """int32[160, 8]: collision bits OR'd over pixels [0..x] for the CURRENT
    state without the queued writes — `_tia_catch_up_collisions` prefix."""
    m = object_masks(render_view(S))
    cum = jax.lax.cummax(pair_hits(m).astype(jnp.int32), axis=0)
    return (cum[:, :, None] * PAIR_M).sum(axis=1)


# ------------------------------------------------------------ TIA writes -- #

def tia_write_render_fields(S, reg, v8, beam_cc, beam_sc, enable):
    """Render-side effects of `tia_poke` (the register file, the deferred-write
    queue, positions, HMOVE, shadows, Cosmic Ark, ...). `v8` already has the
    COLU D0 mask. Returns a dict of fields; everything is gated by `enable`."""
    regs = _i(S.regs)
    vis = beam_cc >= HB
    defer = enable & vis & DEFER_T[reg]
    is_resp = (reg == W_RESP0) | (reg == W_RESP1)
    resp_vis = enable & vis & is_resp
    imm = enable & ~defer & ~resp_vis
    lsf_clock = _i(S.lines_since_frame) * 228 + beam_cc       # frame-relative clock

    # --- queue entry (deferred register / visible RESP / visible VBLANK echo)
    d = DELAY_T[reg]
    d = jnp.where(d == -1, PFDYN_T[(beam_cc // 3) & 3], d)
    p1 = reg == W_RESP1
    mode_p = jnp.where(p1, regs[W_NUSIZ1], regs[W_NUSIZ0]) & 7
    oldx = jnp.where(p1, _i(S.p1_x), _i(S.p0_x))
    newx = jnp.mod(beam_cc - HB + 5, W)
    when = RESET_WHEN_T[mode_p, oldx, newx]
    vb_echo = imm & (reg == W_VBLANK) & vis
    app = defer | resp_vis | vb_echo
    e_act = jnp.where(resp_vis, beam_cc + jnp.where(when == 1, 11, 0),
                      jnp.where(vb_echo, beam_cc + 1, beam_cc + d))
    e_reg = jnp.where(resp_vis, jnp.where(p1, PEND_RESP1, PEND_RESP0), reg)
    e_val = jnp.where(resp_vis, newx, v8)
    n = _i(S.pw_n)
    slot = jnp.minimum(n, PW_CAP - 1)
    put = app & (n < PW_CAP)
    pw_act = S.pw_act.at[slot].set(jnp.where(put, e_act, S.pw_act[slot]))
    pw_reg = S.pw_reg.at[slot].set(jnp.where(put, e_reg, S.pw_reg[slot]))
    pw_val = S.pw_val.at[slot].set(jnp.where(put, e_val, S.pw_val[slot]))
    pw_n = n + put.astype(jnp.int32)
    pw_over = S.pw_overflow | (app & (n >= PW_CAP))

    # --- immediate register store + side effects
    nregs = regs.at[reg].set(jnp.where(imm, v8, regs[reg]))
    hmclr = imm & (reg == W_HMCLR)
    for r in (W_HMP0, W_HMP1, W_HMM0, W_HMM1, W_HMBL):
        nregs = nregs.at[r].set(jnp.where(hmclr, 0, nregs[r]))

    p0_x, p1_x = _i(S.p0_x), _i(S.p1_x)
    m0_x, m1_x, bl_x = _i(S.m0_x), _i(S.m1_x), _i(S.bl_x)
    p0_skip, p1_skip = S.p0_skip, S.p1_skip

    # RESMP 1->0 release: immediately (HBLANK store or visible deferred store)
    def middle(nus):
        lo3 = nus & 7
        return jnp.where(lo3 == 5, 8, jnp.where(lo3 == 7, 16, 4))
    rel = enable & ((regs[reg] & 2) != 0) & ((v8 & 2) == 0)
    m0_x = jnp.where(rel & (reg == W_RESMP0), jnp.mod(p0_x + middle(regs[W_NUSIZ0]), W), m0_x)
    m1_x = jnp.where(rel & (reg == W_RESMP1), jnp.mod(p1_x + middle(regs[W_NUSIZ1]), W), m1_x)

    # HBLANK RESP0/RESP1 (newx = 3, skip-first from reset-when)
    r0 = imm & (reg == W_RESP0)
    r1 = imm & (reg == W_RESP1)
    p0_skip = jnp.where(r0, RESET_WHEN_T[regs[W_NUSIZ0] & 7, p0_x, 3] != -1, p0_skip)
    p1_skip = jnp.where(r1, RESET_WHEN_T[regs[W_NUSIZ1] & 7, p1_x, 3] != -1, p1_skip)
    p0_x = jnp.where(r0, 3, p0_x)
    p1_x = jnp.where(r1, 3, p1_x)

    # RESM0 / RESM1 / RESBL with xitari's HMOVE-relative hacks
    mb = jnp.where(vis, jnp.mod(beam_cc - HB + 4, W), 2)
    chm = lsf_clock - _i(S.last_hmove_clock)
    m0_x = jnp.where(imm & (reg == W_RESM0),
                     jnp.where((chm == 60) & (beam_cc == 69), 8, mb), m0_x)
    m1_x = jnp.where(imm & (reg == W_RESM1),
                     jnp.where((chm == 9) & (beam_cc == 18), 3, mb), m1_x)
    blv = jnp.select([(chm == 54) & ((beam_cc == 60) | (beam_cc == 69)),
                      (chm == 9) & (beam_cc == 18),
                      (chm == 21) & (beam_cc == 30),
                      (chm == 18) & (beam_cc == 27)], [10, 3, 6, 5], mb)
    bl_x = jnp.where(imm & (reg == W_RESBL), blv, bl_x)

    # HMM0 7->6 exactly 63 clocks after the last HMOVE arms the Cosmic Ark bug
    arm = (imm & (reg == W_HMM0) & (((regs[W_HMM0] >> 4) & 15) == 7)
           & (((v8 >> 4) & 15) == 6) & (lsf_clock == _i(S.last_hmove_clock) + 63))
    cosmic_ark = jnp.where(arm, True, S.cosmic_ark)
    cosmic_counter = jnp.where(arm, 0, _i(S.cosmic_counter))
    cosmic_line = jnp.where(arm, -1, _i(S.cosmic_line))

    # HMOVE
    hm = imm & (reg == W_HMOVE)
    sc7 = beam_sc & 0x7F
    blank = S.allow_hmove_blanks & HMB_T[sc7]
    mrow = MOTION_T[sc7]
    dl = jnp.stack([mrow[(nregs[r] >> 4) & 15] for r in (W_HMP0, W_HMP1, W_HMM0, W_HMM1, W_HMBL)])
    late = beam_sc >= 76
    now = hm & ~late
    nxt = hm & late
    p0_x = jnp.where(now, jnp.mod(p0_x - dl[0], W), p0_x)
    p1_x = jnp.where(now, jnp.mod(p1_x - dl[1], W), p1_x)
    m0_x = jnp.where(now, jnp.mod(m0_x - dl[2], W), m0_x)
    m1_x = jnp.where(now, jnp.mod(m1_x - dl[3], W), m1_x)
    bl_x = jnp.where(now, jnp.mod(bl_x - dl[4], W), bl_x)
    p0_skip = jnp.where(now, False, p0_skip)
    p1_skip = jnp.where(now, False, p1_skip)
    hmove_blank = jnp.where(now, blank, S.hmove_blank)
    hmove_blank_next = jnp.where(nxt, blank, S.hmove_blank_next)
    hmove_motion_next = jnp.where(nxt, dl, _i(S.hmove_motion_next))
    last_hmove_clock = jnp.where(hm, lsf_clock, _i(S.last_hmove_clock))
    cosmic_ark = jnp.where(hm, False, cosmic_ark)
    cosmic_line = jnp.where(hm, -1, cosmic_line)

    # GRP0 / GRP1 written in HBLANK: VDEL shadow latches (old register values)
    g0 = imm & (reg == W_GRP0)
    g1 = imm & (reg == W_GRP1)
    idx = jnp.arange(PW_CAP, dtype=jnp.int32)
    match = (idx < n) & (_i(S.pw_reg) == W_ENABL) & (_i(S.pw_act) <= beam_cc)
    last = jnp.max(jnp.where(match, idx, -1))
    eff_enabl = jnp.where(last >= 0, _i(S.pw_val)[jnp.maximum(last, 0)], regs[W_ENABL])
    grp1_old = jnp.where(g0, regs[W_GRP1], _i(S.grp1_old))
    grp0_old = jnp.where(g1, regs[W_GRP0], _i(S.grp0_old))
    enabl_old = jnp.where(g1, eff_enabl, _i(S.enabl_old))

    # VBLANK written in HBLANK sets the visible-start carry directly
    vbh = imm & (reg == W_VBLANK) & ~vis
    vblank_d1_carry = jnp.where(vbh, (v8 & 2) != 0, S.vblank_d1_carry)

    return dict(
        regs=nregs.astype(jnp.uint8),
        pw_act=pw_act, pw_reg=pw_reg, pw_val=pw_val, pw_n=pw_n, pw_overflow=pw_over,
        p0_x=p0_x, p1_x=p1_x, m0_x=m0_x, m1_x=m1_x, bl_x=bl_x,
        p0_skip=p0_skip, p1_skip=p1_skip,
        grp0_old=grp0_old, grp1_old=grp1_old, enabl_old=enabl_old,
        hmove_blank=hmove_blank, hmove_blank_next=hmove_blank_next,
        hmove_motion_next=hmove_motion_next, last_hmove_clock=last_hmove_clock,
        cosmic_ark=cosmic_ark, cosmic_counter=cosmic_counter, cosmic_line=cosmic_line,
        vblank_d1_carry=vblank_d1_carry,
    )
