"""Exact difference propagation along the executed path (todo.md section 5).

For a unit step of a cause, carry the exact integer state of a perturbed machine
("lane") along the recorded instruction stream instead of a tangent: every
instruction is evaluated with the hard rule on the lane's own registers and RAM,
while the control path (PC, opcode, operand bytes, cartridge bank, stack pointer,
I/O read values) is held to the recording ("path-locked"). The interior term is
then Delta[h, o] = lane RAM - base RAM after frame h, exact through carries,
borrows, BCD, shifts and masks, for which the soft step has no value gradient.

Lane 0 is the unperturbed base; it must reproduce the recording (checked by the
caller against the recorded RAM and registers). Lanes start from ram0 + ram_delta
and may clear SWCHA bits on every read (the joystick as a cause).

Decisions use the codes of `soft_boundary` (kind << 16 | value), now from the lane's
exact state:
  1  branch flip         the lane takes the other branch; value = the lane's P
  2  control-flow move   JMP (ind), RTS, RTI land elsewhere; value = the lane's PC
  3  moved address via X store / RMW, or a read that changes region; value = X'
  4  moved address via Y the same with Y; value = Y'
  5  unsupported         a move that is not an index override, or TXS of a lane X
Reads at a moved address in the same region (RAM -> RAM, ROM -> ROM) are not
decisions: the lane reads its own address exactly. Stores and RMWs are written at
the recorded address (path-locked); the moved store is the flip run's part.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.diff.soft_boundary import K_BRANCH, K_PC, K_UNSUP, K_X, K_Y
from jaxtari.fast.cpu import (C_BRANCH, C_BRK, C_IMPLIED, C_JMP, C_JSR, C_PULL, C_PUSH, C_READ,
                              C_RMW, C_RTI, C_RTS, C_STORE, C_STUB, CLS_T, FLAG_B, FLAG_I,
                              FLAG_U, LEN_T, RK_ABS, RK_ABSX, RK_ABSY, RK_IMM, RK_IND, RK_INDX,
                              RK_INDY, RK_ZP, RK_ZPX, RK_ZPY, RK_T, SUB_T, adc, bit_flags,
                              compare, sbc, set_zn, shift_ops)

_K_2K, _K_4K, _K_E0, _K_FE = 0, 1, 8, 9
_K_SC = (5, 6, 7)
_BR_FLAG = jnp.array([0x80, 0x40, 0x01, 0x02], jnp.int32)       # N V C Z
_FLAG_OF = jnp.array([0x01, 0x01, 0x04, 0x04, 0x40, 0x08, 0x08], jnp.int32)
CLS_NP, SUB_NP, RK_NP, LEN_NP = (np.asarray(t) for t in (CLS_T, SUB_T, RK_T, LEN_T))


def rom_index(kind, bank, slices, a_full):
    """Integer twin of `soft_step._ctx_rom_index` (works on numpy and jnp arrays):
    the ROM offset of a cartridge address, -1 for a Superchip RAM read window."""
    xp = jnp if isinstance(a_full, jax.Array) else np
    a = a_full & 0x1FFF
    slot = xp.clip((a - 0x1000) >> 10, 0, 3)
    sl = xp.where(slot < 3, xp.take_along_axis(slices, xp.minimum(slot, 2)[..., None], -1)[..., 0]
                  if slices.ndim > 1 else slices[xp.minimum(slot, 2)], 7)
    idx = xp.where(kind == _K_2K, a & 0x07FF,
          xp.where(kind == _K_4K, a & 0x0FFF,
          xp.where(kind == _K_E0, sl * 0x400 + (a & 0x03FF),
          xp.where(kind == _K_FE, (a_full & 0x0FFF) + xp.where((a_full & 0x2000) == 0, 0x1000, 0),
                   bank * 0x1000 + (a & 0x0FFF)))))
    sc = ((kind == _K_SC[0]) | (kind == _K_SC[1]) | (kind == _K_SC[2])) & ((a & 0x1F80) == 0x1080)
    return xp.where(sc, -1, idx)


def _is_ram(a):
    return ((a & 0x1000) == 0) & ((a & 0x80) != 0) & ((a & 0x200) == 0)


def _region(a_full, kind):
    """0 RIOT RAM, 1 ROM, 2 cartridge hotspot page, 3 Superchip window, 4 TIA / RIOT I/O
    (as `soft_boundary._region`)."""
    a = a_full & 0x1FFF
    cart = (a & 0x1000) != 0
    is_sc = (kind == _K_SC[0]) | (kind == _K_SC[1]) | (kind == _K_SC[2])
    sc = is_sc & ((a & 0x1F00) == 0x1000)
    hot = (a & 0x0FE0) == 0x0FE0
    return jnp.where(cart, jnp.where(sc, 3, jnp.where(hot, 2, 1)), jnp.where(_is_ram(a), 0, 4))


def _make_segment(rom: np.ndarray):
    rom_j = jnp.asarray(np.asarray(rom).astype(np.int32))
    nrom = rom_j.shape[0]

    def body(carry, x):
        A, X, Y, P, ram, joy = carry
        L = A.shape[0]
        lanes = jnp.arange(L)
        op, b1, b2, pc, sp = x["op"], x["b1"], x["b2"], x["pc"], x["sp"]
        cls = jnp.where(x["valid"], CLS_T[op], C_STUB)
        sub, rk, ln = SUB_T[op], RK_T[op], LEN_T[op]
        kind, bank, slices = x["kind"], x["bank"], x["slices"]

        def read(addr):
            """Per-lane bus read of int32[L] addresses (RAM of the lane, ROM, logged I/O)."""
            a = addr & 0x1FFF
            ridx = rom_index(kind, bank, slices, addr)
            romv = rom_j[jnp.clip(ridx, 0, nrom - 1)]
            ramv = ram[lanes, a & 0x7F]
            m = (x["io_valid"][None, :] != 0) & (x["io_addr"][None, :] == a[:, None])
            iov = jnp.where(jnp.any(m, 1), x["io_val"][jnp.argmax(m, 1)], 0)
            swcha = (a & 0x1287) == 0x280
            iov = jnp.where(swcha, iov & (~joy & 0xFF), iov)
            cart = (a & 0x1000) != 0
            return jnp.where(cart, jnp.where(ridx < 0, iov, romv), jnp.where(_is_ram(a), ramv, iov))

        def write(ram, addr, v):
            """Store v[L] at the recorded address addr (scalar), RAM only."""
            a = addr & 0x1FFF
            return jnp.where(_is_ram(a), ram.at[lanes, a & 0x7F].set(v & 0xFF), ram)

        # ---- effective address per lane ----
        X_, Y_ = X, Y
        zero = jnp.zeros_like(A)
        abs_ = b1 | (b2 << 8)
        p_lo = read(jnp.where(rk == RK_INDX, (b1 + X) & 0xFF, b1 + zero))
        p_hi = read(jnp.where(rk == RK_INDX, (b1 + X + 1) & 0xFF, zero + ((b1 + 1) & 0xFF)))
        eff = jnp.select(
            [rk == RK_ZP, rk == RK_ZPX, rk == RK_ZPY, rk == RK_ABS, rk == RK_ABSX, rk == RK_ABSY,
             rk == RK_INDX, rk == RK_INDY],
            [b1 + zero, (b1 + X) & 0xFF, (b1 + Y) & 0xFF, abs_ + zero, (abs_ + X) & 0xFFFF,
             (abs_ + Y) & 0xFFFF, p_lo | (p_hi << 8), ((p_lo | (p_hi << 8)) + Y) & 0xFFFF],
            zero)
        eb = eff[0]
        r_h, r_p = _region(eb, kind), _region(eff, kind)
        moved = eff != eb
        same = (r_p == r_h) & (r_h <= 1)
        # the value a reading instruction sees: imm, the lane's own address, or the base one
        v_read = jnp.where(rk == RK_IMM, b1 + zero, read(jnp.where(same, eff, eb)))
        v_base_addr = read(eb + zero)

        # ---- moved-address decision codes (soft_boundary._decision) ----
        is_w = (cls == C_STORE) | (cls == C_RMW)
        mem_dec = moved & (is_w | (r_h != r_p) | (r_h >= 2))
        delta = jnp.where((rk == RK_ZPX) | (rk == RK_ZPY), (eff - eb) & 0xFF, eff - eb)
        delta = jnp.where(delta > 0x7FFF, delta - 0x10000, delta)
        x0, y0 = X[0], Y[0]
        use_x = (rk == RK_ZPX) | (rk == RK_ABSX) | (rk == RK_INDX)
        x_alt = jnp.where(rk == RK_ZPX, (x0 + delta) & 0xFF, jnp.where(rk == RK_INDX, X, x0 + delta))
        y_alt = jnp.where(rk == RK_ZPY, (y0 + delta) & 0xFF, y0 + delta)
        x_ok = jnp.where(rk == RK_INDX, X != x0, (x_alt >= 0) & (x_alt <= 255))
        # (zp),Y: a moved pointer is not a Y override
        ptr_same = (rk != RK_INDY) | ((p_lo == p_lo[0]) & (p_hi == p_hi[0]))
        y_ok = (y_alt >= 0) & (y_alt <= 255) & ptr_same
        mem_code = jnp.where(use_x, jnp.where(x_ok, (K_X << 16) | (x_alt & 0xFFFF), (K_UNSUP << 16) | (eff & 0xFFFF)),
                             jnp.where(y_ok, (K_Y << 16) | (y_alt & 0xFFFF), (K_UNSUP << 16) | (eff & 0xFFFF)))
        code_mem = jnp.where(mem_dec, mem_code, 0)

        def h_stub(c):
            return c, zero

        def h_read(c):
            A, X, Y, P, ram = c
            v, s = v_read, sub
            a_adc, p_adc = adc(P, A, v)
            a_sbc, p_sbc = sbc(P, A, v)
            nA = jnp.select([(s == 0) | (s == 3), s == 4, s == 5, s == 6, s == 7, s == 8],
                            [v, A & v, A | v, A ^ v, a_adc, a_sbc], A)
            nX = jnp.where((s == 1) | (s == 3), v, X)
            nY = jnp.where(s == 2, v, Y)
            nP = jnp.select(
                [s <= 3, s == 4, s == 5, s == 6, s == 7, s == 8, s == 9, s == 10, s == 11, s == 12],
                [set_zn(P, v), set_zn(P, A & v), set_zn(P, A | v), set_zn(P, A ^ v), p_adc, p_sbc,
                 compare(P, A, v), compare(P, X, v), compare(P, Y, v), bit_flags(P, A, v)], P)
            return (nA, nX, nY, nP, ram), code_mem

        def h_store(c):
            A, X, Y, P, ram = c
            v = jnp.select([sub == 0, sub == 1, sub == 2], [A, X, Y], A & X)
            return (A, X, Y, P, write(ram, eb, v)), code_mem

        def h_rmw(c):
            A, X, Y, P, ram = c
            v = v_base_addr
            sv, sp_ = shift_ops(P, v, jnp.minimum(sub, 3))
            incdec = jnp.where(sub == 4, v + 1, v - 1) & 0xFF
            nv = jnp.where(sub <= 3, sv, incdec)
            nP = jnp.where(sub <= 3, sp_, set_zn(P, incdec))
            return (A, X, Y, nP, write(ram, eb, nv)), code_mem

        def h_implied(c):
            A, X, Y, P, ram = c
            s = sub
            fl = _FLAG_OF[jnp.clip(s - 6, 0, 6)]
            is_set = (s == 7) | (s == 9) | (s == 12)
            p_flag = (jnp.where(is_set, P | fl, P & (~fl & 0xFF)) | FLAG_U) & 0xFF
            inx, iny, dex, dey = (X + 1) & 0xFF, (Y + 1) & 0xFF, (X - 1) & 0xFF, (Y - 1) & 0xFF
            sh_v, sh_p = shift_ops(P, A, jnp.clip(s - 18, 0, 3))
            is_flag = (s >= 6) & (s <= 12)
            SPv = sp + zero
            nA = jnp.select([s == 2, s == 3, s >= 18], [X, Y, sh_v], A)
            nX = jnp.select([s == 0, s == 4, s == 14, s == 16], [A, SPv, inx, dex], X)
            nY = jnp.select([s == 1, s == 15, s == 17], [A, iny, dey], Y)
            nP = jnp.select(
                [s == 0, s == 1, s == 2, s == 3, s == 4, s == 5, is_flag, s == 13,
                 s == 14, s == 15, s == 16, s == 17],
                [set_zn(P, A), set_zn(P, A), set_zn(P, X), set_zn(P, Y), set_zn(P, SPv),
                 P | FLAG_U, p_flag, P, set_zn(P, inx), set_zn(P, iny), set_zn(P, dex),
                 set_zn(P, dey)], sh_p)
            code = jnp.where((s == 5) & (X != X[0]), (K_UNSUP << 16) | (X & 0xFF), 0)  # TXS
            return (nA, nX, nY, nP, ram), code

        def h_branch(c):
            A, X, Y, P, ram = c
            take = ((P & _BR_FLAG[(op >> 6) & 3]) != 0) == (((op >> 5) & 1) == 1)
            code = jnp.where(take != take[0], (K_BRANCH << 16) | (P & 0xFF), 0)
            return c, code

        def h_jmp(c):
            A, X, Y, P, ram = c
            lo = read(abs_ + zero)
            hi = read(zero + ((abs_ & 0xFF00) | ((abs_ + 1) & 0xFF)))
            tgt = lo | (hi << 8)
            code = jnp.where((rk == RK_IND) & (tgt != tgt[0]), (K_PC << 16) | tgt, 0)
            return c, code

        def h_jsr(c):
            A, X, Y, P, ram = c
            ret = (pc + 2) & 0xFFFF
            ram = write(ram, 0x100 + sp, ((ret >> 8) & 0xFF) + zero)
            ram = write(ram, 0x100 + ((sp - 1) & 0xFF), (ret & 0xFF) + zero)
            return (A, X, Y, P, ram), zero

        def _pop(k):
            return read(0x100 + ((sp + k) & 0xFF) + zero)

        def h_rts(c):
            tgt = ((_pop(1) | (_pop(2) << 8)) + 1) & 0xFFFF
            return c, jnp.where(tgt != tgt[0], (K_PC << 16) | tgt, 0)

        def h_push(c):
            A, X, Y, P, ram = c
            v = jnp.where(sub == 0, A, P | FLAG_B | FLAG_U)
            return (A, X, Y, P, write(ram, 0x100 + sp, v)), zero

        def h_pull(c):
            A, X, Y, P, ram = c
            v = _pop(1)
            nA = jnp.where(sub == 0, v, A)
            nP = jnp.where(sub == 0, set_zn(P, v), v | FLAG_U | FLAG_B)
            return (nA, X, Y, nP, ram), zero

        def h_brk(c):
            A, X, Y, P, ram = c
            ret = (pc + 2) & 0xFFFF
            ram = write(ram, 0x100 + sp, ((ret >> 8) & 0xFF) + zero)
            ram = write(ram, 0x100 + ((sp - 1) & 0xFF), (ret & 0xFF) + zero)
            ram = write(ram, 0x100 + ((sp - 2) & 0xFF), P | FLAG_B | FLAG_U)
            return (A, X, Y, (P | FLAG_I | FLAG_U) & 0xFF, ram), zero

        def h_rti(c):
            A, X, Y, P, ram = c
            nP = (_pop(1) | FLAG_U | FLAG_B) & 0xFF
            tgt = _pop(2) | (_pop(3) << 8)
            return (A, X, Y, nP, ram), jnp.where(tgt != tgt[0], (K_PC << 16) | tgt, 0)

        handlers = [h_stub, h_read, h_store, h_rmw, h_implied, h_branch, h_jmp, h_jsr, h_rts,
                    h_push, h_pull, h_brk, h_rti]
        (A, X, Y, P, ram), code = jax.lax.switch(cls, handlers, (A, X, Y, P, ram))
        code = jnp.where(x["valid"], code, 0)
        return (A, X, Y, P, ram, joy), code.astype(jnp.int32)

    @jax.jit
    def segment(carry, xs):
        return jax.lax.scan(body, carry, xs)

    return segment


def _instr_inputs(rec, n):
    """Per-instruction path data from a recording (dict of numpy arrays, see shadow_pass)."""
    pc = np.concatenate([[int(rec["init_PC"])], np.asarray(rec["PC"][:n - 1], np.int64)]).astype(np.int64)
    sp = np.concatenate([[int(rec["init_SP"])], np.asarray(rec["SP"][:n - 1], np.int64)]).astype(np.int64)
    kind = np.asarray(rec["kind"][:n], np.int64)
    bank = np.asarray(rec["bank"][:n], np.int64)
    slices = np.asarray(rec["slices"][:n], np.int64)
    rom = np.asarray(rec["rom"]).astype(np.int64)
    ram_before = np.concatenate([np.asarray(rec["ram0"])[None], np.asarray(rec["ram"][:n - 1])]).astype(np.int64)

    def fetch(addr):
        a = addr & 0x1FFF
        idx = rom_index(kind, bank, slices, addr)
        from_rom = rom[np.clip(idx, 0, len(rom) - 1)]
        from_ram = ram_before[np.arange(n), a & 0x7F]          # code running from RAM
        return np.where((a & 0x1000) != 0, from_rom, from_ram)
    op = fetch(pc)
    return dict(op=op, b1=fetch((pc + 1) & 0xFFFF), b2=fetch((pc + 2) & 0xFFFF), pc=pc, sp=sp,
                kind=kind, bank=bank, slices=slices,
                io_addr=np.asarray(rec["io_addr"][:n], np.int64) & 0x1FFF,
                io_val=np.asarray(rec["io_val"][:n], np.int64),
                io_valid=np.asarray(rec["io_valid"][:n], np.int64))


def shadow_pass(rec, frame_end, ram_delta, joy_clear=None):
    """Path-locked exact replay of a recording for U perturbed lanes.

    `rec`: dict-like of numpy arrays with init_{A,X,Y,SP,PC,P}, ram0, rom and per
    instruction kind, bank, slices, io_addr, io_val, io_valid, A, X, Y, SP, PC, P (after
    the instruction) and ram (after), as written by record_scene.py.
    `frame_end[h]`: instruction count after frame h. `ram_delta[U, 128]`: the lane's
    change of the start RAM (mod 256). `joy_clear[U]`: SWCHA bits the lane clears on
    every read (0 = none).

    Returns dict: D[h, o, u] (int16, signed lane - base RAM after frame h), code[n, U]
    as a sparse triple (i, u, code) of the non-zero decision codes, opcode[n], and the
    base lane's RAM and registers after each frame (for the forward check)."""
    fe = np.asarray(frame_end, np.int64)
    n, H = int(fe[-1]), len(fe)
    U = len(ram_delta)
    joy_clear = np.zeros(U, np.int64) if joy_clear is None else np.asarray(joy_clear, np.int64)
    xin = _instr_inputs(rec, n)
    starts = np.concatenate([[0], fe[:-1]])
    S = int((fe - starts).max())
    segment = _make_segment(rec["rom"])

    ram0 = np.asarray(rec["ram0"], np.int64)
    lane_ram = np.concatenate([ram0[None], (ram0[None] + np.asarray(ram_delta, np.int64)) % 256])
    L = U + 1

    def regs(k):
        return jnp.full((L,), int(rec[f"init_{k}"]), jnp.int32)
    carry = (regs("A"), regs("X"), regs("Y"), regs("P"), jnp.asarray(lane_ram, jnp.int32),
             jnp.asarray(np.concatenate([[0], joy_clear]), jnp.int32))
    D = np.zeros((H, 128, U), np.int16)
    base_ram = np.zeros((H, 128), np.uint8)
    base_regs = np.zeros((H, 4), np.int64)
    trip = []
    for h in range(H):
        s, e = int(starts[h]), int(fe[h])
        pad = S - (e - s)
        xs = {k: np.concatenate([v[s:e], np.repeat(v[e - 1:e], pad, 0)]) for k, v in xin.items()}
        xs["valid"] = np.concatenate([np.ones(e - s, bool), np.zeros(pad, bool)])
        xs = {k: jnp.asarray(v, jnp.bool_ if v.dtype == bool else jnp.int32) for k, v in xs.items()}
        carry, code = segment(carry, xs)
        code = np.asarray(code)[: e - s, 1:]
        ii, uu = np.nonzero(code)
        trip.append(np.stack([ii + s, uu, code[ii, uu]], 1))
        ram = np.asarray(carry[4])
        D[h] = (((ram[1:] - ram[0][None]) + 128) % 256 - 128).T
        base_ram[h] = ram[0]
        base_regs[h] = [int(carry[k][0]) for k in range(4)]
    return dict(D=D, dec=np.concatenate(trip).astype(np.int64), opcode=xin["op"],
                base_ram=base_ram, base_regs=base_regs)
