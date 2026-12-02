"""FASTHARD CPU — traceable port of `jaxtari/cpu/{m6502,addressing,alu}.py`.

The opcode set, addressing modes and base cycles are read from the eager
modules (`OPCODES`, `ADDRESSING_MODE_TABLE`, `CYCLE_TABLE`), so FASTHARD
implements exactly the opcodes the reference implements; every other opcode is
the reference stub (PC += 1, cycles += base, only the opcode fetch on the bus).

Dispatch is two-level instead of one 256-way switch: a `lax.switch` over the
11 operand-resolve kinds (none / imm / zp / zp,X / zp,Y / abs / abs,X / abs,Y /
(ind) / (zp,X) / (zp),Y), then a `lax.switch` over 13 instruction classes
(read, store, RMW, implied, branch, JMP, JSR, RTS, push, pull, BRK, RTI,
stub) whose handlers select the per-mnemonic result element-wise. Under `jit`
only one branch of each switch runs; under `vmap` a switch with a batched
index evaluates every branch, so 11 + 13 branches cost far less than 256.
The bus-op sequence of every opcode is identical to the eager one (checked by
the per-instruction test against the eager machine).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.cpu.addressing import INSTRUCTION_LENGTH
from jaxtari.cpu.m6502 import OPCODES
from jaxtari.cpu.tables import ADDRESSING_MODE_TABLE, CYCLE_TABLE, ADDR_IMPLIED
from jaxtari.fast.bus import SLOT_NONE, SLOT_READ, SLOT_TICK, SLOT_WRITE, access, peek, poke, tick

FLAG_N, FLAG_V, FLAG_U, FLAG_B = 0x80, 0x40, 0x20, 0x10
FLAG_D, FLAG_I, FLAG_Z, FLAG_C = 0x08, 0x04, 0x02, 0x01

# ---------------------------------------------------------------- tables -- #
(C_STUB, C_READ, C_STORE, C_RMW, C_IMPLIED, C_BRANCH, C_JMP, C_JSR, C_RTS,
 C_PUSH, C_PULL, C_BRK, C_RTI) = range(13)

_READ_SUB = {m: i for i, m in enumerate(
    ("LDA", "LDX", "LDY", "LAX", "AND", "ORA", "EOR", "ADC", "SBC",
     "CMP", "CPX", "CPY", "BIT", "NOP"))}
_STORE_SUB = {"STA": 0, "STX": 1, "STY": 2, "SAX": 3}
_RMW_SUB = {"ASL": 0, "LSR": 1, "ROL": 2, "ROR": 3, "INC": 4, "DEC": 5}
_IMPL_SUB = {m: i for i, m in enumerate(
    ("TAX", "TAY", "TXA", "TYA", "TSX", "TXS",
     "CLC", "SEC", "CLI", "SEI", "CLV", "CLD", "SED", "NOP",
     "INX", "INY", "DEX", "DEY", "ASL", "LSR", "ROL", "ROR"))}
_SIMPLE = {"JMP": C_JMP, "JSR": C_JSR, "RTS": C_RTS, "BRK": C_BRK, "RTI": C_RTI,
           "PHA": C_PUSH, "PHP": C_PUSH, "PLA": C_PULL, "PLP": C_PULL}
_BRANCHES = {"BPL", "BMI", "BVC", "BVS", "BCC", "BCS", "BNE", "BEQ"}

# resolve kinds == the eager ADDR_* codes 1..10 (0 = no resolve)
RK_NONE, RK_IMM, RK_ZP, RK_ZPX, RK_ZPY, RK_ABS, RK_ABSX, RK_ABSY, RK_IND, \
    RK_INDX, RK_INDY = range(11)


def _build_tables():
    mode_t = np.asarray(ADDRESSING_MODE_TABLE).astype(np.int32)
    cyc_t = np.asarray(CYCLE_TABLE).astype(np.int32)
    cls = np.zeros(256, np.int32)
    sub = np.zeros(256, np.int32)
    rk = np.zeros(256, np.int32)
    ln = np.zeros(256, np.int32)
    for op in range(256):
        mode = int(mode_t[op])
        ln[op] = INSTRUCTION_LENGTH[mode]
        m = OPCODES.get(op)
        if m is None:
            cls[op] = C_STUB
            continue
        if m in _BRANCHES:
            cls[op] = C_BRANCH
        elif m in _SIMPLE:
            cls[op] = _SIMPLE[m]
            sub[op] = 1 if m in ("PHP", "PLP") else 0
            if m in ("JMP", "JSR"):
                rk[op] = mode
        elif m in _STORE_SUB:
            cls[op], sub[op], rk[op] = C_STORE, _STORE_SUB[m], mode
        elif m in _RMW_SUB and mode != ADDR_IMPLIED:
            cls[op], sub[op], rk[op] = C_RMW, _RMW_SUB[m], mode
        elif m in _IMPL_SUB and mode == ADDR_IMPLIED:
            cls[op], sub[op] = C_IMPLIED, _IMPL_SUB[m]
        elif m in _READ_SUB:
            cls[op], sub[op], rk[op] = C_READ, _READ_SUB[m], mode
        else:
            raise AssertionError(f"unclassified opcode {op:#04x} {m}")
    return cls, sub, rk, ln, cyc_t


CLS_T, SUB_T, RK_T, LEN_T, CYC_T = (jnp.asarray(t) for t in _build_tables())

# ------------------------------------------------------------------- ALU -- #


def set_zn(p, v):
    v = v & 0xFF
    p = p & (0xFF ^ FLAG_Z ^ FLAG_N)
    p = p | jnp.where(v == 0, FLAG_Z, 0) | (v & 0x80)
    return (p | FLAG_U) & 0xFF


def _flags_czvn(p, c, z, n, v):
    p = p & (0xFF ^ FLAG_C ^ FLAG_Z ^ FLAG_N ^ FLAG_V)
    p = (p | jnp.where(c, FLAG_C, 0) | jnp.where(z, FLAG_Z, 0)
         | jnp.where(n, FLAG_N, 0) | jnp.where(v, FLAG_V, 0))
    return (p | FLAG_U) & 0xFF


def _bcd(b):
    return ((b >> 4) & 0x0F) * 10 + (b & 0x0F)


def _to_bcd(n):
    n = jnp.remainder(n, 100)                    # Python floor-mod, as eager
    return ((n // 10) << 4) | (n % 10)


def _s8(x):
    return jnp.where(x >= 0x80, x - 0x100, x)


def adc(p, a, v):
    c_in = p & FLAG_C
    dec = (p & FLAG_D) != 0
    ss = _s8(a) + _s8(v) + c_in
    su = a + v + c_in
    ab, cb, vb = su & 0xFF, su > 0xFF, (ss > 127) | (ss < -128)
    bs = _bcd(a) + _bcd(v) + c_in
    ad = _to_bcd(bs & 0xFF)
    cd = bs > 99
    vd = (((a ^ ad) & 0x80) != 0) & (((ad ^ v) & 0x80) != 0)
    na = jnp.where(dec, ad, ab)
    return na, _flags_czvn(p, jnp.where(dec, cd, cb), na == 0, (na & 0x80) != 0,
                           jnp.where(dec, vd, vb))


def sbc(p, a, v):
    c_in = p & FLAG_C
    dec = (p & FLAG_D) != 0
    inv = (~v) & 0xFF
    ss = _s8(a) + _s8(inv) + c_in
    su = a + inv + c_in
    ab, cb, vb = su & 0xFF, su > 0xFF, (ss > 127) | (ss < -128)
    diff = _bcd(a) - _bcd(v) - (1 - c_in)
    diff = jnp.where(diff < 0, diff + 100, diff)
    ad = _to_bcd(diff)
    cd = a >= (v + (1 - c_in))
    vd = (((a ^ ad) & 0x80) != 0) & (((ad ^ v) & 0x80) != 0)
    na = jnp.where(dec, ad, ab)
    return na, _flags_czvn(p, jnp.where(dec, cd, cb), na == 0, (na & 0x80) != 0,
                           jnp.where(dec, vd, vb))


def compare(p, r, v):
    d = (r - v) & 0xFF
    p = p & (0xFF ^ FLAG_Z ^ FLAG_N ^ FLAG_C)
    p = p | jnp.where(d == 0, FLAG_Z, 0) | (d & 0x80) | jnp.where(r >= v, FLAG_C, 0)
    return (p | FLAG_U) & 0xFF


def bit_flags(p, a, v):
    p = p & (0xFF ^ FLAG_Z ^ FLAG_N ^ FLAG_V)
    p = p | jnp.where((a & v) == 0, FLAG_Z, 0) | (v & 0x80) | (v & 0x40)
    return (p | FLAG_U) & 0xFF


def shift_ops(p, v, sub):
    """sub 0..3 = ASL, LSR, ROL, ROR -> (result, new_p)."""
    c_in = p & FLAG_C
    res = jnp.select([sub == 0, sub == 1, sub == 2],
                     [(v << 1) & 0xFF, (v >> 1) & 0x7F, ((v << 1) | c_in) & 0xFF],
                     ((v >> 1) | (c_in << 7)) & 0xFF)
    c_out = jnp.where((sub == 0) | (sub == 2), (v >> 7) & 1, v & 1)
    p = p & (0xFF ^ FLAG_C ^ FLAG_Z ^ FLAG_N)
    p = p | c_out | jnp.where(res == 0, FLAG_Z, 0) | (res & 0x80)
    return res, (p | FLAG_U) & 0xFF


# ------------------------------------------------------------- CPU core -- #


def _i(x):
    return x.astype(jnp.int32)


def _regs(S):
    return _i(S.A), _i(S.X), _i(S.Y), _i(S.SP), _i(S.P)


def _set(S, **kw):
    out = {}
    for k, v in kw.items():
        out[k] = (v & 0xFF).astype(jnp.uint8)
    return S._replace(**out)


def _select_state(c, a, b):
    return jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)


def make_cpu_switch(mapper):
    """Stage 1-3 CPU (two `lax.switch`es; kept for comparison, see `make_cpu`).
    Return `exec_instruction(S) -> (S, delta_cycles)` for a static cartridge
    (`mapper` = `fast.cart.make_mapper(rom, kind)`).
    `delta_cycles` is base + extra (page-cross / branch); `S.PC`, registers,
    RAM and `S.cycles` are updated; the TIA/RIOT post-step is NOT applied.
    `exec_instruction(S, cx)` also takes the collision catch-up context
    `cx = (table, ready)` used by every read (stage 3; None = no catch-up)."""
    ctx = {"cx": None}          # set per trace by exec_instruction

    def pk(S, addr):
        return peek(S, addr, mapper, ctx["cx"])

    def pke(S, addr, v):
        return poke(S, addr, v, mapper)

    def pk16(S, addr):
        lo, S = pk(S, addr)
        hi, S = pk(S, addr + 1)
        return lo | (hi << 8), S

    def pk_if(S, addr, cond):
        _, S2 = pk(S, addr)
        return _select_state(cond, S2, S)

    def push8(S, sp, v):
        S = pke(S, 0x0100 + (sp & 0xFF), v)
        return S, (sp - 1) & 0xFF

    def pop8(S, sp):
        sp = (sp + 1) & 0xFF
        v, S = pk(S, 0x0100 + sp)
        return v, sp, S

    F = jnp.bool_(False)

    # ---- resolvers: (S, pc) -> (S, addr, crossed) ----
    def r_none(S, pc):
        return S, jnp.int32(0), F

    def r_imm(S, pc):
        return S, (pc + 1) & 0xFFFF, F

    def r_zp(S, pc):
        o, S = pk(S, pc + 1)
        return S, o, F

    def r_zpx(S, pc):
        o, S = pk(S, pc + 1)
        S = tick(S)
        return S, (o + _i(S.X)) & 0xFF, F

    def r_zpy(S, pc):
        o, S = pk(S, pc + 1)
        S = tick(S)
        return S, (o + _i(S.Y)) & 0xFF, F

    def r_abs(S, pc):
        a, S = pk16(S, pc + 1)
        return S, a, F

    def _indexed(S, base, idx):
        eff = (base + idx) & 0xFFFF
        crossed = (base & 0xFF00) != (eff & 0xFF00)
        S = pk_if(S, (base & 0xFF00) | (eff & 0xFF), crossed)
        return S, eff, crossed

    def r_absx(S, pc):
        b, S = pk16(S, pc + 1)
        return _indexed(S, b, _i(S.X))

    def r_absy(S, pc):
        b, S = pk16(S, pc + 1)
        return _indexed(S, b, _i(S.Y))

    def r_ind(S, pc):
        ptr, S = pk16(S, pc + 1)
        lo, S = pk(S, ptr)
        hi, S = pk(S, (ptr & 0xFF00) | ((ptr + 1) & 0xFF))
        return S, lo | (hi << 8), F

    def r_indx(S, pc):
        o, S = pk(S, pc + 1)
        _, S = pk(S, o)                                  # cycle-3 dummy read
        zp = (o + _i(S.X)) & 0xFF
        lo, S = pk(S, zp)
        hi, S = pk(S, (zp + 1) & 0xFF)
        return S, lo | (hi << 8), F

    def r_indy(S, pc):
        zp, S = pk(S, pc + 1)
        lo, S = pk(S, zp)
        hi, S = pk(S, (zp + 1) & 0xFF)
        return _indexed(S, lo | (hi << 8), _i(S.Y))

    resolvers = [r_none, r_imm, r_zp, r_zpx, r_zpy, r_abs, r_absx, r_absy,
                 r_ind, r_indx, r_indy]

    # ---- class handlers: (S, op, sub, rk, addr, crossed, pc, ln) -> (S, new_pc, extra) ----
    def h_stub(S, op, sub, rk, addr, crossed, pc, ln):
        return S, (pc + 1) & 0xFFFF, jnp.int32(0)

    def h_read(S, op, sub, rk, addr, crossed, pc, ln):
        v, S = pk(S, addr)
        A, X, Y, SP, P = _regs(S)
        zn = set_zn(P, v)
        a_and, a_or, a_eor = A & v, A | v, A ^ v
        a_adc, p_adc = adc(P, A, v)
        a_sbc, p_sbc = sbc(P, A, v)
        s = sub
        nA = jnp.select([(s == 0) | (s == 3), s == 4, s == 5, s == 6, s == 7, s == 8],
                        [v, a_and, a_or, a_eor, a_adc, a_sbc], A)
        nX = jnp.where((s == 1) | (s == 3), v, X)
        nY = jnp.where(s == 2, v, Y)
        nP = jnp.select(
            [s <= 3, s == 4, s == 5, s == 6, s == 7, s == 8, s == 9, s == 10, s == 11, s == 12],
            [zn, set_zn(P, a_and), set_zn(P, a_or), set_zn(P, a_eor), p_adc, p_sbc,
             compare(P, A, v), compare(P, X, v), compare(P, Y, v), bit_flags(P, A, v)],
            P)
        S = _set(S, A=nA, X=nX, Y=nY, P=nP)
        return S, (pc + ln) & 0xFFFF, crossed.astype(jnp.int32)

    def _wrong_page_always(S, addr, rk, crossed):
        # Task #50: STORE / RMW with abs,X / abs,Y / (zp),Y always peek once.
        idx_mode = (rk == RK_ABSX) | (rk == RK_ABSY) | (rk == RK_INDY)
        return pk_if(S, addr, (~crossed) & idx_mode)

    def h_store(S, op, sub, rk, addr, crossed, pc, ln):
        S = _wrong_page_always(S, addr, rk, crossed)
        A, X, Y, SP, P = _regs(S)
        v = jnp.select([sub == 0, sub == 1, sub == 2], [A, X, Y], A & X)
        S = pke(S, addr, v)
        return S, (pc + ln) & 0xFFFF, jnp.int32(0)

    def h_rmw(S, op, sub, rk, addr, crossed, pc, ln):
        S = _wrong_page_always(S, addr, rk, crossed)
        v, S = pk(S, addr)
        S = pke(S, addr, v)                             # RMW dummy write
        P = _i(S.P)
        sv, sp_ = shift_ops(P, v, sub)
        incdec = jnp.where(sub == 4, v + 1, v - 1) & 0xFF
        nv = jnp.where(sub <= 3, sv, incdec)
        nP = jnp.where(sub <= 3, sp_, set_zn(P, incdec))
        S = pke(S, addr, nv)
        S = _set(S, P=nP)
        return S, (pc + ln) & 0xFFFF, jnp.int32(0)

    _FLAG_OF = jnp.array([FLAG_C, FLAG_C, FLAG_I, FLAG_I, FLAG_V, FLAG_D, FLAG_D],
                         dtype=jnp.int32)

    def h_implied(S, op, sub, rk, addr, crossed, pc, ln):
        S = tick(S)
        A, X, Y, SP, P = _regs(S)
        s = sub
        # flag set/clear: subs 6..12 = CLC SEC CLI SEI CLV CLD SED
        fl = _FLAG_OF[jnp.clip(s - 6, 0, 6)]
        is_set = (s == 7) | (s == 9) | (s == 12)
        p_flag = (jnp.where(is_set, P | fl, P & (~fl & 0xFF)) | FLAG_U) & 0xFF
        inx, iny, dex, dey = (X + 1) & 0xFF, (Y + 1) & 0xFF, (X - 1) & 0xFF, (Y - 1) & 0xFF
        sh_v, sh_p = shift_ops(P, A, jnp.clip(s - 18, 0, 3))
        is_flag = (s >= 6) & (s <= 12)
        is_shift = s >= 18
        nA = jnp.select([s == 2, s == 3, is_shift], [X, Y, sh_v], A)
        nX = jnp.select([s == 0, s == 4, s == 14, s == 16], [A, SP, inx, dex], X)
        nY = jnp.select([s == 1, s == 15, s == 17], [A, iny, dey], Y)
        nSP = jnp.where(s == 5, X, SP)
        nP = jnp.select(
            [s == 0, s == 1, s == 2, s == 3, s == 4, s == 5, is_flag, s == 13,
             s == 14, s == 15, s == 16, s == 17],
            [set_zn(P, A), set_zn(P, A), set_zn(P, X), set_zn(P, Y), set_zn(P, SP),
             P | FLAG_U, p_flag, P,
             set_zn(P, inx), set_zn(P, iny), set_zn(P, dex), set_zn(P, dey)],
            sh_p)
        S = _set(S, A=nA, X=nX, Y=nY, SP=nSP, P=nP)
        return S, (pc + 1) & 0xFFFF, jnp.int32(0)

    _BR_FLAG = jnp.array([FLAG_N, FLAG_V, FLAG_C, FLAG_Z], dtype=jnp.int32)

    def h_branch(S, op, sub, rk, addr, crossed, pc, ln):
        P = _i(S.P)
        flag_set = (P & _BR_FLAG[(op >> 6) & 3]) != 0
        take = flag_set == (((op >> 5) & 1) == 1)
        off, S = pk(S, pc + 1)
        base = (pc + 2) & 0xFFFF
        target = (base + _s8(off)) & 0xFFFF
        xr = (base & 0xFF00) != (target & 0xFF00)
        S = pk_if(S, base, take)
        S = pk_if(S, (base & 0xFF00) | (target & 0xFF), take & xr)
        extra = jnp.where(take, 1 + xr.astype(jnp.int32), 0)
        return S, jnp.where(take, target, base), extra

    def h_jmp(S, op, sub, rk, addr, crossed, pc, ln):
        return S, addr & 0xFFFF, jnp.int32(0)

    def h_jsr(S, op, sub, rk, addr, crossed, pc, ln):
        sp = _i(S.SP)
        _, S = pk(S, 0x0100 + sp)                        # pre-push discard
        ret = (pc + 2) & 0xFFFF
        S, sp = push8(S, sp, (ret >> 8) & 0xFF)
        S, sp = push8(S, sp, ret & 0xFF)
        return _set(S, SP=sp), addr & 0xFFFF, jnp.int32(0)

    def h_rts(S, op, sub, rk, addr, crossed, pc, ln):
        S = tick(S)
        sp = _i(S.SP)
        _, S = pk(S, 0x0100 + sp)
        lo, sp, S = pop8(S, sp)
        hi, sp, S = pop8(S, sp)
        npc = (((hi << 8) | lo) + 1) & 0xFFFF
        _, S = pk(S, npc - 1)                            # cycle-6 discard
        return _set(S, SP=sp), npc, jnp.int32(0)

    def h_push(S, op, sub, rk, addr, crossed, pc, ln):
        S = tick(S)
        A, X, Y, SP, P = _regs(S)
        S, sp = push8(S, SP, jnp.where(sub == 0, A, P | FLAG_B | FLAG_U))
        return _set(S, SP=sp), (pc + 1) & 0xFFFF, jnp.int32(0)

    def h_pull(S, op, sub, rk, addr, crossed, pc, ln):
        S = tick(S)
        A, X, Y, SP, P = _regs(S)
        _, S = pk(S, 0x0100 + SP)
        v, sp, S = pop8(S, SP)
        nA = jnp.where(sub == 0, v, A)
        nP = jnp.where(sub == 0, set_zn(P, v), v | FLAG_U | FLAG_B)
        return _set(S, A=nA, SP=sp, P=nP), (pc + 1) & 0xFFFF, jnp.int32(0)

    def h_brk(S, op, sub, rk, addr, crossed, pc, ln):
        _, S = pk(S, pc + 1)
        P = _i(S.P)
        ret = (pc + 2) & 0xFFFF
        sp = _i(S.SP)
        S, sp = push8(S, sp, (ret >> 8) & 0xFF)
        S, sp = push8(S, sp, ret & 0xFF)
        S, sp = push8(S, sp, P | FLAG_B | FLAG_U)
        lo, S = pk(S, 0xFFFE)
        hi, S = pk(S, 0xFFFF)
        return _set(S, SP=sp, P=P | FLAG_I | FLAG_U), lo | (hi << 8), jnp.int32(0)

    def h_rti(S, op, sub, rk, addr, crossed, pc, ln):
        S = tick(S)
        sp = _i(S.SP)
        _, S = pk(S, 0x0100 + sp)
        p, sp, S = pop8(S, sp)
        lo, sp, S = pop8(S, sp)
        hi, sp, S = pop8(S, sp)
        return _set(S, SP=sp, P=p | FLAG_U | FLAG_B), lo | (hi << 8), jnp.int32(0)

    handlers = [h_stub, h_read, h_store, h_rmw, h_implied, h_branch, h_jmp,
                h_jsr, h_rts, h_push, h_pull, h_brk, h_rti]

    def exec_instruction(S, cx=None):
        ctx["cx"] = cx
        pc = _i(S.PC)
        op, S = pk(S, pc)
        cls, sub, rk = CLS_T[op], SUB_T[op], RK_T[op]
        ln, base = LEN_T[op], CYC_T[op]
        # fresh closures per trace: lax.switch caches branch jaxprs by function
        # identity, and the branches read the per-trace `ctx["cx"]` tracers.
        res = [(lambda *a, f=f: f(*a)) for f in resolvers]
        hds = [(lambda *a, f=f: f(*a)) for f in handlers]
        S, addr, crossed = jax.lax.switch(rk, res, S, pc)
        S, npc, extra = jax.lax.switch(
            cls, hds, S, op, sub, rk, addr, crossed, pc, ln)
        delta = base + extra
        S = S._replace(PC=(npc & 0xFFFF).astype(jnp.uint16),
                       cycles=S.cycles + delta.astype(jnp.uint32))
        return S, delta

    return exec_instruction


# ===================================================== stage 4: micro-op CPU == #
# Every opcode is a fixed sequence of 7 bus slots (slot 0 = opcode fetch):
# per slot a kind (none / tick / read / write / conditional read), an address
# source, a destination temp for a read and a source for a written value, all
# looked up from per-opcode tables built here from the same classification as
# the switch CPU. One instruction is then a straight-line pipeline of 7 fused
# bus ops (`fast/bus.py access`) plus one element-wise ALU stage: no
# `lax.switch`, so under `vmap` nothing is evaluated that a lane does not use
# except the 7 bus slots. The bus-op sequence equals the switch CPU's (and so
# the eager one's) op for op; the per-instruction tests are the gate.

N_SLOTS = 7
# slot kinds (resolved per lane to bus.SLOT_* at run time)
(MK_NONE, MK_TICK, MK_READ, MK_WRITE, MK_READ_IF_CROSSED, MK_READ_IF_TAKE,
 MK_READ_IF_TAKE_XR) = range(7)
# address sources
(MA_PC1, MA_PC2, MA_T0, MA_ZPX, MA_ZPX1, MA_T0P1, MA_PTR, MA_PTRHI, MA_WRONG,
 MA_EFF, MA_BRBASE, MA_BRWRONG, MA_STKM2, MA_STKM1, MA_STK0, MA_STK1, MA_STK2,
 MA_STK3, MA_FFFE, MA_FFFF, MA_LOHI) = range(21)
# read destinations
MD_NONE, MD_T0, MD_T1, MD_LO, MD_HI, MD_V = range(6)
# written value sources
MW_NONE, MW_STORE, MW_V, MW_RMW, MW_RETHI, MW_RETLO, MW_PBU, MW_PUSH = range(8)


def _resolve_prog(rk, rmw_or_store):
    """Slots of the operand resolve for resolve kind `rk`."""
    R, IFX = MK_READ, MK_READ_IF_CROSSED
    if rk in (RK_NONE, RK_IMM):
        return []
    if rk == RK_ZP:
        return [(R, MA_PC1, MD_T0, MW_NONE)]
    if rk in (RK_ZPX, RK_ZPY):
        return [(R, MA_PC1, MD_T0, MW_NONE), (MK_TICK, 0, MD_NONE, MW_NONE)]
    if rk == RK_ABS:
        return [(R, MA_PC1, MD_T0, MW_NONE), (R, MA_PC2, MD_T1, MW_NONE)]
    # STORE / RMW in an indexed mode always peek the wrong-page address once
    # (the resolver when crossed, else the handler at eff == wrong page).
    wp = R if rmw_or_store else IFX
    if rk in (RK_ABSX, RK_ABSY):
        return [(R, MA_PC1, MD_T0, MW_NONE), (R, MA_PC2, MD_T1, MW_NONE),
                (wp, MA_WRONG, MD_NONE, MW_NONE)]
    if rk == RK_IND:
        return [(R, MA_PC1, MD_T0, MW_NONE), (R, MA_PC2, MD_T1, MW_NONE),
                (R, MA_PTR, MD_LO, MW_NONE), (R, MA_PTRHI, MD_HI, MW_NONE)]
    if rk == RK_INDX:
        return [(R, MA_PC1, MD_T0, MW_NONE), (R, MA_T0, MD_NONE, MW_NONE),
                (R, MA_ZPX, MD_LO, MW_NONE), (R, MA_ZPX1, MD_HI, MW_NONE)]
    if rk == RK_INDY:
        return [(R, MA_PC1, MD_T0, MW_NONE), (R, MA_T0, MD_LO, MW_NONE),
                (R, MA_T0P1, MD_HI, MW_NONE), (wp, MA_WRONG, MD_NONE, MW_NONE)]
    raise AssertionError(rk)


def _class_prog(cls):
    R, W, T = MK_READ, MK_WRITE, MK_TICK
    n = MD_NONE
    return {
        C_STUB: [],
        C_READ: [(R, MA_EFF, MD_V, MW_NONE)],
        C_STORE: [(W, MA_EFF, n, MW_STORE)],
        C_RMW: [(R, MA_EFF, MD_V, MW_NONE), (W, MA_EFF, n, MW_V), (W, MA_EFF, n, MW_RMW)],
        C_IMPLIED: [(T, 0, n, MW_NONE)],
        C_BRANCH: [(R, MA_PC1, MD_T0, MW_NONE), (MK_READ_IF_TAKE, MA_BRBASE, n, MW_NONE),
                   (MK_READ_IF_TAKE_XR, MA_BRWRONG, n, MW_NONE)],
        C_JMP: [],
        C_JSR: [(R, MA_STK0, n, MW_NONE), (W, MA_STK0, n, MW_RETHI),
                (W, MA_STKM1, n, MW_RETLO)],
        C_RTS: [(T, 0, n, MW_NONE), (R, MA_STK0, n, MW_NONE), (R, MA_STK1, MD_LO, MW_NONE),
                (R, MA_STK2, MD_HI, MW_NONE), (R, MA_LOHI, n, MW_NONE)],
        C_PUSH: [(T, 0, n, MW_NONE), (W, MA_STK0, n, MW_PUSH)],
        C_PULL: [(T, 0, n, MW_NONE), (R, MA_STK0, n, MW_NONE), (R, MA_STK1, MD_V, MW_NONE)],
        C_BRK: [(R, MA_PC1, n, MW_NONE), (W, MA_STK0, n, MW_RETHI),
                (W, MA_STKM1, n, MW_RETLO), (W, MA_STKM2, n, MW_PBU),
                (R, MA_FFFE, MD_LO, MW_NONE), (R, MA_FFFF, MD_HI, MW_NONE)],
        C_RTI: [(T, 0, n, MW_NONE), (R, MA_STK0, n, MW_NONE), (R, MA_STK1, MD_V, MW_NONE),
                (R, MA_STK2, MD_LO, MW_NONE), (R, MA_STK3, MD_HI, MW_NONE)],
    }[cls]


def _build_micro_tables():
    cls_t, _, rk_t, _, _ = (np.asarray(t) for t in _build_tables())
    tabs = np.zeros((4, 256, N_SLOTS), np.int32)
    for op in range(256):
        cls, rk = int(cls_t[op]), int(rk_t[op])
        prog = [(MK_READ, 0, MD_NONE, MW_NONE)]                 # slot 0: opcode fetch
        prog += _resolve_prog(rk, cls in (C_STORE, C_RMW))
        prog += _class_prog(cls)
        assert len(prog) <= N_SLOTS, (op, prog)
        for s, entry in enumerate(prog):
            tabs[:, op, s] = entry
    return tabs


_MT = _build_micro_tables()
MKIND_T, MADDR_T, MDEST_T, MWVAL_T = (jnp.asarray(t) for t in _MT)
SLOT_CAN_WRITE = tuple(bool((_MT[0][:, s] == MK_WRITE).any()) for s in range(N_SLOTS))
_BR_FLAG_M = jnp.array([FLAG_N, FLAG_V, FLAG_C, FLAG_Z], dtype=jnp.int32)


def make_cpu(mapper):
    """Stage-4 micro-op CPU. Return `exec_instruction(S, cx=None) -> (S, delta)`
    with the same contract as `make_cpu_switch` (stage 1-3)."""

    def exec_instruction(S, cx=None):
        pc = _i(S.PC)
        A, X, Y, SP, P = _regs(S)
        op, S = access(S, pc, 0, jnp.int32(SLOT_READ), mapper, cx)
        cls, sub, rk = CLS_T[op], SUB_T[op], RK_T[op]
        ln, base = LEN_T[op], CYC_T[op]
        kinds, addrs, dests, wvals = MKIND_T[op], MADDR_T[op], MDEST_T[op], MWVAL_T[op]
        idx = jnp.where((rk == RK_ABSX) | (rk == RK_ZPX) | (rk == RK_INDX), X, Y)
        idx_mode = (rk == RK_ABSX) | (rk == RK_ABSY) | (rk == RK_INDY)
        # branch decision (needs only P and the opcode)
        flag_set = (P & _BR_FLAG_M[(op >> 6) & 3]) != 0
        take = flag_set == (((op >> 5) & 1) == 1)
        br_base = (pc + 2) & 0xFFFF
        ret = (pc + 2) & 0xFFFF
        z = jnp.int32(0)
        t0 = t1 = lo = hi = v = z

        def derived(t0, t1, lo, hi):
            ptr = t0 | (t1 << 8)
            lohi = lo | (hi << 8)
            ibase = jnp.where(rk == RK_INDY, lohi, ptr)
            ieff = (ibase + idx) & 0xFFFF
            crossed = ((ibase & 0xFF00) != (ieff & 0xFF00)) & idx_mode
            eff = jnp.select(
                [rk == RK_IMM, rk == RK_ZP, (rk == RK_ZPX) | (rk == RK_ZPY), rk == RK_ABS,
                 (rk == RK_ABSX) | (rk == RK_ABSY) | (rk == RK_INDY),
                 (rk == RK_IND) | (rk == RK_INDX)],
                [(pc + 1) & 0xFFFF, t0, (t0 + idx) & 0xFF, ptr, ieff, lohi], z)
            wrong = (ibase & 0xFF00) | (ieff & 0xFF)
            target = (br_base + _s8(t0)) & 0xFFFF
            xr = (br_base & 0xFF00) != (target & 0xFF00)
            return ptr, lohi, eff, wrong, crossed, target, xr

        for s in range(1, N_SLOTS):
            ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
            mk = kinds[s]
            kind = jnp.select(
                [mk == MK_TICK, mk == MK_READ, mk == MK_WRITE,
                 mk == MK_READ_IF_CROSSED, mk == MK_READ_IF_TAKE, mk == MK_READ_IF_TAKE_XR],
                [SLOT_TICK, SLOT_READ, SLOT_WRITE,
                 jnp.where(crossed, SLOT_READ, SLOT_NONE), jnp.where(take, SLOT_READ, SLOT_NONE),
                 jnp.where(take & xr, SLOT_READ, SLOT_NONE)], SLOT_NONE)
            cands = jnp.stack([
                (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF, t0, (t0 + X) & 0xFF, (t0 + X + 1) & 0xFF,
                (t0 + 1) & 0xFF, ptr, (ptr & 0xFF00) | ((ptr + 1) & 0xFF), wrong, eff,
                br_base, (br_base & 0xFF00) | (target & 0xFF),
                0x100 + ((SP - 2) & 0xFF), 0x100 + ((SP - 1) & 0xFF), 0x100 + SP,
                0x100 + ((SP + 1) & 0xFF), 0x100 + ((SP + 2) & 0xFF), 0x100 + ((SP + 3) & 0xFF),
                jnp.int32(0xFFFE), jnp.int32(0xFFFF), lohi])
            addr = cands[addrs[s]]
            sh_v, _ = shift_ops(P, v, jnp.minimum(sub, 3))
            rmw_v = jnp.where(sub <= 3, sh_v, jnp.where(sub == 4, v + 1, v - 1) & 0xFF)
            wsel = wvals[s]
            wv = jnp.select(
                [wsel == MW_STORE, wsel == MW_V, wsel == MW_RMW, wsel == MW_RETHI,
                 wsel == MW_RETLO, wsel == MW_PBU, wsel == MW_PUSH],
                [jnp.select([sub == 0, sub == 1, sub == 2], [A, X, Y], A & X), v, rmw_v,
                 (ret >> 8) & 0xFF, ret & 0xFF, P | FLAG_B | FLAG_U,
                 jnp.where(sub == 0, A, P | FLAG_B | FLAG_U)], z)
            val, S = access(S, addr, wv, kind, mapper, cx, can_write=SLOT_CAN_WRITE[s])
            d = dests[s]
            t0 = jnp.where(d == MD_T0, val, t0)
            t1 = jnp.where(d == MD_T1, val, t1)
            lo = jnp.where(d == MD_LO, val, lo)
            hi = jnp.where(d == MD_HI, val, hi)
            v = jnp.where(d == MD_V, val, v)

        ptr, lohi, eff, wrong, crossed, target, xr = derived(t0, t1, lo, hi)
        # ---- ALU / register stage (element-wise selects over the classes) ----
        s = sub
        # read class
        a_adc, p_adc = adc(P, A, v)
        a_sbc, p_sbc = sbc(P, A, v)
        r_A = jnp.select([(s == 0) | (s == 3), s == 4, s == 5, s == 6, s == 7, s == 8],
                         [v, A & v, A | v, A ^ v, a_adc, a_sbc], A)
        r_X = jnp.where((s == 1) | (s == 3), v, X)
        r_Y = jnp.where(s == 2, v, Y)
        r_P = jnp.select(
            [s <= 3, s == 4, s == 5, s == 6, s == 7, s == 8, s == 9, s == 10, s == 11, s == 12],
            [set_zn(P, v), set_zn(P, A & v), set_zn(P, A | v), set_zn(P, A ^ v), p_adc, p_sbc,
             compare(P, A, v), compare(P, X, v), compare(P, Y, v), bit_flags(P, A, v)], P)
        # rmw class (flags of the written result)
        sv, sp_ = shift_ops(P, v, jnp.minimum(s, 3))
        incdec = jnp.where(s == 4, v + 1, v - 1) & 0xFF
        m_P = jnp.where(s <= 3, sp_, set_zn(P, incdec))
        # implied class
        fl = _FLAG_OF_M[jnp.clip(s - 6, 0, 6)]
        is_set = (s == 7) | (s == 9) | (s == 12)
        p_flag = (jnp.where(is_set, P | fl, P & (~fl & 0xFF)) | FLAG_U) & 0xFF
        inx, iny, dex, dey = (X + 1) & 0xFF, (Y + 1) & 0xFF, (X - 1) & 0xFF, (Y - 1) & 0xFF
        sh_v, sh_p = shift_ops(P, A, jnp.clip(s - 18, 0, 3))
        is_flag = (s >= 6) & (s <= 12)
        i_A = jnp.select([s == 2, s == 3, s >= 18], [X, Y, sh_v], A)
        i_X = jnp.select([s == 0, s == 4, s == 14, s == 16], [A, SP, inx, dex], X)
        i_Y = jnp.select([s == 1, s == 15, s == 17], [A, iny, dey], Y)
        i_SP = jnp.where(s == 5, X, SP)
        i_P = jnp.select(
            [s == 0, s == 1, s == 2, s == 3, s == 4, s == 5, is_flag, s == 13,
             s == 14, s == 15, s == 16, s == 17],
            [set_zn(P, A), set_zn(P, A), set_zn(P, X), set_zn(P, Y), set_zn(P, SP),
             P | FLAG_U, p_flag, P,
             set_zn(P, inx), set_zn(P, iny), set_zn(P, dex), set_zn(P, dey)], sh_p)

        c = cls
        nA = jnp.select([c == C_READ, c == C_IMPLIED, (c == C_PULL) & (s == 0)],
                        [r_A, i_A, v], A)
        nX = jnp.select([c == C_READ, c == C_IMPLIED], [r_X, i_X], X)
        nY = jnp.select([c == C_READ, c == C_IMPLIED], [r_Y, i_Y], Y)
        nSP = jnp.select(
            [c == C_IMPLIED, c == C_JSR, c == C_RTS, c == C_PUSH, c == C_PULL, c == C_BRK,
             c == C_RTI],
            [i_SP, SP - 2, SP + 2, SP - 1, SP + 1, SP - 3, SP + 3], SP) & 0xFF
        nP = jnp.select(
            [c == C_READ, c == C_RMW, c == C_IMPLIED, c == C_PULL, c == C_BRK, c == C_RTI],
            [r_P, m_P, i_P, jnp.where(s == 0, set_zn(P, v), v | FLAG_U | FLAG_B),
             P | FLAG_I | FLAG_U, v | FLAG_U | FLAG_B], P)
        npc = jnp.select(
            [(c == C_STUB) | (c == C_IMPLIED) | (c == C_PUSH) | (c == C_PULL),
             c == C_BRANCH, (c == C_JMP) | (c == C_JSR), c == C_RTS, (c == C_BRK) | (c == C_RTI)],
            [pc + 1, jnp.where(take, target, br_base), eff, lohi + 1, lohi], pc + ln) & 0xFFFF
        extra = jnp.select([c == C_READ, c == C_BRANCH],
                           [crossed.astype(jnp.int32),
                            jnp.where(take, 1 + xr.astype(jnp.int32), 0)], 0)
        S = _set(S, A=nA, X=nX, Y=nY, SP=nSP, P=nP)
        delta = base + extra
        S = S._replace(PC=npc.astype(jnp.uint16),
                       cycles=S.cycles + delta.astype(jnp.uint32))
        return S, delta

    return exec_instruction


_FLAG_OF_M = jnp.array([FLAG_C, FLAG_C, FLAG_I, FLAG_I, FLAG_V, FLAG_D, FLAG_D],
                       dtype=jnp.int32)
