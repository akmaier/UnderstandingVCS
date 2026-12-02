"""Boundary-term pass: per-sign interior Jacobian + first-order decision flips.

The method is defined in tools/p1_gradient_calibration/BOUNDARY.md. One pass replays
a recorded trace (`soft_replay.SoftTrace`) for a unit step d in {+1, -1} of every
RAM cell at the start (the 128 causes u) and returns

  - the interior Jacobian J_d[h, o, u] = d RAM[o] after frame h / d RAM[u] at the
    start. It is forward mode, with the one-sided address rule for sign d, so call
    `soft_step.set_relaxation(addr_onesided=d)` before `boundary_pass`;
  - a per-instruction, per-cause decision code (`code[i, u]`, 0 = no flip). The
    instruction i is evaluated with the hard rule on the state advanced by d times
    its tangent: v' = round(v + d * dv/du) mod 256 for A, X, Y, SP and the RAM.
    The status byte comes from the cause's would-be flags, carried from
    instruction to instruction the same way. Dispatch is on the hard opcode, so
    the 256-way `lax.switch` stays unbatched under `vmap`.

Decision codes (kind << 16 | value):

  1  branch flip         value = the would-be status byte P_u to run the branch with
  2  control-flow move   value = the advanced next PC (JMP (ind), RTS, RTI, BRK)
  3  moved address via X value = the X that addresses a' (store, RMW, region-changing read)
  4  moved address via Y value = the Y that addresses a'
  5  moved address that cannot be written as an index override (counted, not run)

Joystick causes (`joy_steps`): extra causes after the 128 RAM cells whose input is
the value of every SWCHA read ($0280, the P0/P1 direction bits, logged in the trace's
I/O reads). Each enters with tangent 1 on those reads and its own step, e.g. -128 for
holding RIGHT (bit 7 goes 1 -> 0 at every read). The interior term is then
step * J and decisions are flipped by the advanced read value, as for RAM causes. Use
them in the d = -1 pass (the steps are negative).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.cpu.tables import ADDRESSING_MODE_TABLE
import importlib
_ss = importlib.import_module("jaxtari.diff.soft_step")   # the module (the package re-exports the function)
from jaxtari.diff.soft_replay import SoftTrace, _normalize, _replay_step
from jaxtari.diff.soft_state import SoftBus, SoftCPUState

K_BRANCH, K_PC, K_X, K_Y, K_UNSUP = 1, 2, 3, 4, 5

_BRANCHES = (0x10, 0x30, 0x50, 0x70, 0x90, 0xB0, 0xD0, 0xF0)
# Opcodes that write memory (stores, SAX, read-modify-writes).
_WRITES = (0x85, 0x95, 0x8D, 0x9D, 0x99, 0x81, 0x91, 0x86, 0x96, 0x8E, 0x84, 0x94, 0x8C,
           0x87, 0x97, 0x8F, 0x83,
           0x06, 0x16, 0x0E, 0x1E, 0x46, 0x56, 0x4E, 0x5E, 0x26, 0x36, 0x2E, 0x3E,
           0x66, 0x76, 0x6E, 0x7E, 0xE6, 0xF6, 0xEE, 0xFE, 0xC6, 0xD6, 0xCE, 0xDE)
_IS_BRANCH = jnp.zeros(256, bool).at[jnp.array(_BRANCHES)].set(True)
_IS_WRITE = jnp.zeros(256, bool).at[jnp.array(_WRITES)].set(True)
_MODE = jnp.asarray(ADDRESSING_MODE_TABLE, jnp.int32)
# cpu.tables mode ids of the indexed modes, in the order of _INDEXED.
_INDEXED = (("zp_x", 3), ("zp_y", 4), ("abs_x", 6), ("abs_y", 7), ("ind_x", 9), ("ind_y", 10))


def _region(bus: SoftBus, a_full):
    """0 RIOT RAM, 1 cartridge ROM, 2 cartridge hotspot page ($xFE0-$xFFF), 3 Superchip
    window, 4 TIA / RIOT I/O."""
    a = a_full & 0x1FFF
    cart = (a & 0x1000) != 0
    kind = bus.sys_kind.astype(jnp.int32)
    is_sc = (kind == _ss._K_SC[0]) | (kind == _ss._K_SC[1]) | (kind == _ss._K_SC[2])
    sc = is_sc & ((a & 0x1F00) == 0x1000)
    hot = (a & 0x0FE0) == 0x0FE0
    return jnp.where(cart, jnp.where(sc, 3, jnp.where(hot, 2, 1)),
                     jnp.where(_ss._is_ram_addr(a), 0, 4))


def _addresses(state: SoftCPUState, bus: SoftBus):
    """Effective address of every indexed mode, as an int32 vector in _INDEXED order."""
    return jnp.stack([_ss._ADDR_FN[m](state, bus).astype(jnp.int32) for m, _ in _INDEXED])


def _swcha_mask(x: SoftTrace) -> jnp.ndarray:
    """1.0 for the logged I/O reads of SWCHA (RIOT port A, $0280 and mirrors)."""
    a = x.io_addr.astype(jnp.int32)
    return ((x.io_valid != 0) & ((a & 0x1287) == 0x280)).astype(jnp.float32)


def _decision(s, bctx, opcode, next_pc, wp, ts, tr, tc, mask, d):
    """Advanced one-step evaluation for one cause with step `d` (its tangents: ts on the
    registers, tr on the RAM, tc on the SWCHA reads). Returns (code, new would-be P)."""
    adv = lambda v, t: jnp.mod(jnp.round(v + d * t), 256.0)
    sp = s._replace(A=adv(s.A, ts.A), X=adv(s.X, ts.X), Y=adv(s.Y, ts.Y), SP=adv(s.SP, ts.SP))
    sp = _ss._with_p(sp, wp)
    bp = bctx._replace(ram=adv(bctx.ram, tr),
                       io_val=jnp.where(mask != 0, adv(bctx.io_val, tc * mask), bctx.io_val))
    sp, bp = jax.lax.stop_gradient((sp, bp))
    so, _ = jax.lax.switch(opcode, _ss._HANDLERS, sp, bp)

    mode = _MODE[opcode]
    ids = jnp.array([m for _, m in _INDEXED])
    sel = ids == mode
    a_h = jnp.sum(jnp.where(sel, _addresses(s, bctx), 0))
    a_p = jnp.sum(jnp.where(sel, _addresses(sp, bp), 0))
    moved = jnp.any(sel) & (a_p != a_h)
    r_h, r_p = _region(bctx, a_h), _region(bctx, a_p)
    mem_dec = moved & (_IS_WRITE[opcode] | (r_h != r_p) | (r_h >= 2))
    delta = jnp.where(mode == 3, (a_p - a_h) & 0xFF,           # zp,X wraps in page 0
            jnp.where(mode == 4, (a_p - a_h) & 0xFF, a_p - a_h))
    delta = jnp.where(delta > 0x7FFF, delta - 0x10000, delta)
    x_i, y_i = s.X.astype(jnp.int32), s.Y.astype(jnp.int32)
    use_x = (mode == 3) | (mode == 6) | (mode == 9)
    x_alt = jnp.where(mode == 3, (x_i + delta) & 0xFF,
            jnp.where(mode == 9, sp.X.astype(jnp.int32), x_i + delta))
    y_alt = jnp.where(mode == 4, (y_i + delta) & 0xFF, y_i + delta)
    x_ok = jnp.where(mode == 9, sp.X.astype(jnp.int32) != x_i, (x_alt >= 0) & (x_alt <= 255))
    y_ok = (y_alt >= 0) & (y_alt <= 255)
    mem_code = jnp.where(use_x,
                         jnp.where(x_ok, (K_X << 16) | x_alt, (K_UNSUP << 16) | (a_p & 0xFFFF)),
                         jnp.where(y_ok, (K_Y << 16) | y_alt, (K_UNSUP << 16) | (a_p & 0xFFFF)))

    p_pc = so.PC.astype(jnp.int32) & 0xFFFF
    ctrl = p_pc != (next_pc.astype(jnp.int32) & 0xFFFF)
    ctrl_code = jnp.where(_IS_BRANCH[opcode], (K_BRANCH << 16) | (wp.astype(jnp.int32) & 0xFF),
                          (K_PC << 16) | p_pc)
    code = jnp.where(ctrl, ctrl_code, jnp.where(mem_dec, mem_code, 0))
    return code.astype(jnp.int32), so.P


def boundary_pass(state0: SoftCPUState, bus0: SoftBus, trace: SoftTrace,
                  frame_end, d: int, joy_steps=(), ram_causes: bool = True):
    """Replay `trace` from (state0, bus0) for sign `d`. `frame_end[h]` is the
    instruction count after frame h. Returns a dict of numpy arrays:
    J[h, o, u] (interior Jacobian), ram[h, o] (forward RAM after each frame),
    code[i, u] (decision codes, see the module docstring) and opcode[i]. With
    `joy_steps`, the joystick causes (one per step, see the module docstring) follow
    the 128 RAM causes, or are the only causes with `ram_causes=False`."""
    state0, bus0 = _normalize(state0, bus0)
    fe = np.asarray(frame_end, np.int64)
    n, H = int(fe[-1]), len(fe)
    idx = np.searchsorted(fe, np.arange(n), side="right")     # frame of instruction i
    is_end = np.zeros(n, bool)
    is_end[fe - 1] = True
    xs = (jax.tree.map(lambda a: a[:n], trace), jnp.asarray(np.minimum(idx, H - 1), jnp.int32),
          jnp.asarray(is_end))
    nj = len(joy_steps)
    nr = 128 if ram_causes else 0
    U = nr + nj
    tr0 = jnp.concatenate([jnp.eye(128, dtype=jnp.float32)[:nr], jnp.zeros((nj, 128), jnp.float32)])
    tc = jnp.concatenate([jnp.zeros(nr, jnp.float32), jnp.ones(nj, jnp.float32)])
    dvec = jnp.concatenate([jnp.full(nr, d, jnp.float32), jnp.asarray(joy_steps, jnp.float32)])
    zero_s = jax.tree.map(lambda v: jnp.zeros((U,), jnp.float32), state0)

    def body(carry, inp):
        s, b, ts, tr, wp, J, R = carry
        x, h, end = inp
        s1, b1 = _replay_step(s, b, x)

        mask = _swcha_mask(x)

        def tangent(ts_u, tr_u, tc_u):
            def f(st, ram, c):
                xc = x._replace(io_val=x.io_val + c * mask)
                o = _replay_step(st, b._replace(ram=ram), xc)
                return o[0], o[1].ram
            return jax.jvp(f, (s, b.ram, jnp.float32(0.0)), (ts_u, tr_u, tc_u))[1]
        ts1, tr1 = jax.vmap(tangent)(ts, tr, tc)

        ctx = dict(sys_on=jnp.float32(1.0), sys_kind=x.kind, sys_bank=x.bank,
                   sys_slices=x.slices, io_addr=x.io_addr, io_val=x.io_val,
                   io_valid=x.io_valid)
        bctx = jax.lax.stop_gradient(b._replace(**ctx))
        sg = jax.lax.stop_gradient(s)
        opcode = _ss._sys_read(bctx, sg.PC, fetch=True).astype(jnp.int32)
        code, wp1 = jax.vmap(
            lambda w, t_s, t_r, t_c, d_u: _decision(sg, bctx, opcode, x.PC, w, t_s, t_r, t_c, mask, d_u))(
            wp, ts, tr, tc, dvec)
        J = jnp.where(end, J.at[h].set(tr1.T), J)
        R = jnp.where(end, R.at[h].set(b1.ram), R)
        return (s1, b1, ts1, tr1, wp1, J, R), (code, opcode)

    carry0 = (state0, bus0, zero_s, tr0, jnp.full((U,), state0.P, jnp.float32),
              jnp.zeros((H, 128, U), jnp.float32), jnp.zeros((H, 128), jnp.float32))
    run = jax.jit(lambda c, xs: jax.lax.scan(body, c, xs))
    carry, (code, opcode) = run(carry0, xs)
    return dict(J=np.asarray(carry[5]), ram=np.asarray(carry[6]), code=np.asarray(code),
                opcode=np.asarray(opcode))
