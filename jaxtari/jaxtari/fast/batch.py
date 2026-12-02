"""FASTHARD stage 4 — the explicitly batched engine.

    roll = make_batched_rollout(rom, kind, cfg, mode="fb")      # or mode="hash"
    out = roll(SB, actions)        # SB: FastState with a leading batch axis B
                                   # actions: int32[B, H] (one per frame)

Every lane runs its own H frames (env steps: pre-frame action, buffer swap,
instructions until the TIA frame counter changes or the 25,000-instruction
budget is spent — `frame.make_env_step`) inside ONE batch-level
`lax.while_loop` over instructions; a lane that finished its horizon is
frozen. Unlike `jax.vmap(env_step)`, the rare/expensive parts are real
conditionals at batch level instead of per-lane selects that run everywhere:

* the CPU is the branch-free micro-op CPU (`fast/cpu.py make_cpu`), vmapped;
* the collision catch-up re-execution runs only if some lane needs it
  (`lax.cond(any(miss))`);
* the scanline renderer runs only for the lanes that complete a line in this
  instruction, gathered into chunks of at most `chunk` lanes (a
  `lax.while_loop` over chunks; zero iterations when no lane ends a line);
* the screen is kept out of the per-instruction state: rendered rows are
  scattered into a per-lane double buffer (`px`, mode "fb") and a per-row hash
  buffer (`rh`, both modes); a buffer swap flips a per-lane index;
* frame-end bookkeeping (RAM / screen-hash / instruction-count records, the
  next frame's action and swap) runs only when some lane ends a frame.

Mode "hash" drops the pixel buffer (RAM + per-frame screen hash only); "fb"
keeps it and `record_fb=True` additionally returns the full framebuffer and
framebuffer_prev after every frame (tests, small B).

Flips (the boundary-term decisions of tools/p1_gradient_calibration/
BOUNDARY.md, codes as `flip_core.jl`): per lane `(kind, value, at)`; the
instruction with global index `at` (counted from the start of the rollout)
runs with 1 = P := value (branch flip, P restored after), 2 = PC := value
after it, 3 = X := value (restored after), 4 = Y := value (restored after).
`kind` 0 = no flip.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.fast.cart import make_mapper
from jaxtari.fast.cpu import make_cpu
from jaxtari.fast.frame import BUDGET
from jaxtari.fast.inputs import apply_action, paddle_action
from jaxtari.fast.tia import R_FIELDS, SCREEN_HEIGHT, catch_up_table, render_line_core
from jaxtari.fast.tia_timing import CYCLES_PER_LINE, advance_timing, line_ends

FLIP_NONE, FLIP_BRANCH, FLIP_PC, FLIP_X, FLIP_Y = range(5)

_rng = np.random.default_rng(0x5EED_2600)
ROW_C = jnp.asarray((_rng.integers(0, 2**31, (2, 160)) * 2 + 1).astype(np.uint32))
LINE_C = jnp.asarray((_rng.integers(0, 2**31, (2, SCREEN_HEIGHT)) * 2 + 1).astype(np.uint32))


def row_hash(row):
    """uint8[160] -> uint32[2] (two independent linear hashes mod 2**32)."""
    r = row.astype(jnp.uint32) + jnp.uint32(1)
    return (r[None, :] * ROW_C).sum(axis=1, dtype=jnp.uint32)


def screen_hash(rh, y0: int, height: int):
    """Hash of the visible screen rows [y0, y0+height) from per-row hashes
    rh uint32[312, 2] -> uint32[2]."""
    sl = slice(y0, min(y0 + height, SCREEN_HEIGHT))
    return (rh[sl, :] * LINE_C[:, sl].T).sum(axis=0, dtype=jnp.uint32)


# FastState fields `render_line_core` reads (the render chunk gathers only these)
RENDER_IN = frozenset(R_FIELDS) | {
    "collisions", "color_loss_active", "cosmic_ark", "cosmic_counter", "cosmic_line",
    "hmove_blank", "hmove_blank_next", "hmove_motion_next", "pw_act", "pw_n", "pw_reg",
    "pw_val", "scanline", "vblank_d1_carry", "y_start_row"}


def _tree_where(c, a, b):
    def f(x, y):
        cc = c.reshape(c.shape + (1,) * (x.ndim - c.ndim))
        return jnp.where(cc, x, y)
    return jax.tree_util.tree_map(f, a, b)


class Carry(NamedTuple):
    S: object            # FastState (framebuffer fields None), leading axis B
    px: object           # uint8[B, 2, 312, 160] (mode fb) or None
    rh: jnp.ndarray      # uint32[B, 2, 312, 2] per-row hashes of both buffers
    cur: jnp.ndarray     # int32[B] index of the current framebuffer in px / rh
    h: jnp.ndarray       # int32[B] frames completed
    k: jnp.ndarray       # int32[B] instructions in the current frame
    n: jnp.ndarray       # int32[B] instructions since the start of the rollout
    fstart: jnp.ndarray  # int32[B] TIA frame counter at the current frame's start
    fk: jnp.ndarray      # int32[B] flip kind (cleared once applied)
    fv: jnp.ndarray      # int32[B] flip value
    fi: jnp.ndarray      # int32[B] flip instruction index
    out_ram: jnp.ndarray  # uint8[B, H, 128]
    out_hash: jnp.ndarray  # uint32[B, H, 2]
    out_n: jnp.ndarray   # int32[B, H] instructions per frame
    out_fb: object       # uint8[B, H, 312, 160] or None (record_fb)
    out_fbp: object


def make_batched_rollout(rom, kind: int, cfg, mode: str = "fb", chunk: int | None = None,
                         record_fb: bool = False, budget: int = BUDGET, unroll: int = 1,
                         conds: bool = True):
    """Build `roll(SB, actions, horizon=None, flips=None, start=None) -> dict`.

    SB       FastState with a leading batch axis B (incl. its framebuffers).
    actions  int32[B, H]; the action of frame h (NOOP = 0 for flip runs).
    horizon  int32[B] frames to run per lane (default H).
    flips    (kind, value, at) int32[B] each (default: no flips).
    start    None = every lane is at a frame boundary (the frame-0 action and
             buffer swap are applied first, as env_step does); or
             (fstart, k0) int32[B]: lanes are mid-frame, inside the frame that
             started at TIA frame `fstart`, with `k0` instructions of it run.

    Returns dict: ram uint8[B,H,128] (after each frame), screen_hash
    uint32[B,H,2], instructions int32[B,H], state (final FastState; its
    framebuffers are rebuilt in mode fb, None in mode hash) and, with
    record_fb, fb / fb_prev uint8[B,H,312,160].

    `chunk`: lanes per line-render pass (default max(64, B/8)).
    `unroll`: instruction steps per iteration of the outer while loop (exact
    for any value: the step is a no-op for lanes past their horizon).
    `conds=False`: no device-side `lax.cond` in the step (each is a host sync
    on a GPU without command buffers): the collision catch-up table is
    computed for every lane every step and the instruction runs once with it
    (exact: the same instruction-start table the re-execution would use), and
    the frame-end bookkeeping is done with selects.
    """
    if mode not in ("fb", "hash"):
        raise ValueError(mode)
    keep_px = mode == "fb"
    if record_fb and not keep_px:
        raise ValueError("record_fb needs mode='fb'")
    exec_instruction = make_cpu(make_mapper(np.asarray(rom, np.uint8), kind))
    legal = jnp.asarray(cfg.legal, jnp.int32)
    y0, height = int(cfg.y_start), int(cfg.screen_height)
    tab0 = jnp.zeros((160, 8), jnp.int32)

    def frame_start(S, a):
        a = legal[a]
        if cfg.uses_paddles:
            S = paddle_action(S, a, cfg.swap_paddles)
        S = apply_action(S, a, player=cfg.agent_player, paddle_mode=cfg.uses_paddles,
                         swap_paddles=cfg.swap_paddles)
        swap = S.buffer_swap_pending
        return S._replace(buffer_swap_pending=jnp.zeros_like(swap)), swap

    def render_phase(S, px, rh, cur, need):
        B = need.shape[0]
        K = min(B, chunk if chunk else max(64, B // 8))

        def body(c):
            S, px, rh, need = c
            idx = jnp.nonzero(need, size=K, fill_value=B)[0]
            valid = idx < B
            gi = jnp.minimum(idx, B - 1)
            sub = S._replace(**{f: (getattr(S, f)[gi] if f in RENDER_IN else None)
                                for f in S._fields})
            out, row, line, wrote = jax.vmap(render_line_core)(sub)
            si = jnp.where(valid, idx, B)
            S = S._replace(**{f: getattr(S, f).at[si].set(
                v.astype(getattr(S, f).dtype), mode="drop") for f, v in out.items()})
            li = jnp.where(wrote, jnp.clip(line, 0, SCREEN_HEIGHT - 1), SCREEN_HEIGHT)
            cb = cur[gi]
            if px is not None:
                px = px.at[si, cb, li].set(row, mode="drop")
            rh = rh.at[si, cb, li].set(jax.vmap(row_hash)(row), mode="drop")
            need = need.at[si].set(False, mode="drop")
            return S, px, rh, need

        S, px, rh, _ = jax.lax.while_loop(lambda c: jnp.any(c[3]), body, (S, px, rh, need))
        return S, px, rh

    def make_body(horizon, actions):
        B, H = actions.shape
        bidx = jnp.arange(B)

        def body(C):
            S = C.S
            active = C.h < horizon
            doflip = active & (C.fk != FLIP_NONE) & (C.n == C.fi)
            fv8 = C.fv.astype(jnp.uint8)
            Sin = S._replace(
                P=jnp.where(doflip & (C.fk == FLIP_BRANCH), fv8, S.P),
                X=jnp.where(doflip & (C.fk == FLIP_X), fv8, S.X),
                Y=jnp.where(doflip & (C.fk == FLIP_Y), fv8, S.Y),
                cx_miss=jnp.zeros_like(S.cx_miss))
            # --- CPU (+ the rare collision catch-up re-execution)
            if conds:
                S1, delta = jax.vmap(lambda s: exec_instruction(s, (tab0, jnp.bool_(False))))(Sin)
                miss = S1.cx_miss & active

                def redo(args):
                    S1, delta = args
                    tab = jax.vmap(catch_up_table)(Sin)
                    S2, d2 = jax.vmap(lambda s, t: exec_instruction(s, (t, jnp.bool_(True))))(
                        Sin, tab)
                    return _tree_where(miss, S2, S1), jnp.where(miss, d2, delta)
                S1, delta = jax.lax.cond(jnp.any(miss), redo, lambda a: a, (S1, delta))
            else:
                tab = jax.vmap(catch_up_table)(Sin)
                S1, delta = jax.vmap(lambda s, t: exec_instruction(s, (t, jnp.bool_(True))))(
                    Sin, tab)
            S1 = S1._replace(cx_miss=jnp.zeros_like(S1.cx_miss))
            # --- TIA post-step: advance by the instruction, then the WSYNC stall
            px, rh = C.px, C.rh
            S1, px, rh = render_phase(S1, px, rh, C.cur, active & line_ends(S1, delta))
            S1 = jax.vmap(advance_timing)(S1, delta)
            stall = jnp.where(S1.wsync_pending,
                              (CYCLES_PER_LINE - S1.scanline_cycle) % CYCLES_PER_LINE, 0)
            S1, px, rh = render_phase(S1, px, rh, C.cur, active & line_ends(S1, stall))
            S1 = jax.vmap(advance_timing)(S1, stall)
            S1 = S1._replace(wsync_pending=jnp.zeros_like(S1.wsync_pending),
                             cycles=S1.cycles + stall.astype(jnp.uint32),
                             pending=jnp.zeros_like(S1.pending))
            # --- undo the flip overrides (flip_core.jl)
            S1 = S1._replace(
                P=jnp.where(doflip & (C.fk == FLIP_BRANCH), S.P, S1.P),
                PC=jnp.where(doflip & (C.fk == FLIP_PC), C.fv.astype(jnp.uint16), S1.PC),
                X=jnp.where(doflip & (C.fk == FLIP_X), S.X, S1.X),
                Y=jnp.where(doflip & (C.fk == FLIP_Y), S.Y, S1.Y))
            S = _tree_where(active, S1, S)
            one = active.astype(jnp.int32)
            C = C._replace(S=S, px=px, rh=rh, k=C.k + one, n=C.n + one,
                           fk=jnp.where(doflip, FLIP_NONE, C.fk))
            fe = active & ((S.frame != C.fstart) | (C.k >= budget))

            def on_frame_end(C):
                S = C.S
                hidx = jnp.where(fe, C.h, H)
                cur_rh = C.rh[bidx, C.cur]
                upd = dict(
                    out_ram=C.out_ram.at[bidx, hidx].set(S.ram, mode="drop"),
                    out_hash=C.out_hash.at[bidx, hidx].set(
                        jax.vmap(lambda r: screen_hash(r, y0, height))(cur_rh), mode="drop"),
                    out_n=C.out_n.at[bidx, hidx].set(C.k, mode="drop"))
                if record_fb:
                    upd["out_fb"] = C.out_fb.at[bidx, hidx].set(C.px[bidx, C.cur], mode="drop")
                    upd["out_fbp"] = C.out_fbp.at[bidx, hidx].set(C.px[bidx, 1 - C.cur],
                                                                  mode="drop")
                h2 = C.h + fe.astype(jnp.int32)
                st = fe & (h2 < horizon)
                a = actions[bidx, jnp.clip(h2, 0, H - 1)]
                Sst, swap = jax.vmap(frame_start)(S, a)
                S = _tree_where(st, Sst, S)
                return C._replace(
                    S=S, h=h2, k=jnp.where(fe, 0, C.k),
                    cur=jnp.where(st & swap, 1 - C.cur, C.cur),
                    fstart=jnp.where(st, S.frame, C.fstart), **upd)

            if conds:
                return jax.lax.cond(jnp.any(fe), on_frame_end, lambda C: C, C)
            return on_frame_end(C)

        return body

    def roll(SB, actions, horizon=None, flips=None, start=None):
        actions = jnp.asarray(actions, jnp.int32)
        B, H = actions.shape
        zi = jnp.zeros((B,), jnp.int32)
        horizon = jnp.full((B,), H, jnp.int32) if horizon is None else \
            jnp.minimum(jnp.asarray(horizon, jnp.int32), H)
        fk, fv, fi = (zi, zi, zi) if flips is None else \
            tuple(jnp.asarray(x, jnp.int32) for x in flips)
        fb, fbp = SB.framebuffer, SB.framebuffer_prev
        S = SB._replace(framebuffer=None, framebuffer_prev=None)
        px = jnp.stack([fb, fbp], axis=1) if keep_px else None
        rh = jax.vmap(jax.vmap(jax.vmap(row_hash)))(jnp.stack([fb, fbp], axis=1))
        cur = zi
        if start is None:
            Sst, swap = jax.vmap(frame_start)(S, actions[:, 0])
            S = _tree_where(horizon > 0, Sst, S)
            cur = jnp.where((horizon > 0) & swap, 1, 0).astype(jnp.int32)
            fstart, k0 = S.frame, zi
        else:
            fstart, k0 = (jnp.asarray(x, jnp.int32) for x in start)
        C = Carry(
            S=S, px=px, rh=rh, cur=cur, h=zi, k=k0, n=zi, fstart=fstart, fk=fk, fv=fv, fi=fi,
            out_ram=jnp.zeros((B, H, 128), jnp.uint8),
            out_hash=jnp.zeros((B, H, 2), jnp.uint32),
            out_n=jnp.zeros((B, H), jnp.int32),
            out_fb=jnp.zeros((B, H, SCREEN_HEIGHT, 160), jnp.uint8) if record_fb else None,
            out_fbp=jnp.zeros((B, H, SCREEN_HEIGHT, 160), jnp.uint8) if record_fb else None)
        body1 = make_body(horizon, actions)

        def body(C):
            for _ in range(unroll):
                C = body1(C)
            return C
        C = jax.lax.while_loop(lambda C: jnp.any(C.h < horizon), body, C)
        if keep_px:
            Sf = C.S._replace(framebuffer=C.px[jnp.arange(B), C.cur],
                              framebuffer_prev=C.px[jnp.arange(B), 1 - C.cur])
        else:
            Sf = C.S
        out = dict(ram=C.out_ram, screen_hash=C.out_hash, instructions=C.out_n, state=Sf)
        if record_fb:
            out["fb"], out["fb_prev"] = C.out_fb, C.out_fbp
        return out

    return roll
