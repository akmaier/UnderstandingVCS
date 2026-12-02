"""FASTHARD step: one instruction + the TIA/RIOT post-step (`console_step`).

    step = make_step(rom, kind)       # rom: uint8 image, kind: any cart/system.py KIND_*
    S = step(S)                       # jit / vmap / lax.scan friendly

`run(step, S, n)` scans `n` instructions and returns the final state plus a
per-instruction trace (registers, RAM, TIA timing fields; optionally the mapper
state, `MAPPER_FIELDS`, and the TIA render state, `TIA_FIELDS`) for
conformance tests.

Stage 3 structure of one step:
1. The framebuffers are taken out of the state while the CPU runs (the CPU's
   switch branches and selects thread the whole state; 2 x 312 x 160 bytes
   would dominate).
2. The instruction executes inside a `lax.while_loop` that normally runs once:
   if a CXxx read needs the partial-line collision catch-up (eager
   `_tia_catch_up_collisions`), the prefix table for the instruction-start
   state is computed and the instruction re-executed with it. Exact because
   in every 6502 instruction all reads precede all writes, so every read of an
   instruction sees the instruction-start render state.
3. `tia_post_step` advances the TIA (rendering a completed scanline) and
   resolves WSYNC.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.fast.cart import make_mapper
from jaxtari.fast.cpu import make_cpu, make_cpu_switch
from jaxtari.fast.state import MAPPER_FIELDS, REG_FIELDS, TIA_FIELDS, TIMING_FIELDS  # noqa: F401
from jaxtari.fast.tia import catch_up_table
from jaxtari.fast.tia_timing import tia_post_step


def make_step(rom, kind: int, cpu: str = "switch"):
    """Build `step(state) -> state` for a static ROM image and mapper kind
    (2K, 4K, F8, F6, F4, F8SC, F6SC, F4SC, E0, FE — `fast/cart.py`).
    `cpu="switch"` (default): the stage 1-3 two-switch CPU, fastest for one
    lane under `jit`; `cpu="micro"`: the stage-4 branch-free micro-op CPU
    (what the batched engine `fast/batch.py` uses; faster under `vmap`)."""
    mk = {"switch": make_cpu_switch, "micro": make_cpu}[cpu]
    exec_instruction = mk(make_mapper(np.asarray(rom, dtype=np.uint8), kind))

    def step(S):
        fb, fbp = S.framebuffer, S.framebuffer_prev
        S0 = S._replace(framebuffer=None, framebuffer_prev=None,
                        cx_miss=jnp.zeros_like(S.cx_miss))
        tab0 = jnp.zeros((160, 8), jnp.int32)

        def body(c):
            tab, ready, _, _, _ = c
            S1, delta = exec_instruction(S0, (tab, ready))
            miss = S1.cx_miss
            tab = jax.lax.cond(miss, lambda: catch_up_table(S0), lambda: tab)
            return tab, ready | miss, S1, delta, miss

        init = (tab0, jnp.bool_(False), S0, jnp.int32(0), jnp.bool_(True))
        _, _, S1, delta, _ = jax.lax.while_loop(lambda c: c[4], body, init)
        S1 = S1._replace(framebuffer=fb, framebuffer_prev=fbp,
                         cx_miss=jnp.zeros_like(S1.cx_miss))
        S1, stall = tia_post_step(S1, delta)
        return S1._replace(cycles=S1.cycles + stall.astype(jnp.uint32),
                           pending=jnp.zeros_like(S1.pending))

    return step


TRACE_FIELDS = REG_FIELDS + ("ram",) + TIMING_FIELDS


def run(step, S, n: int, fields=TRACE_FIELDS):
    """`lax.scan` `n` instructions; returns `(final_state, trace)` where
    `trace[field]` (for each name in `fields`) has a leading axis of length `n`
    (state AFTER each step)."""
    fields = tuple(fields)

    def body(s, _):
        s = step(s)
        return s, {k: getattr(s, k) for k in fields}
    return jax.lax.scan(body, S, None, length=n)
