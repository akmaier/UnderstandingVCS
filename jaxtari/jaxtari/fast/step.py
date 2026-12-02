"""FASTHARD step: one instruction + the TIA/RIOT post-step (`console_step`).

    step = make_step(rom, kind)       # rom: uint8 image, kind: any cart/system.py KIND_*
    S = step(S)                       # jit / vmap / lax.scan friendly

`run(step, S, n)` scans `n` instructions and returns the final state plus a
per-instruction trace (registers, RAM, TIA timing fields; optionally the mapper
state, `MAPPER_FIELDS`) for conformance tests.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.fast.cart import make_mapper
from jaxtari.fast.cpu import make_cpu
from jaxtari.fast.state import MAPPER_FIELDS, REG_FIELDS, TIMING_FIELDS  # noqa: F401
from jaxtari.fast.tia_timing import tia_post_step


def make_step(rom, kind: int):
    """Build `step(state) -> state` for a static ROM image and mapper kind
    (2K, 4K, F8, F6, F4, F8SC, F6SC, F4SC, E0, FE — `fast/cart.py`)."""
    exec_instruction = make_cpu(make_mapper(np.asarray(rom, dtype=np.uint8), kind))

    def step(S):
        S, delta = exec_instruction(S)
        S, stall = tia_post_step(S, delta)
        return S._replace(cycles=S.cycles + stall.astype(jnp.uint32),
                          pending=jnp.zeros_like(S.pending))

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
