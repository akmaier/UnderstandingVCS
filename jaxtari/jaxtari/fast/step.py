"""FASTHARD step: one instruction + the TIA/RIOT post-step (`console_step`).

    step = make_step(rom, kind)       # rom: uint8[2048|4096], kind: KIND_2K/KIND_4K
    S = step(S)                       # jit / vmap / lax.scan friendly

`run(step, S, n)` scans `n` instructions and returns the final state plus a
per-instruction trace (registers, RAM, TIA timing fields) for conformance tests.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxtari.cart.system import KIND_2K, KIND_4K
from jaxtari.fast.cpu import make_cpu
from jaxtari.fast.state import REG_FIELDS, TIMING_FIELDS
from jaxtari.fast.tia_timing import tia_post_step

_ROM_MASK = {KIND_2K: 0x07FF, KIND_4K: 0x0FFF}
_ROM_SIZE = {KIND_2K: 2048, KIND_4K: 4096}


def make_step(rom, kind: int):
    """Build `step(state) -> state` for a static ROM image and mapper kind.
    Stage 1 supports only the bank-less 2K / 4K carts."""
    kind = int(kind)
    if kind not in _ROM_MASK:
        raise NotImplementedError(f"FASTHARD stage 1: cart kind {kind} (only 2K/4K)")
    rom = np.asarray(rom, dtype=np.uint8)
    if rom.shape != (_ROM_SIZE[kind],):
        raise ValueError(f"ROM size {rom.shape} does not match kind {kind}")
    exec_instruction = make_cpu(rom, _ROM_MASK[kind])

    def step(S):
        S, delta = exec_instruction(S)
        S, stall = tia_post_step(S, delta)
        return S._replace(cycles=S.cycles + stall.astype(jnp.uint32),
                          pending=jnp.zeros_like(S.pending))

    return step


TRACE_FIELDS = REG_FIELDS + ("ram",) + TIMING_FIELDS


def run(step, S, n: int):
    """`lax.scan` `n` instructions; returns `(final_state, trace)` where
    `trace[field]` has a leading axis of length `n` (state AFTER each step)."""
    def body(s, _):
        s = step(s)
        return s, {k: getattr(s, k) for k in TRACE_FIELDS}
    return jax.lax.scan(body, S, None, length=n)
