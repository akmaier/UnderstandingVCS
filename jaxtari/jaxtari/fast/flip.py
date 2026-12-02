"""FASTHARD stage 4 — batched flip rollouts for the boundary term.

    flip = make_flip_rollouts(rom, kind, cfg, horizon=H, mode="hash")
    out = flip(S, kinds, values, at)          # jit-able

Semantics are those of `tools/p1_gradient_calibration/flip_runs.jl` /
`flip_core.jl` (BOUNDARY.md): from the hard state `S` (between instructions,
at a frame boundary unless `start` is given) every flip lane runs NOOP frames;
its instruction number `at` (counted from `S`, 0 = the next instruction)
executes with one decision flipped:

    1 branch flip   P := value for that instruction, then P restored
    2 control flow  run it, then PC := value
    3 moved X       X := value for that instruction, then X restored
    4 moved Y       Y := value for that instruction, then Y restored

and the lane continues to the end of frame H. One unflipped base lane per
input state runs alongside. Returns
    base_ram    uint8[Bs, H, 128]   RAM after each frame, unflipped
    ram         uint8[F, H, 128]    RAM after each frame, flipped
    changed     bool[F, H]          visible screen differs from the base at that
                                    frame (flip_runs.jl `vis`; via 64-bit screen
                                    hashes of the cropped screen)
    base_hash / screen_hash, instructions (per frame), base_instructions.
Frames before the flip frame equal the base by construction (flip_runs.jl copies
them). `S` is one FastState (Bs = 1, broadcast to all F flips) or a batch of F
states (Bs = F, one base lane each), e.g. mid-frame snapshots with
`start=(fstart, k0)` as in `batch.make_batched_rollout`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxtari.fast.batch import make_batched_rollout

K_BRANCH, K_PC, K_X, K_Y = 1, 2, 3, 4


def make_flip_rollouts(rom, kind: int, cfg, horizon: int, mode: str = "hash",
                       chunk: int | None = None):
    roll = make_batched_rollout(rom, kind, cfg, mode=mode, chunk=chunk)

    def flip(S, kinds, values, at, start=None):
        kinds, values, at = (jnp.asarray(x, jnp.int32) for x in (kinds, values, at))
        F = kinds.shape[0]
        single = S.A.ndim == 0
        Bs = 1 if single else F
        if single:
            S = jax.tree_util.tree_map(lambda x: x[None], S)
        flipS = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (F,) + x.shape[1:]), S) if single else S
        allS = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), S, flipS)
        zb = jnp.zeros((Bs,), jnp.int32)
        flips = (jnp.concatenate([zb, kinds]), jnp.concatenate([zb, values]),
                 jnp.concatenate([zb, at]))
        if start is not None:
            fs, k0 = (jnp.asarray(x, jnp.int32).reshape(-1) for x in start)
            fs, k0 = (jnp.broadcast_to(x, (Bs,)) for x in (fs, k0))
            start = (jnp.concatenate([fs, jnp.broadcast_to(fs, (F,))]),
                     jnp.concatenate([k0, jnp.broadcast_to(k0, (F,))]))
        acts = jnp.zeros((Bs + F, horizon), jnp.int32)
        out = roll(allS, acts, flips=flips, start=start)
        bh, fh = out["screen_hash"][:Bs], out["screen_hash"][Bs:]
        base_for_flip = jnp.broadcast_to(bh, (F,) + bh.shape[1:]) if single else bh
        changed = jnp.any(fh != base_for_flip, axis=-1)
        return dict(base_ram=out["ram"][:Bs], ram=out["ram"][Bs:], changed=changed,
                    base_hash=bh, screen_hash=fh, instructions=out["instructions"][Bs:],
                    base_instructions=out["instructions"][:Bs])

    return flip
