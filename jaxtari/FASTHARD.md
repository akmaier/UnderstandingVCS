# FASTHARD — a jit/vmap-able full-system hard machine for jaxtari

Status: started 2026-12-02 (todo.md section 4). Owner: the first laptop's session.

## Why

The boundary-term gradients (todo.md section 3) need many short counterfactual
rollouts: from a recorded hard state, flip one decision (a branch or a computed
address) and run the full system for H frames. All flips are independent, so they are
a batch: `vmap` over a compiled `lax.scan`, the regime in which jaxtari's soft CPU core
reaches ~3M instructions/s on a GPU. Today that is impossible on the full system:

| Piece | Today (eager reference) | Why `jax.jit` fails |
|---|---|---|
| Cart (`cart/system.py`) | mutable Python class; bank state, SC RAM as `bytearray` | not a pytree; hotspot side effects by mutation |
| Bus (`bus/system.py`) | NamedTuple with Python-int counters (`data_bus_state`, `pending_tia_cycles`) | Python control flow on their values |
| TIA (`tia/system.py`, 2,414 lines) | Python ints/bools, lists and sets for object pixels and collisions | ~216 `int()`/`bool()`/NumPy conversions |
| CPU (`cpu/m6502.py`, `addressing.py`) | Python dispatch, `int()` on operands | value-dependent Python branches |
| Frame loop (`run_until_frame`) | Python loop with `int(frame)` test | data-dependent loop length |

The eager machine stays the reference (it is bit-exact on 64/64 games). FASTHARD is a
new, separate engine in `jaxtari/jaxtari/fast/` validated against it.

## Design

- **State is arrays only.** One NamedTuple `FastState` of fixed-shape integer arrays
  (uint8 RAM/registers, int32 counters, the framebuffer as uint8[210,160]); no Python
  scalars, no mutation. `jit`, `vmap` and `lax.scan` work by construction.
- **The ROM and mapper kind are static.** Built once per ROM: the step function closes
  over the ROM array and the Python mapper kind (2K/4K/F8/F6/F4/SC/E0/FE), so mapper
  logic is specialised at trace time; bank indices and SC RAM are state arrays.
- **CPU:** one `lax.switch` over the 256 opcodes (illegal opcodes the reference
  implements included; others = KIL/NOP as in the reference). Addressing modes as
  small pure helpers. Exact integer arithmetic (uint8 wrap, BCD for ADC/SBC as in the
  reference), cycle counts including page-cross and branch penalties.
- **Bus ops at cycle precision.** The reference flushes the TIA before each TIA
  *write* at the exact sub-instruction cycle (`pending_tia_cycles`). FASTHARD keeps the
  same model: every bus op returns (value, state) and bumps the cycle counter; a TIA
  write first advances the TIA to that cycle. Reads are not flushed (as reference).
- **TIA, event-driven and vectorised.** Rendering only advances on TIA writes,
  WSYNC and end of instruction. Advancing from colour clock c0 to c1 renders the span
  with vector ops over the 228 clocks of a scanline under a mask [c0, c1) (playfield,
  players with NUSIZ copies, missiles, ball, priorities, VDEL, HMOVE blanks), and ORs
  collision bits for the span. No per-clock Python loop; spans crossing a scanline
  end are split with a fixed small number of iterations (`lax.while_loop` bounded by
  the instruction's cycles). Delay tables (`_poke_activation_delay`,
  `_pf_dynamic_delay`, HMOVE motion) become lookup arrays.
- **RIOT:** timer, prescaler, interrupt flag, SWCHA/SWCHB/INPT ports as arrays.
- **Frame loop:** `run_until_frame` = `lax.while_loop` until the frame counter
  changes or 25,000 instructions (xitari's budget), with the buffer swap as in the
  reference. An env step (action -> ports, frame skip as the conformance harness)
  wraps it.
- **Outputs for the boundary term:** RAM after each frame and a per-frame screen
  hash or the framebuffer, plus a "flip" entry point: start from a `FastState`
  (converted from an eager `Console` by `from_console`) with the PC or an address
  overridden for one instruction.

## Stages (each one committed with its own bit-exactness test)

1. **CPU + RAM + ROM (4K/2K) + RIOT timer, TIA as timing only** (scanline/cycle
   counters, WSYNC, VSYNC frame counter; no rendering). Test: per-instruction
   registers + RAM equal to `_hard_step_record` of the eager machine over the first
   N thousand instructions of several 4K games, under `jit`.
2. **All mappers** (F8/F6/F4, SC RAM, E0, FE) — test on one game per mapper.
3. **TIA rendering + collisions + inputs** — test: framebuffer and RAM equal to the
   eager machine on the PXC-S games; then the RAM (30 frames) and screen (60 frames)
   sweeps over 64 games with the existing harness (cluster or second MacBook).
4. **`vmap` + `scan` throughput and the flip API**; `from_console` round-trip test;
   batched flip rollouts for the boundary term; GPU throughput on the cluster.

Gotchas to carry over (see bug_fix_log.md): the Superchip RAM LCG init, the
per-game HMOVE-blank flag, `buffer_swap_pending` / partial (grey) frames, E0
signatures, the FE A13 banking, the WSYNC/cycle accounting at the write cycle.
