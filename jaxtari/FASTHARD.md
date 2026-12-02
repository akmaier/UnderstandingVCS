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

## Stage 1 results (2026-12-02)

Code: `jaxtari/jaxtari/fast/` — `state.py` (`FastState`, `from_console`, `to_ram`,
`to_regs`), `bus.py`, `riot.py`, `tia_timing.py`, `cpu.py`, `step.py`
(`make_step(rom, kind) -> step(state) -> state`, `run(step, state, n)` = `lax.scan`
with a per-instruction trace). The eager engine is unchanged and is the reference.

**Dispatch deviates from "one 256-way switch":** the CPU is a `lax.switch` over the
11 operand-resolve kinds followed by a `lax.switch` over 13 instruction classes
(read / store / RMW / implied / branch / JMP / JSR / RTS / push / pull / BRK / RTI /
stub); the per-mnemonic result inside a class is an element-wise select. Reason:
under `vmap` a switch with a batched index evaluates *every* branch, so 11 + 13
branches cost far less than 256. The opcode set, modes and base cycles are read
from the eager tables (`cpu/m6502.py::OPCODES`, `cpu/tables.py`), so exactly the
reference opcodes are implemented; every other opcode is the reference stub
(PC += 1, cycles += base, only the opcode fetch on the bus, P untouched).

**Bit-exactness test** (`jaxtari/tests/test_fast_stage1.py`): boot as
`record_scene.py` (conformance RomSettings, `reset(boot_noop_steps=60,
boot_reset_steps=4)`), `from_console`, then N = 20,000 instructions of the eager
`console_step` vs a jitted `lax.scan` of the FASTHARD step; A, X, Y, SP, PC, P,
cycles, all 128 RAM bytes, scanline_cycle, color_clock, scanline and frame are
compared after every instruction. Plus a `vmap`-over-4-RAM-variants == 4 separate
runs test (3,000 instructions, pong from power-on reset).

| game | cart | N | result |
|---|---|---|---|
| pong | 2K | 20,000 | bit-exact every instruction |
| breakout | 2K | 20,000 | bit-exact every instruction |
| freeway | 2K | 20,000 | bit-exact every instruction |
| space_invaders | 4K | 20,000 | bit-exact every instruction |
| seaquest | 4K | 2,179 bit-exact, then a stub divergence | instruction 2180: `BIT $03` (CXP1FB) at PC $F3A7, scanline 114; the eager renderer has latched a P1-ball collision (D6 → V), the stage-1 latch is 0 → P fast $35 vs eager $75. Pinned in the test (`KNOWN_STUB_DIVERGENCE`); closes with stage 3. |

`vmap` over 4 RAM variants == 4 separate runs: passes (all trace fields, 3,000
instructions). Full file with cached boots: 6 passed in 18.6 s (first, uncached
run: 36 min 52 s, almost all eager boots).

The eager boot renders 64 frames and takes ~7 min per game on this laptop (pong:
416 s measured), so the test caches the booted `FastState` and the eager trace in
`jaxtari/.pytest_cache/d/fasthard_stage1/`, keyed by ROM hash, N and a hash of the
eager sources. Run it serially: `cd jaxtari && .venv/bin/python -m pytest -n 0
tests/test_fast_stage1.py` (the repo's `addopts` has `-n auto`).

**Throughput** (this laptop, CPU, `JAX_PLATFORMS=cpu`, pong in-game state, jitted
`lax.scan`, best of 3 after compile; eager `console_step` measured at ~1,100
instructions/s):

| batch | steps per lane | wall (best of 3) | instructions/s total | per lane | compile + first run |
|---|---|---|---|---|---|
| 1 | 200,000 | 1.108 s | 180,472 | 180,472 | 3.2 s |
| 64 (`vmap`) | 20,000 | 4.361 s | 293,544 | 4,587 | 13.8 s |

(Apple M3 Pro, one process.) `jit` on one lane is ~160x the eager engine. `vmap`
gains only 1.6x over batch 1 on CPU, because a batched `lax.switch` evaluates all
11 + 13 branches and threads the full state through each select. For the stage 4
GPU batch, the plan is a branch-free micro-op form (a fixed sequence of K generic
bus-op slots decoded from per-opcode tables) or splitting the state so that the
selects only touch the fields a branch writes.

**What is stubbed in stage 1** (all render-dependent):
- *Collision latches* (`CXM0P..CXPPMM`) hold the value `from_console` copied and are
  cleared only by CXCLR. The eager machine ORs in what its renderer detects at the
  end of each scanline and in the partial-scanline catch-up on a CXxx read. A game
  whose collision reads differ would diverge (none did in the tested windows).
- *TIA register file and render state*: no `registers`, `pending_writes`, object
  positions, HMOVE / motion, VDEL shadows, Cosmic-Ark / RESMP / RESxx hacks,
  framebuffer, `framebuffer_prev`, `vblank_d1_carry`, `last_hmove_clock`. Writes to
  those registers only count their bus cycle and set `data_bus` (and still trigger
  the poke-time max-scanlines cutoff, which applies to every TIA write).
- *Inputs are frozen*: SWCHA/SWCHB inputs, INPT and the paddle dump-pot thresholds
  (`paddle_needed = int(1.6*r*0.01e-6*1.19e6)`, precomputed in `from_console`) come
  from the converted console; no action application.
- Integer widths: `cycles`, `total_cycles`, RIOT stamps are uint32 (the eager
  `cycles` is already uint32 without x64); the dump-pot compare is exact while
  `total_cycles - dump_disabled_cycle < 2**31`.
- No `run_until_frame` (frame loop, 25,000-instruction budget, buffer swap):
  `buffer_swap_pending` is tracked but nothing consumes it.

**Stage 2 must add:** bank state as arrays (F8/F6/F4 hotspots on any access incl.
dummy reads, SC RAM with the LCG init and its read/write windows, E0 slices, FE
A13 from the *unmasked* address — the eager bus passes the full address to
`cart_peek`), `cart_reset` semantics in conversion.
## Stage 2 results (2026-12-02)

Code: `jaxtari/jaxtari/fast/cart.py` (new) ports `cart/system.py` `cart_peek` /
`cart_poke` as a static per-kind mapper `(read, write)`; `FastState` gains `bank`
(int32), `slices` (int32[3], E0) and `sc_ram` (uint8[128]), present for every kind
(fixed shapes), copied from the eager `Cart` by `from_console`. The fast bus applies
the mapper updates only to cart-decoded accesses and, like the eager bus, passes the
un-masked address on reads (FE banks on A13) and the 13-bit one on writes. The CPU
bus-op sequence was already identical to eager, so hotspots fire on exactly the
eager accesses: dummy reads (wrong-page, JSR/RTS/PLA discards, branch prefetch,
store's unconditional wrong-page read) and the RMW read + double write. Not on the
`zp,X`/`zp,Y` cycle-3 dummy read: eager counts it with `pending_tick` and does no
bus access (it cannot reach the cart anyway, the address is zero page).

Test: `jaxtari/tests/test_fast_stage2.py` (26 tests; 1 min 46 s with cached boots,
5 eager boots ~7-8 min each on the first run):

| test | kinds | N | result |
|---|---|---|---|
| random cart bus ops (reads/writes biased to hotspots and SC windows, random A13-A15) | all 10: 2K 4K F8 F6 F4 F8SC F6SC F4SC E0 FE | 4,000 ops each | value, data bus, bank, slices, SC RAM equal after every op |
| synthetic bank-switching program from `console_reset` | all 10 | 4,000 instructions each | bit-exact every instruction (regs, cycles, RAM, TIA timing, bank, slices, SC RAM); bank changes and SC RAM writes asserted to happen |
| ms_pacman | F8 | 20,000 | bit-exact every instruction |
| road_runner | F6 | 20,000 | bit-exact every instruction |
| elevator_action | F8SC | 20,000 | bit-exact every instruction (incl. the LCG-initialised SC RAM) |
| montezuma_revenge | E0 | 20,000 | bit-exact every instruction |
| robotank (only FE ROM) | FE | 5,710 bit-exact, then a stub divergence | instruction 5711: `LDA $04` (CXM0FB) at PC $F618, scanline 10; the eager renderer has latched an M0-playfield collision (D7), the stub latch is 0 → A fast $04 vs eager $84. Pinned (`KNOWN_STUB_DIVERGENCE`). With the latch injected at each collision read (6 reads: CXM0FB at $F618 and CXP0FB at $F641, once per frame) the run is bit-exact to 20,000 incl. the bank state (`test_robotank_clean_with_collision_reads_injected`). Closes with stage 3. |

The 64 sweep ROMs contain no F4, F6SC or F4SC cart (F8 17, F6 3, F8SC 1, E0 3, FE 1,
4K 30, 2K 9), so those three are covered by the bus-op and synthetic-program tests
only. A deliberate mutation (switch the bank before the read instead of after) fails
6 of the 20 bus-op / synthetic tests. Stage 1 after the change: 6/6 pass (old stage-1
caches lack the mapper fields; the loader fills the 2K/4K power-on defaults).

**Stage 3 must add:** the TIA register file with deferred `pending_writes`
(activation clocks, sorted drain), rendering + collisions (incl. the CXxx
partial-scanline catch-up at `color_clock + pending*3`, skipped in VBLANK),
HMOVE/RES*/RESMP and the xitari position hacks, `run_until_frame` with the
budget and the buffer swap, and the env-step action → ports/paddle path.
