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
  `total_cycles - dump_disabled_cycle < 2**31`. Since 2026-12-03 the dump-pot INPT
  read and the VBLANK release stamp use the exact bus-op cycle `total_cycles + pending`
  (as the eager engine since 0b7a390d and jutari Task #98), like the RIOT timer reads.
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

## Stage 3 results (2026-12-02)

Code (all in `jaxtari/jaxtari/fast/`; the eager engine is unchanged):
- `tia.py` — TIA register file + render state as arrays and the render model
  *exactly as eager has it* (which is not "render as the beam goes"):
  a TIA write either applies immediately (HBLANK writes, RESM/RESBL, HMOVE,
  HMCLR, VSYNC, VBLANK, ...) or, for the render registers written in the
  visible region (beam_cc >= 68: PF*, GRP*, ENA*, NUSIZ*, COLU*, CTRLPF,
  REFP*, VDEL*, RESMP*; visible RESP0/1 as pseudo-registers 0x40/0x41 with the
  reset-when +11; the visible VBLANK echo at +1), is queued as
  `(activation_clock, reg, value)` in a fixed-capacity queue (`PW_CAP` = 48,
  insertion order kept, `pw_overflow` flags a drop). A scanline is rendered
  once, when an advance completes it, from the state at that moment
  (immediate writes of the line therefore cover the WHOLE line) with the queued
  writes applied at their clocks: a `lax.while_loop` over the n+1 segments
  between the stably sorted activation clocks; each segment computes the six
  object masks over 160 pixels (playfield via bit tables incl. the latched
  reflect, ball, players with NUSIZ copies/scale/+1 wide offset/REFP/VDEL/
  skip-first, missiles with RESMP hide and Cosmic Ark stretch/blank), composes
  the two priority orders and score mode, blanks HMOVE-comb / per-pixel
  VBLANK, and ORs the 15 collision pairs of the segment. Line end: row write
  (if scanline >= YStart), deferred late-HMOVE motion, Cosmic Ark step,
  skip-first reset, VBLANK carry, HMOVE-blank consumption exactly as eager.
  Tables (`ourCompleteMotionTable`, HMOVE-blank cycles, poke delays, PF dynamic
  delay, the 8x160x160 player reset-when table) are generated from the eager
  module, so they cannot drift.
- CXxx reads: eager ORs the collisions of the current line's pixels
  [68, color_clock + pending*3) computed from the CURRENT state without the
  queue (skipped while VBLANK D1). FASTHARD computes that as a per-pixel
  prefix-OR table. Because in every 6502 instruction all reads precede all
  writes, every read of an instruction sees the instruction-start render
  state; the step therefore runs the instruction inside a `lax.while_loop`
  that normally iterates once, and only if a collision read needed the table
  computes it (`lax.cond`) and re-executes the instruction with it.
- `step.py` keeps the two framebuffers out of the CPU's `lax.switch` branches;
  `tia_post_step` is a 2-phase `fori_loop` (instruction cycles, WSYNC stall) so
  the line renderer appears once in the graph (under `lax.cond`).
- `inputs.py` — `apply_action` (joystick nibble + INPT4/5 trigger, or the
  paddle fire bit on SWCHA with SwapPaddles), console switches, and paddles:
  the eager threshold `int(1.6*r*0.01e-6*1.19e6)` is float64, so the left
  paddle is stored as an index into the finite set of resistances reachable
  from the centre (+-23,000, clamped), with the thresholds precomputed by the
  eager expression.
- `frame.py` — `make_frame` (= `run_until_frame`: buffer swap if the last frame
  completed, then a `lax.while_loop` until the frame counter changes or 25,000
  instructions), `make_env_step` (illegal action -> NOOP, paddle update,
  `apply_action`, one frame; reward/terminal not modelled), `EnvConfig` (from
  the RomSettings), `boot` (Python driver over jitted frames reproducing
  `StellaEnvironment.reset` incl. the construction probe, keep-RAM resets with
  the cart's SC RAM kept and bank reset).
- `reference.py` — shared cache of eager boots (pickled `Console`) and eager
  env steps (RAM, full framebuffer, framebuffer_prev, frame, PC) for the tests.

**Tests** (`jaxtari/tests/test_fast_stage3.py`, 27 tests, all pass; serial run
with warm caches ~8 min, dominated by the per-instruction eager recordings that
are cached after the first run):

| test | games | N | result |
|---|---|---|---|
| per instruction, regs + cycles + RAM + TIA timing + mapper state + TIA render state (collision latches, register file, queued-write count, positions, VDEL shadows, HMOVE blank, skip-first, Cosmic Ark line, PF reflect latch, VBLANK carry, INPT) | pong, breakout, freeway (2K), space_invaders, seaquest (4K), ms_pacman (F8), road_runner (F6), elevator_action (F8SC), montezuma_revenge (E0), robotank (FE) | 20,000 instructions each | 10/10 bit-exact every instruction |
| per env step: RAM, full 312x160 framebuffer, framebuffer_prev, frame counter, PC, buffer_swap_pending (jitted `lax.scan` of `env_step` over the fixed action stream) | pong, breakout (paddles; pong SwapPaddles), seaquest, pitfall (starting action), space_invaders, qbert, battle_zone + ms_pacman (HMOVE blanks off), elevator_action, montezuma_revenge, robotank, road_runner | 60 env steps each | 12/12 bit-exact every step |
| FASTHARD boot driver vs eager boot (every FastState field) | pong, pitfall, qbert, elevator_action | 60 NOOP + 4 RESET + starting actions | 4/4 identical |
| vmap over 4 random action streams == 4 separate runs | pong | 6 env steps | pass |

Stage 1/2 pins removed: seaquest (stage 1, was instruction 2180) and robotank
(stage 2, was 5711) now run 20,000 instructions bit-exact; the stage-2
collision-injection workaround test was deleted. Stage 1 6/6 and stage 2 25/25
pass. The stage-1/2 tests now take the booted state from the shared eager boot
cache (`fast/reference.py`); their cached eager traces are reused and
cross-checked against it. qbert's grey (budget) frame does not occur inside the
60-step window (frame counter +1 every step); it is exercised only if it occurs
during the boot, which `test_fast_boot[qbert]` compares.

**xitari sweep script** `tools/fasthard_sweep.py`: FASTHARD boot with the
construction probe + jitted env steps vs `tools/trace_dump` (RAM 30 frames,
screen 60 frames, as `tools/rom_sweep`); no eager stepping, ~20 s per ROM incl.
compile. Run on this laptop for 3 games only: seaquest, pong, pitfall — RAM
0 b/f over 30 frames and screen 0 px over 60 frames on all 3. The 64-ROM run is
for the cluster / second MacBook
(`JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard_sweep.py --out results_fasthard.md`).

**Throughput** (this laptop, Apple M3 Pro, CPU, `JAX_PLATFORMS=cpu`, jitted
`lax.scan` of `env_step` from the eager boot, best of 2 after compile; eager
`StellaEnvironment.step` measured at 5-6.7 s per frame while building the caches):

| game | batch | frames per lane | wall | frames/s total | per lane | compile + first run |
|---|---|---|---|---|---|---|
| seaquest | 1 | 60 | 2.52 s | 23.8 | 23.8 | 7.2 s |
| robotank | 1 | 60 | 2.78 s | 21.6 | 21.6 | 7.6 s |
| seaquest | 64 (`vmap`) | 3 | 46.0 s | 4.2 | 0.07 | 67.8 s |

Batch 1 is ~130x the eager env step. `vmap` on CPU is SLOWER than batch 1:
under `vmap` every `lax.cond` / `lax.switch` becomes a select, so the line
renderer (a while loop over up to n+1 segments of 160-pixel mask work) runs on
every instruction in both post-step phases, the catch-up table and the
re-execution loop run whenever any lane needs them, and the CPU evaluates all
11 + 13 branches. Making the batch fast is stage 4 (render only on the lanes'
line ends by restructuring into per-line work, or a GPU).

**Open problems / limits**
- `pw_overflow`: the queue holds 48 writes per scanline (a line can take at
  most ~30 TIA writes); a drop sets `pw_overflow` (checked in the tests, never
  set). `from_console` rejects a longer eager queue.
- An advance never spans more than one scanline in the eager step
  (instruction <= 8 cycles, WSYNC stall to the line end); FASTHARD renders at
  most one line per advance and would mis-render a multi-line advance (eager
  writes the same row to every completed line).
- Reward / terminal are not modelled in `env_step`; the eager env turns
  `step` into a no-op after a terminal (none in the tested windows; the sweep
  windows were checked non-terminal in the eager sweep).
- The catch-up re-execution relies on "all reads of an instruction precede its
  writes" (true for every opcode the eager CPU implements, incl. JSR/BRK whose
  stack pushes come after their reads).

## Stage 4 (2026-12-02): batching, the flip API, throughput

### Profile of the stage-3 engine under `vmap` (seaquest, M3 Pro CPU, 2,000 instructions)

`tools/fasthard/profile_batch.py` (ablations, instructions/s):

| variant | batch 1 (`jit`) | `vmap` 64, total | ratio |
|---|---|---|---|
| full stage-3 step | 127,008 | 24,555 | 0.19x |
| line renderer replaced by identity | — | 57,011 | |
| CPU + bus only (`exec_instruction`) | 252,304 | 315,652 | 1.25x |

All three parts cost under `vmap`: the CPU evaluates all 11 + 13 switch
branches (each threading the whole state through ~50 bus ops and full-state
selects), the post-step runs the line renderer on every instruction (the
`lax.cond` becomes a select), and the catch-up loop / framebuffer selects add
the rest.

### Redesign (all bit-exact; tests below)

1. **Micro-op CPU** (`fast/cpu.py make_cpu`; the stage 1-3 CPU is kept as
   `make_cpu_switch`). Every opcode is 7 bus slots (fetch + up to 6) described
   by per-opcode tables (slot kind none / tick / read / write / read-if-crossed /
   read-if-branch-taken / read-if-taken-and-page-crossed, address source out of
   21 candidates, read destination, write-value source), built from the same
   classification as the switch CPU; then one element-wise ALU stage. One
   instruction is a straight line of 7 fused bus ops (`bus.access`: both bus
   paths computed, changed fields selected; slots 0-1 never write, so their
   write path is dropped statically). Store / RMW in an indexed mode always
   read the wrong-page address exactly once, so that slot is an unconditional
   read for them. CPU-only seaquest `vmap` 64: 316k -> 502k instr/s total
   (ratio over batch 1 now 20x), but batch 1 under `jit` is ~10x slower than
   the switch CPU (25k vs 252k instr/s), so `make_step` keeps the switch CPU as
   default (`make_step(rom, kind, cpu="micro")` selects the new one).
2. **Explicitly batched engine** (`fast/batch.py make_batched_rollout`).
   Not `vmap(env_step)`: one batch-level `lax.while_loop` over instruction steps;
   every lane runs its own H frames and is frozen when done (per-lane frame
   bookkeeping: instructions in the frame, TIA frame at the frame start, the
   25,000-instruction budget, the next frame's action and buffer swap). The
   rare/expensive parts are real conditionals at batch level:
   - CPU: the micro-op CPU, `vmap`ped;
   - collision catch-up: the re-execution with the prefix table only under
     `lax.cond(any(lane missed))`, selected per lane;
   - line render: only the lanes that complete a line, gathered with
     `jnp.nonzero(need, size=chunk)` into chunks, rendered (`render_line_core`,
     `vmap`), scattered back (a `while_loop` over chunks; zero iterations when
     no lane ends a line); both post-step phases (instruction cycles, WSYNC);
   - framebuffer out of the per-instruction state: rows are scattered into a
     per-lane double buffer `px[B,2,312,160]` plus per-row hashes
     `rh[B,2,312,2]`; a buffer swap flips a per-lane index;
   - frame-end bookkeeping (RAM / screen hash / instruction count per frame,
     next action, swap) under `lax.cond(any(lane ended a frame))`.
   `mode="hash"` drops `px` (RAM + a 64-bit hash of the cropped screen per
   frame, from two independent linear row hashes); `mode="fb"` keeps it, and
   `record_fb=True` returns framebuffer + framebuffer_prev after every frame
   (tests). `unroll=U` runs U instruction steps per outer iteration (exact,
   the step is a no-op for finished lanes).
3. **Flip API** (`fast/flip.py make_flip_rollouts(rom, kind, cfg, horizon)`):
   `flip(S, kinds, values, at, start=None)` — from one FastState (broadcast)
   or a batch of states, lane f executes its instruction number `at[f]` with the
   decision codes of `flip_core.jl` (1 branch: P := value then restored; 2:
   PC := value after; 3/4: X/Y := value then restored), runs NOOP frames to the
   horizon, alongside one unflipped base lane per state. Returns RAM after every
   frame (base and flips), the screen-changed flags per frame (flip_runs.jl
   `vis`, via the screen hashes), screen hashes and instruction counts.

### Tests (all serial, `-n 0`)

- `tests/test_fast_stage4.py` (22 tests):
  - micro CPU == switch CPU after every instruction (registers, cycles, RAM,
    TIA timing, mapper state, TIA render state, data bus, queue contents),
    10 games x 20,000 instructions, all mappers: 10/10;
  - batched engine B=1 vs eager per env step (RAM, full framebuffer,
    framebuffer_prev, 60 steps): pong, breakout, seaquest, pitfall, qbert,
    montezuma_revenge, robotank, elevator_action: 8/8;
  - batched B=8 (random actions per lane, RAM perturbations in 7 lanes, render
    chunk 3 so the compaction loop runs several chunks; fb mode, hash mode with
    unroll 3) == 8 single-lane stage-3 `env_step` scans (RAM, framebuffers,
    screen hash recomputed from the stage-3 framebuffer, instruction counts):
    seaquest, pong 2/2;
  - flip API vs the stage-3 step driven with flip_core.jl semantics (branch,
    PC, X, Y flips at real decision instances, in frames 0-2, H=3, chunk 4):
    RAM per frame + screen-changed flags, seaquest, pong 2/2.
- Against jutari's own flip runs (`tools/fasthard/flip_vs_jutari.py`: a
  flip_runs.jl request written from FASTHARD, f*=30, H=4, 24 decisions of all
  four kinds spread over the frames): flip_runs.jl's state assertion before
  every decision passed; base RAM, flipped RAM after every frame and the `vis`
  flags identical, seaquest 24/24, pong 24/24.
- Stage 1 6/6, stage 2 25/25, stage 3 27/27 unchanged (re-run after the
  stage-4 refactors).

### Throughput, laptop CPU (Apple M3 Pro 6P+6E, JAX 0.10.1 CPU, one process)

B lanes x 2 env steps, per-lane random actions (lanes diverge), best wall after
compile (`tools/fasthard/bench.py`, raw: `tools/fasthard/results/laptop_m3pro_cpu.jsonl`):

| engine | game | mode | B=1 | B=64 | B=256 |
|---|---|---|---|---|---|
| stage-3 `vmap(env_step)` | seaquest | fb | 0.76 f/s | 4.2 f/s | — |
| stage-3 single lane `jit` | seaquest | fb | 23.8 f/s | — | — |
| batched (stage 4) | seaquest | fb | 2.1 f/s | 34.0 f/s | 57.6 f/s (283k instr/s) |
| batched | seaquest | hash | 2.5 | 34.4 | 55.5 (273k) |
| batched | pong | fb | 2.2 | 21.6 | 34.9 (232k) |
| batched | pong | hash | — | — | 33.4 (222k) |
| **jutari** (Julia, HARD), 1 thread | seaquest | fb | **665 f/s (3.27M instr/s)** | | |
| **jutari**, 12 threads | seaquest | fb | **1,929 f/s (9.48M instr/s)** | | |
| jutari, 1 / 12 threads | pong | fb | 537 / 1,644 f/s | | |

(jutari: `tools/fasthard/jutari_flip_bench.jl`, 96 lanes x 40 NOOP frames,
deepcopied lanes with one RAM byte perturbed, the flip_runs.jl frame loop;
julia 1.12.6. jutari's HARD path is ~9x the README's soft-mode 370k instr/s.)
Seaquest ~4,900 instructions per frame, pong ~6,600.

On CPU the batched engine is 8x the stage-3 `vmap` but still ~12x slower than
ONE jutari thread at B=256: batching on the CPU does not pay. Batched ablation
(`profile_batched.py`, B=64): replacing the line renderer by a no-op gains only
25% — CPU/bus slots, timing and state selects dominate. The compiled loop body
is ~616 XLA loop fusions per instruction step (CPU HLO), i.e. on a GPU it will
be launch-bound unless the batch is very large.

### GPU measurement (2026-12-02, LME cluster lme51, 1x GTX 1080 Ti 11 GB, jax 0.10.1)

Jobs 782799 (part a, 16.6 min) and 782800 (part b, 31.1 min) at commit 1e5d702d,
`tools/cluster/fasthard_stage4.sbatch`; raw results in
`tools/fasthard/results/s4_gtx1080ti_{a,b}.jsonl` (2 frames per lane per timed call,
after a compile call of 47-64 s; 118-203 s with unroll 4).

Frames/s, total over the batch (batched engine, device conds, unroll 1):

| batch | seaquest hash | seaquest fb | pong hash | pong fb |
|---:|---:|---:|---:|---:|
| 1 | 0.4 | 0.4 | 0.3 | 0.3 |
| 64 | 35.2 | – | 23.0 | – |
| 256 | 105.6 | 103.2 | 75.4 | 74.5 |
| 1,024 | 294.2 | – | 207.2 | – |
| 4,096 | **655.4** (3.22M instr/s) | 652.5 | **472.1** (3.13M instr/s) | 474.2 |
| 16,384 | out of memory (6.2 GiB allocation) | | | |

Variants (seaquest hash): XLA command buffers for while/cond: no gain (622.1 at
B=4096); `--unroll 4`: 661.1 at B=4096 (+1%); `--no-conds`: worse (338.7 at B=4096,
342.8 with command buffers). The stage-3 `vmap` engine: 10.9 frames/s at B=64.

**Answer: on this GPU, batching does not pay off.** The best GPU result (seaquest
655 frames/s at B=4096) equals jutari on ONE laptop CPU thread (665 frames/s, same
workload) and is 2.9x below jutari on 12 threads (1,929); pong 472 vs 537 / 1,644.
Throughput still grows with B but sub-linearly (B 1,024 -> 4,096: x2.2 for x4 lanes),
and B=16,384 does not fit into 11 GB. Batch 1 is ~0.4 frames/s (launch-bound). Hash
and framebuffer modes cost the same, so memory traffic of the framebuffer is not the
limit; the ~616 kernels per instruction step are. A larger GPU (A6000 48 GB, V100
32 GB) would allow B >= 16,384, but at the observed scaling it would at best reach
a few multiples of one CPU thread. Changing that needs fewer, fatter kernels per
step (packed scalar state, a loop-free renderer, or a custom kernel), not more lanes.

## Kernel reduction: analysis and options (2026-12-02)

Question: how can the number of GPU kernels per emulated instruction be reduced, and
which path should be taken? No GPU was available for this analysis (laptop only, CPU
backend); everything below about the GPU is either the stage-4 measurement above or
marked as an estimate. Tools: `tools/fasthard/kernel_anatomy/` (`anatomy.py` parses the
optimized HLO, `count_dynamic.py` counts how often each while/cond runs, reports
`seaquest_b256_hash*.txt`, `dyn_seaquest_b256.json`).

### 1. Kernel anatomy of one batched instruction step (measured, CPU HLO)

Seaquest, B=256, mode hash, unroll 1, device conds (the configuration of the GPU
table above). Optimized HLO of `jit(roll)`: 1,963 computations, 1,688 fusions in the
module. A "kernel" below is a top-level instruction of a control computation other
than parameter / get-tuple-element / tuple / constant / bitcast; on the XLA GPU backend
each is one thunk (kernel launch, memcpy, or a while/conditional whose predicate is
copied to the host when command buffers are off). Caveat: the GPU compiler's fusion
decisions differ from the CPU's; the GPU HLO could not be produced here. The
stage-4 figure "~616 loop fusions" counted loop fusions only; all thunks are 722.

Static structure of the outer instruction-step `while` (batch.py:294):

| computation | kernels | runs |
|---|---:|---|
| loop condition (`jnp.any(h < horizon)`) | 3 | every step |
| **step body** | **722** | every step |
| catch-up re-execution (`lax.cond`, batch.py:203) | 682 | when any lane reads CXxx mid-line before the table exists |
| line-render chunk loop body (batch.py:156, x2 phases) / its condition | 113 / 2 | per chunk of lanes that end a line / per test |
| segment loop inside `render_line_core` (tia.py:271) / its condition | 91 / 3 | per queued-write segment of the chunk's worst lane |
| frame-end bookkeeping (`lax.cond`, batch.py:256) true / false | 16 / 4 | when any lane ends a frame / otherwise |

Dynamic counts (`count_dynamic.py`, seaquest B=256, 2 frames, 9,830 steps; the lanes
start from one state, like the GPU benchmark and the flip runs, and stay nearly in
lockstep): render chunks 2,874 (0.29 per step, 1.93 segments each), catch-up redo 48
(0.5 % of steps), frame ends 5. **Kernels launched per instruction step ≈ 824**
(725 loop + body, 91 render, 3 redo, 4 frame end) and **≈ 6.1 host-synchronised
predicates per step** (outer loop, 2 render-loop tests, 2 conds, extra loop
iterations).

The 722 body kernels by category (innermost source frame of the fusion root;
fusions merge ops from several lines, so the attribution is approximate):

| category | kernels | source | inherent? |
|---|---:|---|---|
| TIA write render effects in the 5 write-capable slots (per slot 9 dynamic-update-slices: register file x6 incl. HMCLR, queue `pw_act/reg/val` x3; `RESET_WHEN_T` / `MOTION_T` gathers, HMOVE, RES*, VDEL shadow `max` reduce) | 206 (60 elementwise, 60 gather, 45 DUS, 20 scatter, 11 reduce, 10 concat) | tia.py:337-466 `tia_write_render_fields` via bus.py:80 `poke` | avoidable: ~41 kernels per write slot for an effect that only TIA writes need (≈ 1 in 8 instructions) |
| CPU decode / address candidates / ALU selects | 162 (112 elementwise, 25 reduce, 17 gather, 8 concat) | cpu.py:575-702 (`derived` 598, `cands` stack 617-624, `wv` select 628, ALU 644-701) | partly: decode-table gathers are per-instruction inherent; the 21-way `cands[addrs[s]]` gather and per-slot selects are layout artefacts |
| per-slot select of every changed state field (`jnp.where(is_wr, w, jnp.where(is_rd, r, a))` over ~45 fields) | 83 | bus.py:105-111 `access` | avoidable (packing; one select of one array) |
| per-lane select of the whole state (`_tree_where(active, S1, S)`) | 76 | batch.py:79-83, called at 226 | avoidable (one select per packed array) |
| XLA-inserted copies / broadcasts (loop-carry copies of ~75 state arrays) | 67 (55 copy) | no source | avoidable (fewer, larger carried arrays) |
| TIA register read (collision/INPT/paddle gathers, driven mask) | 35 (gather) | tia_timing.py:111-129 `tia_read`, x7 slots | partly inherent (a read is a gather), 7x because every slot may read |
| bus region decode, RAM read (gather) / write (scatter) | 22 | bus.py:41-84 | **inherent**: RAM is the one true data dependence between slots |
| TIA write timing (VSYNC gate, WSYNC, VBLANK, CXCLR) | 15 | tia_timing.py:131-176 | small |
| RIOT read / write | 14 | riot.py | small |
| batch bookkeeping (flip, active, counters) + 2 conds + 2 render whiles | 20 | batch.py:182-257 | control flow is avoidable (see below) |
| TIA timing advance | 10 | tia_timing.py:51-74 `advance_timing` | small |
| ROM fetch (cart mapper gather) | 7 | cart.py:79, one per slot | **inherent** (one gather per bus read) |
| collision catch-up lookup | 5 | tia_timing.py:93-108 | small |

What is inherent: within one instruction the bus slots are data dependent (the
operand bytes from slots 1-2 form the pointer that slot 3-4 read, whose value is the
address/operand of the next), so a straight-line XLA graph needs about one dependent
gather "level" per read slot: ~7 levels per instruction (opcode, 2 operand bytes, 2
pointer bytes, data, wrong-page/branch dummy). Everything else (the ~45 state fields
selected per slot, the 206 write-effect kernels, the whole-state selects, the copies)
is a consequence of the state layout (75 separate arrays) and of evaluating every
effect in every slot.

**Memory traffic and what bounds the GPU (estimate from the HLO + measurement).**
The per-lane state is 1,123 bytes (64 scalar fields + RAM, SC RAM, TIA registers, the
48-entry write queue). The 722 body kernels read and write ~25.7 MB at B=256 (operand +
result shapes, indexed operands capped at their result size) = **~100 KB per lane per
step, ~90x the state**: XLA's CPU fusions take up to ~145 state arrays as parameters
and many are re-read by several fusions. A two-term model fits the GTX 1080 Ti
measurement: time per step = a fixed ~0.47 ms (B=1 measured: 0.47 ms seaquest,
0.48 ms pong; the launch + host-sync floor of ~824 kernels and ~6 predicate syncs)
+ traffic / 484 GB/s (1080 Ti peak):

| B | predicted ms/step | measured ms/step (seaquest hash) |
|---:|---:|---:|
| 256 | 0.52 | 0.49 |
| 1,024 | 0.68 | 0.71 |
| 4,096 | 1.32 | 1.27 |
| 4,096, `--no-conds` (catch-up table every step: 287 KB/lane/step, 778 kernels) | 2.84 (0.415 + 2.42) | 2.46 |

So the engine is **launch/sync-bound up to B≈1k and bandwidth-bound by unfused state
traffic beyond** — which is why throughput grows sub-linearly from 1,024 to 4,096 and
why removing the conds (fewer syncs, but more bytes) was slower. Both terms come from
the same cause (many small kernels each streaming many state arrays). Consequence for
any XLA-level fix: it must cut the *bytes per lane per step*, not only the kernel
count; and the fixed term caps the batch at ≤ ~2,100 steps/s, i.e. even with zero
traffic B=4,096 would give ≤ 8.7M instr/s (still below jutari's 9.5M on 12 threads).

**The B=16,384 out-of-memory is not the step.** `memory_analysis()` at B=256: 211 MB
temp, of which 204 MB is ONE buffer: the initial row hash in `roll`
(batch.py:272, `vmap(vmap(vmap(row_hash)))` over both framebuffers) materialises
u32[B, 2, 312, 2, 160] (798 KB per lane) before the sum. The GPU's 6.17 GiB allocation
at B=16,384 is 404,352 B/lane = u32[2,312,160] (399,360 B) + u32[2,312,2] (4,992 B)
exactly, i.e. the same row-hash computation in the GPU's fusion layout. Without it
the step's temporaries are ~27 KB per lane (~0.45 GB at B=16,384), so B=16k-64k fits
on 11 GB once the initial hashes are computed without the broadcast product (e.g.
`lax.map` over rows or an integer matmul). (Engine issue; logged in bug_fix_log.md.)

### 2. Options (estimates unless marked measured)

Baseline (measured, GTX 1080 Ti, seaquest hash, B=4,096): 1.27 ms per step = 0.47 ms
fixed + ~0.8 ms state traffic; 3.2M instr/s. The bar: jutari HARD 3.3M instr/s per
laptop thread, 9.5M on 12 threads. Kernel counts are per instruction step (body +
dynamic share of render/conds, ~824 today).

**(a) State packing** — all ~64 scalar fields in one int32[B, K] (K = 64), plus RAM,
TIA registers and the write queue as a few int32 arrays. Removes the per-field
selects: `bus.access` (83 → ~7, one select per slot on the packed array),
`_tree_where` (76 → ~5), most loop-carry copies (55 → ~5). The 206 write-effect and
162 CPU kernels stay. Estimate: **~824 → ~600 kernels**; traffic falls less than
the count suggests, because every remaining fusion that touches any scalar field now
streams the whole 256-byte row: ~2x less traffic (estimate). Expected: fixed term
-25 %, bandwidth term ~/2 → **~1.5-1.8x** at B=4,096. Effort: medium (the state
NamedTuple is used everywhere; `pack`/`unpack` at the CPU boundary is the low-risk
form, which `tools/fasthard/pallas_proto/cpu_kernel.py pack` already does).

**(b) Restructure the bus slots** — keep the 7 slot *reads* (they form the inherent
dependence chain: opcode → operand bytes → pointer bytes → data), but take every
*write* out of the slot loop: a slot only records (address, value, bus-cycle index)
in at most 3 write records (the most an opcode does: BRK/JSR push 2-3 bytes, RMW
writes twice; page-1 stack writes can hit the TIA mirror, so they must go through
the same epilogue), then ONE fused epilogue applies RAM scatter + TIA write effects
(at the recorded beam clock) + RIOT writes. TIA/RIOT/collision reads likewise only
in the slots that can read those regions (statically: slot 0 never reads TIA/RIOT
in real code but must stay general; a per-slot "can read I/O" table from the opcode
classes cuts reads in pointer slots). Estimate: write effects 206 → ~60-80 (3
records instead of 5 slots), CPU decode/selects 162 → ~100 (address candidates
selected once per slot from a packed array), I/O reads 35+22+14 → ~40. With (a):
**~824 → ~300 kernels per step**, traffic ~4-5x lower (≈20-25 KB/lane/step).
Expected: fixed ~0.2 ms + B=4,096 traffic ~0.2 ms → ~0.4 ms/step → **~3x**
(~2,000 seaquest frames/s at B=4,096, ~10M instr/s); after the OOM fix B=16,384
→ ~1 ms/step, ~16M instr/s (all estimates). Effort: large (the write-effect
ordering inside an instruction is exactly what the eager per-instruction tests
gate; RMW double writes to TIA and WSYNC timing must keep their cycle).

**(c) Renderer / host conditionals** — the renderer is already a once-per-line,
lanes-compacted pass (measured: 0.29 chunks per step, ~91 kernels per step = 11 %
of the launches). Removing the per-step `jnp.any` conds was measured *worse*
(`--no-conds`, 2.46 vs 1.27 ms at B=4,096) because it trades ~6 host syncs for the
catch-up table on every lane (287 vs 100 KB/lane/step); command buffers (which
remove the host syncs of while/cond) measured no gain. Remaining upside: a render
loop with a fixed iteration count per chunk (no segment while: ~3 syncs fewer) and
fewer, larger chunks. Estimate: **≤ 10-15 %**. Not worth doing alone.

**Ceiling of the XLA path (a)+(b)+(c)**: ~3x today, i.e. ~1x jutari on 12 laptop
threads at B=4-16k on the 1080 Ti (estimate). The fixed per-step cost (one launch
per kernel, ≥ 1 host sync per while iteration) does not go below ~0.1-0.2 ms with
~300 kernels, so a step of B lanes is bounded by ~5-10k steps/s whatever B is.

**(d) One Pallas kernel per block of lanes** (Triton backend). Each program instance
holds L lanes (a vector per state field, RAM as an [L,128] block) and runs N
instructions (or a whole frame) in a `fori_loop`; nothing leaves the kernel between
instructions. Kernels per instruction: **1/N** (one launch per call). Memory traffic
per instruction: only ROM / table loads (cache-resident) — the state stays in
registers / spilled local memory. The work per lane-instruction is the same
branch-free micro-op step as today (~7 slots, all paths evaluated as selects), so
**there is no warp divergence in this design**: lanes are vector elements, every
lane pays for all slots (the cost the XLA engine already pays), and different
opcodes per lane cost nothing extra. The cost model becomes compute: ~7 slots x
(RAM one-hot read + write over 128 bytes ≈ 256 int ops + ~150 ops of decode/I/O)
+ ~300 ALU ops ≈ 3,000 int32 ops per lane-instruction (estimate); the 1080 Ti does
~11 T int32 ops/s peak (3,584 cores x 1.58 GHz x 2), so the compute ceiling is
~1-3 G instr/s and realistically (register spills of the [L,128] RAM block,
occupancy) one to two orders of magnitude lower: **~30-300M instr/s, i.e. 10-100x
today and 3-30x jutari on 12 threads** (estimate; the first GPU run decides). A
cheaper RAM access than one-hot (per-lane pointer loads/stores into a global or
scratch RAM array, which Triton supports) is the first thing to benchmark. The TIA
render effects and the line renderer would go into the same kernel (write effects
as selects; the line render as an [L,160] tensor op at each lane's line end, i.e.
evaluated for all L lanes whenever any lane in the block ends a line — the same
select cost the XLA engine pays under `vmap`, ~1 in 20 instructions).

**CuLE (Dalton, Frosio, Garland, NeurIPS 2020; arXiv:1907.08467, read for this
section)**: CUDA port of ALE, *one thread per emulator* ("a 1-to-1 mapping between
threads and emulators is not the most computationally efficient way ... but it makes
the implementation relatively straightforward"). Two kernels per step: a CPU kernel
(loads the 128 B RAM and CPU state from global memory, ROM in constant memory,
executes instructions, stores state back, and appends the TIA writes to a "TIA
instruction buffer"), then a TIA kernel that replays that buffer and renders the
160x210 frame (only for the frames the RL wrapper uses). Reported throughput
(System I: Titan V, Table 1 / Section 4): emulation only **41K-155K frames/s**,
median ~64K at 4,096 environments; Riverraid 155K, UpNDown 41K (raw frames, not
frame-skipped). Divergence (their Fig. 3, 512 environments starting from one state):
FPS drops as the environments decorrelate, **"divergence can reduce FPS by 30% in the
worst case"**, against the 1/32 (~3 %) of complete per-warp divergence. Our paper cites CuLE as
not bit-exact; the pages read (1-6) make no exactness claim either way. CuLE does not
report instructions/s.
At ~3-6k instructions per frame (FASTHARD: seaquest 4,900, pong 6,600) CuLE's frame
rates correspond to roughly 0.2-0.9 G instr/s on a Titan V (my conversion, an
estimate), i.e. **two orders of magnitude above** the stage-4 XLA engine on a 1080 Ti.

**(e) Custom CUDA kernel via the JAX FFI** — CuLE's design: one thread per lane, a
real `switch` on the opcode, RAM in shared memory (128 B x 128 lanes = 16 KB per
block), state in registers. Per-lane work is ~5-10x smaller than the branch-free
micro-op step (only the opcode's own bus ops run), at the cost of warp divergence
(CuLE: ≤ 30 % loss; flip rollouts start from one state and differ by one decision,
so they are close to CuLE's correlated start). Kernels per instruction: 1/N, like (d).
Expected: CuLE-class, ~0.1-1 G instr/s (estimate from CuLE). Effort: largest — a
second implementation of CPU + RIOT + TIA (incl. the eager render model with queued
writes, collisions and the xitari hacks) in C++/CUDA, a build on the cluster (nvcc +
the XLA FFI headers), and the per-instruction bit-exactness gates rewired to it.

### 3. Feasibility prototype for (d): `tools/fasthard/pallas_proto/` (measured, CPU only)

`cpu_kernel.py`: one `pallas_call`, grid over blocks of L lanes; each program
instance loads its lanes' packed state (int32[L, 64] scalar fields with the uint32
counters bit-cast, RAM int32[L,128], TIA read-side arrays int32[L,32]) and runs N
instructions in a `lax.fori_loop`, then stores the state. Scope = stage-1 semantics:
the stage-4 table-driven micro-op CPU (same decode tables as `fast/cpu.py make_cpu`)
+ 2K/4K ROM + RIOT timer/ports + TIA timing (cycle/colour-clock/scanline/frame
counters, WSYNC stall, VSYNC hold gate, max-scanline cutoff, VBLANK and dump-pot
edges, CXCLR) and TIA reads with held collision latches; no rendering and no
render-side write effects. Per-lane RAM reads/writes are one-hot selects/reductions
over the 128 bytes; ROM and decode-table accesses are indexed loads from input refs.

`check.py` (interpret=True on the CPU) vs the FASTHARD engine
(`make_step(rom, kind, cpu="micro")`, vmapped `lax.scan`), comparing PC, A, X, Y,
SP, P, cycles, scanline, frame and a RAM hash after **every** instruction, plus all
RAM bytes at the end; 8 lanes, lanes 1-7 with one RAM byte perturbed (different code
paths per lane):

| game | cart | instructions x lanes | result |
|---|---|---|---|
| pong | 2K | 20,000 x 8 | bit-exact, all lanes, every instruction |
| space_invaders | 4K | 20,000 x 8 | bit-exact, all lanes, every instruction |

(`check_pong.json`, `check_space_invaders.json`.) Stage-1 semantics suffice here
because these windows read no render-dependent collision bit (as in the stage-1 test).

`lower_for_gpu.py`: lowering for a GPU **without a device** (`jax.export(...,
platforms=["cuda"])`, Triton backend): the kernel lowers to Triton IR as ONE
`__gpu$xla.gpu.triton` custom call whose size does not depend on N (TTIR ~334k
chars of bytecode, same for N = 4 and N = 64). It was not compiled to PTX or run
(no GPU, no cluster submission). What had to change for Triton (what blocks a
straight port of the engine code):
- every array shape must be a power of 2 (field count 38 → 64, table width 33 → 64,
  trace width 10 → 16);
- no `jnp.select` (it lowers to a many-way `stack` + `argmax`; Triton supports only
  2-way stack) — nested `jnp.where` instead; the engine's `shift_ops` was copied with
  that change; no `jnp.stack` of more than 2 arrays (state written column by column);
- no array constants captured by the kernel (`_BR_FLAG_M`, `_FLAG_OF_M`, `_SHIFT`,
  `_DRIVEN_MASK`, the decode tables): tables are kernel inputs, small ones become
  `where` chains;
- uint8 avoided entirely (everything int32; uint32 counters as bit-cast int32 with
  uint32 arithmetic where the RIOT model needs the wrap) — so uint8 support was not
  tested;
- loops (`fori_loop`), dynamic per-lane loads (`rom_ref[idx]`, `tab_ref[op, col]`),
  bit-casts, integer division/modulo all lowered.
Mosaic GPU was not tried (its Python package needs `absl`, not installed). The
render side (queued writes, `argsort` of the write queue, the 160-pixel masks) is
not in the prototype; `argsort` would have to become a fixed insertion order or a
sorting network in Triton.

`bench_gpu.py` (written, not run) is the first GPU measurement: B lanes x N
instructions, `trace=False`, instructions/s for L lanes per block and num_warps.

### 4. Recommendation

**Take option (d), the Pallas/Triton block-of-lanes kernel, staged, and do not
invest further in the XLA-graph restructuring (a)-(c).**

Reasons (facts first): the stage-4 engine is bound by ~824 launches + ~6 host syncs
per step (fixed 0.47 ms) and by ~100 KB of state traffic per lane per step
(measured HLO + the model that reproduces the 1080 Ti times); (a)+(b) attack both
but leave a launch-bound floor, estimated ceiling ~3x (≈ jutari on 12 laptop
threads) for a large refactor of the bit-exact bus. (d) removes both terms (1/N
launches, state stays on chip), needs no new language or build, reuses the
decode tables and ALU code, and the prototype shows it is expressible and bit-exact
for the CPU/RIOT/timing core (pong, space_invaders 20k x 8). CuLE shows the class of
throughput a fused kernel reaches on a GPU (41K-155K frames/s on a Titan V,
measured by its authors). (e) has the best per-lane efficiency (no select-all-slots
overhead) but is a second full implementation in CUDA; keep it as the fallback if
(d)'s branch-free per-lane cost or register spilling of the RAM block turns out to
dominate.

Plan and expected outcome (estimates):
1. *Now, minutes:* fix the initial row-hash allocation in `batch.py roll` (unblocks
   B ≥ 16k for the current engine; not a speedup per lane).
2. *GPU run of `bench_gpu.py`* (CPU core only, pong): instructions/s vs B, L, num_warps,
   one-hot RAM vs pointer-load RAM. Go/no-go: ≥ 30M instr/s (3x jutari on 12 threads)
   on the 1080 Ti. Effort: hours.
3. *Port the TIA write effects and the collision catch-up into the kernel* (selects,
   as in `tia_write_render_fields`; the queue as fixed arrays), gate with the stage-1/3
   per-instruction tests in interpret mode. Effort: days.
4. *Port the line renderer* (an [L,160] block op at line ends, writes in queue order
   without `argsort`) and the frame/flip bookkeeping; gate with the stage-4 batched
   and flip tests. Effort: days to a week.
Expected speedup of the finished (d) over the stage-4 GPU engine: **10-100x**
(30-300M instr/s on a 1080 Ti; ~5k-60k seaquest frames/s), i.e. 3-30x jutari on 12
threads — wide because nothing of (d) has run on a GPU yet; step 2 narrows it.

### 5. GPU go/no-go of the Pallas prototype (2026-12-03, measured, RTX A6000)

JAX's Pallas Triton backend requires an Ampere GPU or newer (compute capability >= 8.0):
the GTX 1080 Ti run (job 782801) was refused. On the LME cluster only lme49's two RTX
A6000s qualify. Jobs 782802 / 782811 (throughput) and 782813 (exactness), script
`tools/cluster/fasthard_pallas.sbatch`; raw data `tools/fasthard/results/pallas_*`.

- **Exactness:** the Triton-compiled kernel (CPU, RAM, 2K/4K ROM, RIOT, TIA timing; no
  rendering) equals the XLA engine (`make_step(cpu="micro")`) after every instruction on
  pong and space_invaders, 8 lanes x 3,000 instructions (7 lanes with a perturbed RAM byte):
  `all_exact` true for both (job 782813, at commit 7e99d060 incl. the paddle fix).
- **Throughput** (2,000 instructions per lane, second call after compile; compile 137-183 s
  per batch size):

| config (lanes/block, warps) | B=1,024 | B=4,096 | B=16,384 | B=65,536 |
|---|---:|---:|---:|---:|
| pong 32, 4 | 81M | 245M | 283M | **352M** |
| space_invaders 32, 4 | 81M | 245M | | |
| pong 32, 1 | 25M | 101M | | |
| pong 128, 4 | 23M | 97M | | |
| pong 128, 1 | 3.4M | 9.0M | | |

**Answer: go.** 352M instr/s is 12x the 30M threshold, ~110x the stage-4 XLA engine on a GTX
1080 Ti (3.2M) and ~37x jutari on 12 M3 Pro threads (9.5M). Caveat: the prototype has no
TIA rendering, collision catch-up or frame/flip bookkeeping yet (recommendation steps 3-4).

## 6. Full-system single-kernel engine (todo.md section 6, 2026-12-04)

`tools/fasthard/pallas_full/kernel.py`: ONE Pallas call runs a block of L lanes through H
frames with the whole machine in the kernel — the stage-4 micro-op CPU, all mappers (2K, 4K,
F8/F6/F4 incl. SC, E0, FE), RIOT, TIA timing, the TIA register writes with the deferred-write
queue, the scanline renderer, collisions incl. the mid-line catch-up, the frame loop (actions,
paddles, buffer swap, the 25,000-instruction budget) and the flips of the boundary method.
`make_kernel_rollout(...)` has the contract of `fast/batch.py make_batched_rollout`; 
`pallas_full/flip_kernel.py make_kernel_flip_rollouts` that of `fast/flip.py`.

Design (all exact; the XLA engine is the spec):
- lane state as int32 blocks: scalar fields [L, 128] (uint32 counters bit-cast), RAM / SC RAM
  [L, 128], TIA registers [L, 64], the write queue as three [L, 64] arrays (capacity 48 as
  fast/tia.py), small arrays [L, 32]; pixels [L, 256] (160 used);
- no sort: each render segment takes the smallest remaining key `act * 64 + insertion index`
  (= the stable argsort order), the segment loop runs max(n) + 1 times with per-lane masks;
- frames synchronised per block (outer loop over frames, inner loop until every lane ended the
  frame), so the per-frame records use a uniform frame index;
- collision catch-up: the instruction is re-executed with the pair masks of the
  instruction-start state only if some lane read a collision register mid-line (block-level
  `lax.cond`), as batch.py;
- screen: per-row hashes in a global scratch ref, each buffer's screen hash kept incrementally
  (row-hash change x line constant); mode "fb" keeps the pixels in a global scratch ref with
  per-lane row stores (vector scatter).

Triton constructs, probed by exporting small kernels for CUDA without a device (beyond the
section-3 rules): vector gathers AND scatters on refs with per-lane indices lower (also 4-D);
`while_loop` with a data-dependent condition, `lax.cond`, `fori_loop` with a dynamic bound
lower; the `slice` primitive (taking an element or row of a computed tensor) and `reduce_or`
(`jnp.any`) do NOT — columns come from refs or one-hot reductions, `any` is `max`.
`pallas_full/lower_full.py`: the full kernel lowers to ONE Triton custom call for every mapper
kind and both modes (TTIR ~1.6 MB vs ~0.33 MB for the CPU-only prototype); not compiled here.

**6.1 (interpret mode, CPU), `pallas_full/check_full.py`:** the 12 games of
`test_fast_stage3.py` (all mappers; paddles incl. pong's swap, pitfall's starting action,
qbert's grey frame, HMOVE blanks off), 4 lanes in 2 blocks playing different action streams,
60 env steps, modes fb and hash: RAM, screen hash and instruction count after every env step,
the full framebuffer and framebuffer_prev after every env step (fb), and every field of the
final FastState — **bit-exact in 24/24 (game, mode) runs**, 12-16 M instructions in all
(`tools/fasthard/results/full_check_*.json`).

**6.2 flips:** seaquest and pong, f* = 30, 4 frames, 24 decisions each covering all four kinds
(branch P, PC move, X, Y): the kernel flip runs are identical to `fast/flip.py` (RAM per frame,
screen-changed flags) and 24/24 identical to jutari's `flip_runs.jl` (which also asserts the
state before every decision) (`tools/fasthard/results/flip62/`).

**Compile size.** The first GPU attempt (job 782943) never got past the compiles (> 20 min each).
The instruction, the bus-slot loop and the line renderer were each emitted several times in
the Triton IR; restructured so that each is emitted once (`217a4604`), the IR shrank from
1.56 MB to 0.55 MB and the CPU checks of 6.1/6.2 stayed bit-exact. The sbatch uses a persistent
JAX compilation cache (`/cluster/maier/UVCS_fasthard/.jax_cache`).

### 6.3 GPU: exactness + throughput (2026-12-06, measured, lme49, 1x RTX A6000, jax 0.10.1)

Jobs 782977, 782978, 783080, 783081 (`tools/cluster/fasthard_pallas.sbatch`, stages
`full_check` / `full_bench`); raw output in `tools/fasthard/results/gpu63/`.

**Exactness: passes.**
- `check_full.py --compiled`, pong and seaquest, 64 lanes in 2 blocks, 10 env steps, mode fb:
  RAM, screen hash, instruction count, framebuffer and framebuffer_prev after every env step and
  every final field equal the XLA batched engine (`exact: true`, 4.2 M and 3.1 M instructions).
- `flip_kernel.py run --compiled` (hash mode), seaquest and pong, 24 decisions each, all four
  kinds, 4 frames: **identical to `fast/flip.py`** (which is 24/24 identical to jutari, 6.2).
- Not measured on the GPU: `check_full.py` in hash mode (the pong hash run was cut by the old
  1,500 s per-command timeout during its compile). Hash mode is covered on the GPU only through
  the flip check above, and on the CPU by 6.1.

**Throughput: far below the target.** Seaquest, 32 lanes per block, 4 warps, wall time of the
second call (the first includes the compile):

| workload | lanes x frames | wall | frames/s | instr/s | compile |
|---|---|---|---|---|---|
| flip (jutari_flip_bench.jl) | 96 x 40 | 369 s | **10.4** | 51 k | ~17 min |
| random actions, mode fb | 4,096 x 10 | 413 s | **99** | 488 k | ~15 min |
| jutari, flip workload (M3 Pro) | 96 x 40 | | 665 (1 thread), 1,929 (12) | | |
| CPU-only prototype (section 5, pong) | 4,096 x 2,000 instr | 0.033 s | | 245 M | 2.3 min |

The full-system kernel is 6-65x slower than jutari on a laptop and ~500x slower per
instruction than the CPU-only prototype on the same GPU. Hash mode at 4,096 / 65,536 lanes has
no number (job 782978 still had the 1,500 s timeout; the compile alone took ~14 min). Cause not
yet measured; see "How to continue" below.

### 6.4 Boundary rollouts on the GPU: not completed

`pallas_full/boundary_gpu.py` (validated on the CPU in interpret mode: pong_f120, base state
equal to the recording and to jutari, 4/4 sampled flip runs identical to jutari over 64 frames).
On the A6000, jobs 783082-783085 (two games each) compiled the kernel (~14 min), then ran
~40 min and hit the 3,300 s limit before finishing the first scene; 783086 was cancelled. With
255,636 decisions x ~32 frames each (~8 M frames) at ~100 frames/s the 30 scenes would need
~23 GPU-hours, so 6.4 waits for the throughput fix. No wall-time comparison with jutari or the
oracle exists yet.

## How to continue with FASTHARD

The full machine runs bit-exactly in one Triton kernel; what is missing is speed. In order:

1. **Find where the time goes (one short GPU job).** Run the prototype and the full kernel
   on the same workload (pong, 4,096 lanes, a fixed instruction count) and add parts one at a
   time: CPU only -> + TIA writes/queue -> + renderer -> + collisions -> + frame loop. The first
   step that costs 10x+ is the target. Dump the Triton/PTX (`XLA_FLAGS=--xla_dump_to=...`) and
   check register count and local-memory spills (`ptxas -v`); the full lane state (scalars 128,
   RAM 128, TIA 64, queue 3x64, pixels 256 int32 per lane) cannot live in registers at 32 lanes
   per block, so every access may go to local memory.
2. **Suspected costs to test first** (hypotheses, not measured):
   - *register spills* of the lane state: keep it in global/shared refs explicitly and touch
     only the columns an instruction needs; try 8-16 lanes per block and 1-2 warps;
   - *one-hot reductions* used instead of `slice` (each costs O(width) per access): replace by
     ref gathers wherever the value can be re-read from a ref;
   - *lockstep waste*: the frame loop runs until the slowest lane of a block ends its frame,
     and the render segment loop runs `max(n) + 1` times; with many short lanes (flip workload:
     4 of 96 lanes per block active) most of the work is masked out. Group lanes by expected
     length, or run the render once per line for all lanes;
   - *the collision catch-up re-execution* (block-level `lax.cond`): count how often it fires.
3. **Cut the compile time** (~14-17 min per configuration). A configuration includes the game
   (ROM, mapper), the mode, the batch and the horizon. Make the ROM and its tables kernel
   inputs and the mapper a runtime switch so that one compile serves all games; run larger
   batches as repeated calls of one fixed-size kernel; keep the persistent cache.
4. **Then re-run 6.3 and 6.4** with `fasthard_pallas.sbatch`: `STAGE=full_check
   CHECK_GAMES=... FLIP_GAMES=...`, `STAGE=full_bench BENCH="flip96 hash4096 hash65536 fb4096"`,
   `STAGE=boundary GAMES="..."` (one compile per game; results per scene). Budget one job per
   two games until the throughput is known; 6.4 is worth running at >= ~5,000 frames/s
   (then ~30 min for all 30 scenes).
5. **If the kernel cannot be made fast**, the CPU path stays the practical one: jutari's
   threaded flip runs (1,929 frames/s on 12 threads) or the XLA batched engine of stage 4.

Cluster notes: only lme49 (2x RTX A6000) is Ampere; other LME GPUs (Quadro RTX, V100,
Pascal) cannot compile the Pallas/Triton kernel. Jobs under `--qos=miti` are overtaken by
`turbo` jobs on lme49; chain jobs with `-d afterany:` and expect hours of queueing.
