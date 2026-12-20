# todo.md — work for a second machine

Pick up an item, run it, commit the results to `main`, push, and tick the box
(`[x]` plus machine name and commit hash) in the same commit. Read CLAUDE.md first.

## Load rules (the first laptop crashed: 15 parallel JAX jobs on battery, 18 GB RAM)

- **Plug the machine in.** Do not run these jobs on battery.
- **At most 3 jobs at once** (`-P 3`). Each jaxtari process needs ~0.5–1.5 GB RAM; a
  scene recording takes ~10–25 min, one Jacobian setting ~5–30 min.
- Check `memory_pressure` / swap now and then; if swap passes a few GB, lower `-P`.
- Nothing else heavy (cluster sweeps, pytest -n auto) on the same machine meanwhile.

## 1. Paper 1 (TMLR) gradient-calibration study — games pong, freeway, space_invaders, seaquest

The cluster (job `p1_gradcal`) does the other five games (ms_pacman, road_runner,
montezuma_revenge, robotank, elevator_action). Code: `tools/p1_gradient_calibration/`
(read the docstrings; `run_all.sh` shows the whole pipeline).

Setup: the jaxtari venv (`jaxtari/.venv`) and the 64 ROMs in `tools/rom_sweep/roms/`
(untracked; must match `tools/rom_sweep/rom_sha256.txt`:
`cd tools/rom_sweep && shasum -a 256 -c rom_sha256.txt`).

- [x] **1a. Record scenes** (Andreas-iMac-8, 12 scenes, 9 parallel; none terminal at f*) (jaxtari, ~30–40 min per game with 3 in parallel):
  ```bash
  mkdir -p results/p1_gradcal/logs
  printf '%s\n' pong freeway space_invaders seaquest | xargs -P 3 -I{} sh -c \
    'jaxtari/.venv/bin/python tools/p1_gradient_calibration/record_scene.py --game {} \
       --scenes 120,240,360 --hmax 64 > results/p1_gradcal/logs/record_{}.log 2>&1'
  ```
  Expect 12 files `results/p1_gradcal/scenes/<game>_f{120,240,360}.npz` (gitignored, do
  not commit). Each log line reports the instruction count and `terminal_at_f*`.

- [x] **1b. Jacobians** (Andreas-iMac-8, 60/60 forward exact) (5 relaxation settings per scene; forward exactness is asserted):
  ```bash
  ls results/p1_gradcal/scenes/{pong,freeway,space_invaders,seaquest}_f*.npz | xargs -P 3 -I{} sh -c \
    'jaxtari/.venv/bin/python tools/p1_gradient_calibration/jacobian.py {} \
       --settings 10:0,3:0,30:0,10:0.25,10:1 > results/p1_gradcal/logs/jacobian_$(basename {} .npz).log 2>&1'
  ```
  Expect 60 files `results/p1_gradcal/jacobians/<scene>_a<alpha>_T<T>.npz` (small, ~0.1 MB).
  Any log with `forward != hard` is a real finding (Theorem 1 violated): stop and report it.

- [x] **1c. Commit** (Andreas-iMac-8, this commit) only the Jacobian files and this checkbox:
  `git add results/p1_gradcal/jacobians/{pong,freeway,space_invaders,seaquest}_f*.npz todo.md`
  (commit message: prompt, model, what/why, Co-Authored-By trailer — see CLAUDE.md).

Not needed on this machine: `intervene.jl` (all 27 intervention sets exist on the first
laptop), `analyze.py` (run on the first laptop once all Jacobians are in),
`si_scene_sweep.jl` (done, `results/p1_gradcal/si_scenes.tsv`).

- [x] **1d. Other five games + breakout (10th game), interventions, analysis** — all on
  Andreas-iMac-8 instead of the cluster (cluster busy with another project): 18 more
  scenes, 90 more Jacobians (150/150 forward exact), intervene.jl for all 10 games
  (30 sets, regenerated here), `analyze.py` -> `results/p1_gradcal/scores.json`
  (600 rows, invalid scenes: none). Breakout added to `run_all.sh` / `p1_gradcal.sbatch`.

## 2. Repeated contexts: 30 scenes per game (all 10 games)

Question: does the gradient find more of the true RAM->RAM dependencies when the same
pair is seen in many contexts? With 3 scenes per game the answer is no (recall 3.0% ->
3.1% at H=1). This run uses 30 contexts per game and stays at H <= 16 to keep the cost
down (recall changes little from H=16 to 64). `intervene.jl` now also records whether
each intervention changes the screen, so recall can be split into dependencies visible
on screen and internal ones. Same load rules as section 1 (plugged in, at most 3 jobs).

Cost estimate (from section 1): jaxtari stepping to f* ~1.5 h per game, recording
~3–4 min per 16-frame scene, a Jacobian setting ~3–5 min, jutari interventions ~15 s
per scene: about 10–12 h in total with 3 parallel jobs.

Everything goes under `results/p1_gradcal/rep30/` (scenes, interventions, logs gitignored).

- [x] **2a. Record scenes** (Andreas-iMac-8, 300/300; terminal_at_f*=True: breakout f600-f700, game over, kept) f* = 120, 140, ..., 700 (30 per game), 16 NOOP frames:
  ```bash
  R=results/p1_gradcal/rep30; mkdir -p $R/logs
  SC=$(seq -s, 120 20 700)
  printf '%s\n' breakout elevator_action freeway montezuma_revenge ms_pacman pong \
      road_runner robotank seaquest space_invaders | xargs -P 3 -I{} sh -c \
    "jaxtari/.venv/bin/python tools/p1_gradient_calibration/record_scene.py --game {} \
       --scenes $SC --hmax 16 --out $R/scenes > $R/logs/record_{}.log 2>&1"
  ```
  Expect 300 files `$R/scenes/<game>_f<f*>.npz`; note in the checkbox any scene with
  `terminal_at_f*=True`.

- [x] **2b. Jacobians** (600/600, all forward exact), two settings (plain SOFT-STE and address relaxation):
  ```bash
  ls $R/scenes/*.npz | xargs -P 3 -I{} sh -c \
    "jaxtari/.venv/bin/python tools/p1_gradient_calibration/jacobian.py {} \
       --settings 10:0,10:1 --out $R/jacobians > $R/logs/jacobian_\$(basename {} .npz).log 2>&1"
  ```
  Expect 600 files. Any `forward != hard` is a real finding: stop and report it.

- [x] **2c. Interventions** (300/300) (jutari, needs the updated `intervene.jl` with screen flags):
  ```bash
  SC=$(seq -s, 120 20 700)
  printf '%s\n' breakout elevator_action freeway montezuma_revenge ms_pacman pong \
      road_runner robotank seaquest space_invaders | xargs -P 3 -I{} sh -c \
    "julia --project=jutari tools/p1_gradient_calibration/intervene.jl {} $SC 16 $R/interventions \
       > $R/logs/intervene_{}.log 2>&1"
  ```

- [x] **2d. Analysis and commit** (no invalid scenes, 300 scored. pong_f460 was invalid at first: a jaxtari
  paddle-timing divergence at frames 457-461, fixed in 0b7a390d; the scene was re-recorded with the fix):
  ```bash
  python3 tools/p1_gradient_calibration/analyze.py --root $R
  python3 tools/p1_gradient_calibration/contexts.py --root $R | tee $R/contexts.txt
  git add $R/jacobians $R/scores.json $R/contexts.json $R/contexts.txt todo.md
  ```
  `analyze.py` must report no invalid scenes. Paste the `contexts.py` table for k = 1,
  3, 10, 30 into the commit message.

## 3. Boundary-term gradients for discrete decisions (Paper 1 core method)

**Goal.** SOFT-STE gives exact gradients along the executed path ("interior": every
load, add, store the hard machine ran) but none for *which* path runs: a branch is a
step function of its compared value, so its true derivative is zero almost everywhere,
and the surrogate gradient into the PC never reaches RAM (this is why alpha changes
nothing in section 1). Differentiable rendering has the same problem with visibility
edges and solves it with a boundary term (edge sampling, Li et al. 2018). Here:

    Delta_hat_d[o,u] = d * J_d[o,u] + sum over decisions b flipped by (u, d) of (y_flip,b - y)[o]

for a unit step d in {+1, -1} of cause u: an interior first-order term plus, for every
decision that the step flips, the effect of running the hard machine with that one
decision flipped. One flipped run serves all causes that flip it, so the cost scales
with the number of sensitive decisions, not with causes x deltas (the intervention
oracle's cost). The flipped decision is also the explanation (which branch at which ROM
address carries the dependency). Context: chat of 2026-12-02 ("It's a key of how to
compute this").

Read first: `tools/p1_gradient_calibration/` (record_scene.py, jacobian.py, analyze.py,
contexts.py), `jaxtari/jaxtari/diff/soft_step.py` (handlers, `_bus_read_mode`,
`_relaxed_read_term`, branch handlers ~l.530-720, flag update ~l.419-456),
`soft_replay.py` (`record_soft_trace`, `soft_system_replay`), `soft_branch.py`;
jutari `src/diff/SoftStep.jl`, `SoftBranch.jl`, `src/env/`. This runs mostly on one
process; the flip rollouts may use up to 3 parallel jobs (load rules above).

- [x] **3.1 Definition** (Andreas-iMac-8, d2374b16) **(write it into `tools/p1_gradient_calibration/BOUNDARY.md` first).**
  Decisions and when a unit step d of cause u flips them (first order: evaluate the
  *hard* rule on operands advanced by their tangent, one decision at a time):
  - *Branches* (BPL/BMI, BVC/BVS, BCC/BCS, BNE/BEQ): the flag comes from the last
    flag-setting instruction (LDA/LDX/LDY, AND/ORA/EOR, ADC/SBC, CMP/CPX/CPY, BIT,
    INC/DEC, shifts, ...). Re-evaluate that flag with every operand v replaced by
    round(v + d * dv/du) (mod 256; carry-in included); the branch flips iff the flag
    differs. Carry these per-cause "would-be flags" forward to the branch.
  - *Computed addresses* (zp,X / abs,X / abs,Y / (zp,X) / (zp),Y, and JMP (ind)):
    the address moves by round(d * d(index)/du); for data reads this is a value change
    on the same path (read m[a'] instead of m[a]), so use the one-sided difference as
    the interior tangent of the read: m[a+1]-m[a] for d=+1 and m[a]-m[a-1] for d=-1
    (two separate forward passes, one per sign; this replaces the T-relaxation).
    For stores to a moved address and for JMP (ind) treat it as a decision (flip run).
  - *Bank switches* triggered by a moved address: decision (flip run).
  Nested flips are not followed (first order). State this and the cost model.

- [x] **3.2 Implementation** (Andreas-iMac-8, d2374b16 + 7b1a2e45) (hybrid of both ports; they are bit-exact, so the hard state
  at any instruction is the same):
  - *jaxtari, per-sign interior pass:* a variant of `jacobian.py` that runs the
    replay once for d=+1 and once for d=-1 (one-sided address differences) with the
    128 unit tangents, and also emits, per decision instance (instruction index i,
    ROM address, kind), the set of causes u whose step flips it. The tangents inside
    `lax.scan` are not visible to `jax.jvp`'s caller: carry the per-cause first-order
    operand values explicitly (e.g. a `[128]` "shadow" vector of v + d*dv/du per
    flag-relevant operand, built from the tangent at each step with `jax.jvp` inside
    the step, or by `jax.linearize` per step) and output a boolean flip mask
    `[n_decisions, 128]`. Keep forward exactness asserted as in jacobian.py.
  - *jutari, flip rollouts:* for every decision instance flipped by at least one
    cause: deepcopy the scene env, step to instruction i, take the other branch (set
    PC to the other target; for addresses use the moved address), run NOOP frames to
    each horizon H, record RAM (and whether the screen differs). New script
    `flip_runs.jl`; input: scene id + list of instruction indices and flip kinds;
    output like intervene.jl. Before the flip, assert jutari's state at i equals the
    jaxtari recording (registers + RAM; the validity gate of analyze.py per instruction).
  - Combine: Delta_hat_d = d*J_d + sum of (y_flip - y) over the decisions flipped by
    (u,d) — `boundary.py`, writing `<scene>_boundary.npz` with Delta_hat_{+1},
    Delta_hat_{-1}, the per-pair list of responsible decisions, and the counts.
  - Unit tests (jaxtari + jutari, small programs in RAM/ROM fixtures):
    `LDA $80; CMP #$10; BCS +2; INC $81` with RAM[$80]=$0F: d=+1 on $80 flips BCS ->
    Delta_hat[$81,$80] = -1 = exact intervention; d=-1 flips nothing -> 0 = exact.
    Same for BNE after DEC (zero crossing), BMI after LDA (bit 7), an indexed read
    `LDX $80; LDA $90,X; STA $81` (one-sided differences), and a JMP (ind).

- [x] **3.3 Score it** (Andreas-iMac-8) with the existing interventions (no new oracle runs needed for
  section 1's 30 scenes; section 2's rep30 too once it exists):
  - extend `analyze.py`: for a method that gives Delta_hat_{+1}, Delta_hat_{-1}, G =
    either non-zero; unit-exact = Delta_hat_{+1} == Delta_{+1} and Delta_hat_{-1} ==
    Delta_{-1}; sign agreement on Delta_hat_{+1} vs Delta_{+1}; recall/precision as now.
    Report side by side: SOFT-STE (T=0), address relaxation (T=1), interior with
    one-sided addresses only, and interior + boundary; per horizon and per game; and
    split by "visible on screen" vs internal when intervene.jl wrote screen flags.
  - cost: number of decision instances, of flipped instances, flip-run instructions,
    wall time, vs. the oracle's 128 x 4 runs per scene.
  - responsible decisions: for the top dependencies per game, the ROM address of the
    branch that carries them (spot-check 3 against a disassembly in the bug log style).
  - expected and to be stated honestly: for unit steps a complete first-order
    boundary term approaches the +-1 interventions by construction; misses come from
    nested flips, multi-unit causes (+-16) and non-local effects. That gap is a result.
  - joystick as a cause (the player's control through real game code): hold each
    direction vs. NOOP as the intervention; for the gradient, put the tangent on the
    joystick bits the CPU reads (SWCHA reads in the trace, `io_val`), so the branch
    on the bit is a decision. Expect plain SOFT-STE ~0 and the boundary term to find
    joystick -> player position in every live scene (compare si_scenes.tsv).
  Commit code, the small result files (`results/p1_gradcal/boundary/*.npz`, scores),
  BOUNDARY.md and this checkbox; report the headline table in the commit message.
  - [x] section-1 scenes scored (30/30, H_max 64; `results/p1_gradcal/boundary_report.txt`,
    `scores_boundary.json`); 3 decisions spot-checked (bug_fix_log). Cost is 5.4x the
    oracle, not below it: 168,067 flip runs vs 15,360 oracle runs.
  - [x] joystick as a cause (48606773, then exact shadow lanes in section 5); rep30 scored with
    the visible / internal split (300/300 scenes, H <= 16, `results/p1_gradcal/rep30/boundary_report.txt`).

Section 4 (a jit/vmap-able full-system hard step in jaxtari, so flip runs can be
batched on a GPU) is being done on the first laptop; do not start it here.

## 4. FASTHARD (jit/vmap-able jaxtari hard engine): 64-ROM conformance sweep

Stages 1-3 are on main (`jaxtari/jaxtari/fast/`, `jaxtari/FASTHARD.md`); tests pass on
the first laptop (stage 1-3: 58/58, `-n 0`). The full sweep against xitari has only run
for seaquest, pong and pitfall. ~20 s per ROM incl. compile; one process.

- [x] **4a. Sweep all 64 ROMs** (Andreas-iMac-8, 2026-12-03: RAM bit-exact 64/64, screen pixel-exact 64/64) (RAM 30 frames, screen 60 frames, vs `tools/trace_dump`):
  ```bash
  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard_sweep.py --out results_fasthard.md
  ```
  Commit `results_fasthard.md` (where the script writes it) and this checkbox; put the
  RAM-exact and pixel-exact counts in the commit message. Any divergence: record game,
  first frame, field in bug_fix_log.md; do not fix the eager engine.

## 5. Exact difference propagation along the executed path (replaces the interior derivative)

**Why.** Section 3.3 showed that the interior term misses dependencies through bit
operations: the soft handlers have no value gradient through LSR/ASL/ROL/ROR and
AND/ORA/EOR (`soft_step.py` l.1151, by design since P7c-c). Games decode the joystick with
shifts and masks (seaquest: `$84 = (SWCHA >> 4) & $0F`), so ms_pacman, road_runner,
robotank and seaquest get 0% joystick recall, and the would-be operands of the boundary
pass (built from the same tangents) miss the branches behind the decode. Part of SOFT-STE's
2-3% RAM recall has the same cause, not only branches and addresses.

**Method.** For a unit step d in {+1, -1} of cause u, carry the exact integer change along
the recorded path instead of a tangent: for every operation, Delta_out = op(x + Delta_x) -
op(x) (mod 256, flags included; carries/borrows, BCD, shifts, masks, addresses exact),
with the control path held to the recording (path-locked). Concretely a "shadow" replay
per (u, d): 128 causes x 2 signs = 256 lanes of the recorded trace, the same cost as the
current 128-tangent pass run per sign. Then:
- interior: Delta_hat_d[o,u] = Delta along the locked path at the horizon frame;
- decisions: a branch flips iff the hard flag on the shadow operands differs from the
  recording; a computed address moves iff the shadow index/pointer differs (reads use the
  shadow address exactly; stores to a moved address and JMP (ind) are decisions as now);
- boundary: as in section 3, sum of (y_flip - y) over the decisions the step flips.
This replaces the one-sided address differences and the tangent-based would-be operands.

- [x] **5.1 Implement** (Andreas-iMac-8: `jaxtari/diff/shadow.py`, 20/20 tests) the shadow replay (jaxtari, `vmap` over 256 lanes of
  `soft_system_replay`-style scan in which every handler computes hard integer results
  from the shadow inputs while kind/bank/slices/io follow the recording; the recording
  itself stays the hard path), emitting Delta_hat_{+1}, Delta_hat_{-1} at each horizon and
  the per-decision flip masks for `flip_runs.jl`. Unit tests: `LDA $80; LSR; LSR; STA $81`
  (Delta = floor change, not 0), `LDA $80; AND #$0F; STA $81`, `ADC` with carry-out,
  `LDA $90,X` with X from a cause, and the section-3 branch tests; all must equal the
  exact interventions.
- [x] **5.2 Score** (30/30 + 24/24 scenes, `boundary_report.txt`, `joystick_report.txt`) on the 30 section-1 scenes (H = 1..64) and the 24 joystick scenes with
  the existing interventions: report side by side SOFT-STE, interior (one-sided) +
  boundary (section 3), shadow interior alone, shadow interior + boundary; per game; the
  joystick per-game table (expect seaquest/ms_pacman/road_runner/robotank > 0); cost
  (decision instances, flips, flip-run instructions vs oracle).
- [x] **5.3 Remaining misses** (`misses.py`, `miss_trace.jl`, 8 causes per scene; 0 unexplained): classify the pairs that are still missed at H = 1 and 64
  (nested flips, i.e. a second decision changes only after the first is flipped; +-16
  causes; unsupported decision kinds) on a sample, with counts. This is the paper's
  statement of what first order cannot see.
  Commit code, small result files, the report, BOUNDARY.md update and the checkboxes.

## 6. Full-system single-kernel GPU engine (Pallas): rendering, collisions, frames, flips

**Status.** `tools/fasthard/pallas_proto/cpu_kernel.py` runs CPU, RAM, 2K/4K ROM, RIOT and
TIA *timing* for a block of lanes inside one Pallas/Triton kernel. It is bit-exact against
the XLA FASTHARD engine on an RTX A6000 (pong, space_invaders, 8 lanes x 3,000 instr) and
reaches 352M instr/s at B=65,536 (`jaxtari/FASTHARD.md` "Kernel reduction" sections 3-5).
It does not render, so it cannot yet run full frames or the flip rollouts of the boundary
method. Goal: a full-system kernel that produces, per lane and frame, RAM plus a screen
hash (and optionally the framebuffer), bit-exact against the XLA engine, with the flip API
of `jaxtari/jaxtari/fast/flip.py`. The paper states this as ongoing work.

**Why rendering was left out, and the design to use.**
- *Memory:* a frame is 312 x 160 bytes (~50 KB per lane); a block of 32 lanes would need
  ~1.6 MB, but on-chip memory per block is ~100-200 KB. Keep the per-scanline renderer and
  write each finished line straight to global memory (fb mode), or fold it into a per-line
  hash (hash mode: RAM + screen hash is all the flip rollouts need).
- *Renderer structure:* FASTHARD renders a scanline at its end, sorting the queued TIA
  writes by activation colour clock (`argsort`) and looping over the segments between them
  (`lax.while_loop`). Triton in Pallas has no sort and handles data-dependent loops poorly.
  Replace the sort by fixed-size insertion into a small sorted queue (FASTHARD's limit is
  48 writes per line; lines rarely have more than a few) and loop over a fixed maximum
  number of segments with masking.
- *Collisions:* reading a collision register mid-line needs collision bits up to the beam;
  FASTHARD re-executes the instruction with a precomputed table. Compute collision bits for
  the span [line start, beam) on demand with the same vectorised mask code as the line end.
- Port `fast/tia.py` (register file, deferred writes, positions, HMOVE, NUSIZ, VDEL,
  priorities, the per-game HMOVE-blank flag), `fast/inputs.py`, `fast/frame.py`
  (run_until_frame with the 25,000-instruction budget and the buffer swap), all mappers
  (`fast/cart.py`, stage 2) and the paddle dump-pot rule at the exact bus-op cycle (7e99d060).
  Triton gotchas already found (FASTHARD.md section 3): power-of-two shapes, no `jnp.select`
  (use nested `where`), no stack of more than 2 arrays, tables must be kernel inputs.

- [x] **6.1 Rendering + collisions + frame loop in the kernel** (Andreas-iMac-8: 24/24 bit-exact, FASTHARD.md section 6), first in interpret mode on
  the CPU: per env step bit-exact against the XLA batched engine (`fast/batch.py`, fb and
  hash modes) for the 12 games of `test_fast_stage3.py` over 60 env steps (RAM, framebuffer
  or hash, frame counter), all mappers. Pin any divergence precisely; do not weaken tests.
- [x] **6.2 Flip API in the kernel** (seaquest + pong, 4 kinds: == fast/flip.py and 24/24 == flip_runs.jl) (decision codes of `flip_core.jl`): flip rollouts equal
  `fast/flip.py` and `tools/p1_gradient_calibration/flip_runs.jl` (as in
  `tools/fasthard/flip_vs_jutari.py`: seaquest + pong, all four decision kinds).
- [x] **6.3 GPU: exactness + throughput** (lme49 A6000: compiled kernel exact in fb mode and in the flip check; only 10-99 frames/s, FASTHARD.md 6.3) on an RTX A6000 (Pallas/Triton needs Ampere or
  newer; on the LME cluster only lme49). Extend `tools/cluster/fasthard_pallas.sbatch`:
  exactness (6.1/6.2 checks compiled), then frames/s and instr/s for B = 1,024 ... 65,536,
  hash and fb modes, and the flip workload of `tools/fasthard/jutari_flip_bench.jl`
  (96 lanes x 40 frames; jutari: 665 frames/s on 1 M3 Pro thread, 1,929 on 12).
  Submit with `--qos=miti --gres=gpu:rtxa6000:1`, at most 1-2 jobs of <= 1 h, never touch
  other jobs; lme49 is often busy with another project, so jobs may queue for hours.
- [ ] **6.4 Boundary rollouts on the GPU:** (NOT done: at ~100 frames/s the 30 scenes need ~23 GPU-hours; tooling ready, see FASTHARD.md "How to continue") run the section-5 flip rollouts of the 30
  section-1 scenes through the kernel and compare results and wall time with jutari
  (`flip_runs.jl`); report the cost of interior + boundary relative to the oracle in wall
  time, not only in instructions.
  Load rules as above (one heavy process on a laptop). Commit after each step; results in
  FASTHARD.md and `tools/fasthard/results/`.

## 7. Paper 2 (Siqi): repair the joystick cause — before submission

**Why.** The only joystick cause, `do(action[91] := RIGHT)`, changes nothing: the shared seed-0
stream already has RIGHT (3) at frame 91 in every game, so its true effect is 0 in every f90+15
record. On the method side `occlude!` also does nothing for the joystick; it assumes a NOOP
baseline, but the baseline is now random actions. Details and measurements: `bug_fix_log.md`
(2026-12-17); probe: `tools/xai_study/ground_truth/joystick_cause_probe.jl`, results in
`ground_truth/out/joystick_cause_probe.json`. Andreas chose to repair the cause, not to drop it.

- [x] **7.1 Fix the definition first, in writing** (ThisMacBookPro, this commit: `experiment_redesign.md`, "Amendment 2026-12-18"; RIGHT held for actions 91–105 against the recorded run) (here or in `experiment_redesign.md`), before
  looking at any new score:
  - Cause: one direction held for all 15 frames of the window (actions 91 to 105), compared with
    no input (NOOP) for the same 15 frames.
  - Direction: the same rule for all 44 games, not chosen by effect size.
  - Baseline: all other causes are compared with the *recorded* run. Comparing this one with a NOOP
    window gives it its own baseline. Either state that in the Methods, or use
    "held direction vs recorded run" so that all causes share one baseline. Decide with Andreas.
  - "Removing" the joystick means NOOP for all 15 frames.
- [x] **7.2 Code.** (ThisMacBookPro; checked on the LME cluster, job 784849 on lme51: `test_oracle.jl` 16/16, all 31 runners on pong; this commit; details in `bug_fix_log.md`)
  - `run_intervention` in `tools/xai_study/ground_truth/oracle_intervene.jl` (and the Python
    version `oracle_intervene.py`), plus the cause list in `build_pong_causes`.
  - `occlude!` in `phaseB_attribution/{saliency,smoothgrad,guided_backprop,ig_baseline_sweep}.jl`.
    It only edits the machine state, so the *action tail* must change too, wherever a cause is
    occluded: occlusion, extremal perturbation, and the deletion / insertion curves.
  - Check the joystick branches in `pilot_ig_vs_oracle.jl`, `gradxinput.jl` and
    `phaseC_mechanistic/activation_patching.jl`, and the comments that say "the baseline trace is NOOP".
  - Test: the intervened action sequence must differ from its baseline sequence. This check would
    have caught the bug.
- [x] **7.3 Check the reference alone** (LME cluster, job 784858 on lme53, this commit: position output 28/44, value output 10/44, 29/44 in all; the reasons for the other 15 in `bug_fix_log.md`; the counts go into the paper with 7.5) on the 44 scored games: in how many does the joystick now
  change the value or the position output? For orientation, the probe (held input vs the *recorded*
  run) found changed pixels in 28 games and a changed labelled cell in 29. 15 games showed neither:
  atlantis, bowling, double_dunk, gopher, hero, kangaroo, krull, kung_fu_master, ms_pacman,
  name_this_game, pacman, pitfall, qbert, seaquest, space_invaders. Find out why (title screen, start
  animation, input ignored?) and report the count in the paper.
- [x] **7.4 Re-run** (LME cluster, jobs 784864/784865 and 1117804 on lme51, this commit: all-output gap 0.324 -> 0.336, position gap 0.338 -> 0.344, value-output gap -0.005 -> 0.019, 16 methods change; every changed number in `bug_fix_log.md` and `NUMBERS_OF_RECORD.md`; the e2e control is not re-run) the records that score against the joystick cause (the 12 attribution methods,
  both outputs; activation patching; any other Phase A / C record that uses the cause list), then
  the leaderboard, confidence intervals, figures, Extended Data tables and
  `NUMBERS_OF_RECORD.md`. Compare old and new with `tools/xai_study/repro/p2_regress_compare.py`.
  Report every changed headline number, whichever way it moves.
- [x] **7.5 Text.** (this commit: wording by ChatGPT from correction prompts, two rounds; the 7.4 numbers updated; the whole-program value-faithfulness sentence deleted; main text 3,423 words; details in `bug_fix_log.md`) Methods (cause definition), Results ("replace joystick input with RIGHT"),
  Supplementary Notes 2, 3, 5, 7 and 10 and the protocol tables. Re-check "No attribution method
  assigns weight to ... the joystick action": for methods that only take memory cells as input this
  holds by design, not as a finding, and the text should say so.

## 8. Paper 1 (Siqi): nested flips for the joystick (second-order boundary term)

**Why.** Exact differences + boundary finds 88.5% of the joystick effects at H=1 but 55.7% at H=64
(precision 80.4% / 67.8%; `results/p1_gradcal/joystick_report.txt`). One known cause: games first ask
"any input?" and then "which direction?" (seaquest $F6DA, robotank $F2E2, freeway $F4B6, ms_pacman
$D613). Flipping the first decision alone leaves the direction at "none". The method flips one
decision per run (`tools/p1_gradient_calibration/BOUNDARY.md`, "First order").
This is exploratory and does not block the Paper 1 submission.

- [ ] **8.1 Size of the gain first.** Classify the missed joystick pairs at H = 1, 4, 16, 64 with the
  approach of `misses.py` / `miss_trace.jl`, which so far covers only RAM causes: how many are nested,
  and how many of those need exactly two flips? Stop here if it is few, and record the result.
- [ ] **8.2 Method.** For a first flip b1 caused by a direction, replay the exact differences along
  the *flipped* path, find the decisions b2 that the same direction changes there, and run (b1, b2)
  together. Write the second-order sum in BOUNDARY.md so that the b1 effect is not counted twice.
  - Limit b2 to decisions whose operands depend on the SWCHA read, in the same frame as b1.
  - Do not feed the real joystick value into the flipped run: that would be the intervention
    itself, and the score would mean nothing.
- [ ] **8.3 Implement and test**: `jaxtari/jaxtari/diff/shadow.py`, `joystick_pass.py`, `flip_core.jl` /
  `flip_runs.jl` (two flips per run), `joystick.py`. Unit test: a small "any input?" gate followed by a
  direction test; second order must equal the exact intervention, first order must not.
- [ ] **8.4 Score** the same 24 scenes (8 games), `run_joystick.sh`: recall, precision, exact value and
  sign at H = 1, 4, 16, 64, per game, next to the first-order rows. Precision is already only 67.8%
  at H=64, so report any loss. Report the cost as flip-run instructions relative to the oracle.
- [ ] **8.5** Results to `joystick_report.txt`, BOUNDARY.md and bug_fix_log.md. Decide with Andreas
  whether it goes into Paper 1 or stays future work.

## 9. Paper 2 (Siqi): analyse only scenes the player controls — before submission

**Decision (Andreas, 2026-12-19).** Paper 2 analyses only scenes in which the player actually controls
the game. The submission date moves as needed. The whole-program (end-to-end) gradient control is part
of the paper and is re-run at the new scenes too.

**Why.** Every scene is the state after action 90 (about 1.5 s after reset), with the window at actions
91–105. In 15 of the 44 scored games held RIGHT changes neither output (census, `todo.md` 7.3). These
games are still in a start or attract phase: no Q*bert or kung-fu player on screen, the Pac-Man sprites at
their start positions, Name This Game's copyright banner. Kangaroo and Q*bert do not read the joystick
before frame 150. Several of the paper's key examples come from such scenes: Q*bert (ACDC's single true
link, saliency 0.999, the smooth read-out raising faithfulness "only on Pong and Q*bert"), Space Invaders,
Seaquest and Ms. Pac-Man. A reader assumes the games are being played, so the results must come from
scenes where they are.

- [ ] **9.1 Definition first, in writing** (`experiment_redesign.md`, new amendment), before any new
  score. It must cover:
  - **Control criterion**, one rule for all games, not tuned per game. Proposal: a frame f is
    player-controlled if holding one of LEFT, RIGHT, UP or DOWN for the 15-frame window from f, against
    the recorded run, changes the screen at f+15 *and* at least one memory cell labelled as player
    state (AtariARI/OCAtari) where such labels exist, or the screen only for games without player labels.
  - **Search**: per game, along the seed-0 action stream (with the game's real RomSettings and starting
    actions), the first frame f ≥ 90 on a fixed grid (for example every 15 frames) that meets the
    criterion. Fix a frame budget, for example 3,600 frames (one minute). Games without control within
    the budget are excluded and listed with the reason. Also exclude scenes where the game is over or
    a life is lost inside the window.
  - **Scene**: the analysis state is the checkpoint at f, the window is actions f+1 to f+15, and outputs
    are read at f+15. Every place that hard-codes 90/91/105 takes the per-game f.
  - **Joystick cause**: as in the 2026-12-18 amendment (RIGHT held over the window against the recorded
    run). Note that the control criterion makes the joystick effective by construction, so the paper
    must not present "the joystick matters" as a finding.
  - **Game set**: apply the criterion and the existing gate to all 64 roster games, not only the 44, and
    report how many pass each step.
  Decide the open points with Andreas before coding.
- [ ] **9.2 Scene finder** (`tools/xai_study/ground_truth/control_scene_finder.jl`, building on
  `joystick_reference_census.jl`): per game, f and the evidence (changed cells, changed pixels, labels).
  One JSON per game, committed. Look at a screenshot of every chosen scene (frame f and f+15) and commit
  a contact sheet. This is the check that the criterion means "the game is being played".
- [ ] **9.3 Exactness at the new frames.** The stream check against xitari covers only frames up to 105.
  Extend `repro/p2_stream_dump.jl` + `p2_stream_check.py` to the last frame each game uses (f+15), with
  new xitari dumps; RAM and screen must be identical. Paper 1's conformance windows (30/60 frames, plus
  the 3,600-frame check) say how far the emulators are certified; cite what applies.
- [ ] **9.4 Code**: the per-game scene frame in the oracle (`oracle_intervene.jl`/`.py`), all 31 runners,
  the methods' own comparison runs (NOOP instead of RIGHT at action f, as in the amendment), label
  verification (`t3/`), the gate, the smooth read-out runs and `e2e_gradient.jl`. Tests: per game, the
  intervened actions differ from the recorded ones, and the checkpoint frame equals f. Run all 31
  runners on two games before the full run.
- [ ] **9.5 Re-run** the reference, label verification, gate and all 31 runners on the new game set;
  then the ranking, confidence intervals, plausibility sensitivity, figures, Extended Data tables and
  `NUMBERS_OF_RECORD.md`. Report every changed headline number, whichever way it moves.
- [ ] **9.6 Smooth position read-out on all scored games** (now 6 core games;
  `phaseB_attribution/sampler_on/`). Cheap, and the abstract's claim ("rose in only 2 of the 6 games")
  should rest on all games.
- [ ] **9.7 Whole-program gradient control on all scored games** (`e2e_gradient.jl`). This is the
  expensive part: 8–23 h per game per output on one core before, and the pong spot check timed out at
  24 h. Plan it first:
  - Time one game at the new scene with timing output per chunk, then estimate the total.
  - One array task per (game, output), with checkpoint and resume, so that time limits do not lose work.
  - Ask Andreas for the queue limits and priority; never touch other people's jobs.
  - The records must use the repaired joystick cause and the new scenes; then regenerate
    `compare/out/e2e_vs_single.{json,md}` and restore the comparison in the text.
- [ ] **9.8 The semantic-gap examples across games, not one game each** (Andreas, 2026-12-19). The three separations
  (ACDC graph-correct but not sufficient; a sparse-autoencoder feature that matches a variable but is
  unused; decodable but unused cells) are each shown on one game. Report for each the number of
  games where it occurs, with the per-game list in the Supplementary Information.
- [ ] **9.9 Second action stream** (Andreas, 2026-12-19): repeat the battery and the headline numbers
  with a second random seed (new controlled scenes found with the same rule), at least on a subset of
  games fixed in 9.1, and report both streams. The result must not depend on one stream.
- [ ] **9.10 Blind rating study: plausibility measured by people, on a calibrated scale** (Andreas,
  2026-12-19). It replaces the fixed rubric as the plausibility axis. The rubric stays only as a
  sensitivity check. Andreas mails the link to colleagues; raters send back a text file.
  - **Definition first** (with 9.1, in `experiment_redesign.md`, frozen and tagged before any rating
    is seen): question, scale, anchors, stimuli, exclusion rules, analysis and the plausibility score
    per method. Plausibility follows Jacovi & Goldberg: how convincing an explanation is to people.
  - **Hosting**: GitHub Pages is active (checked 2026-12-20: source `main`, folder `/docs`, legacy
    build, `.nojekyll` present, HTTPS). The study goes into `docs/plausibility_study/` and is served at
    https://akmaier.github.io/UnderstandingVCS/plausibility_study/. **Everything pushed to `docs/` on
    `main` is public within minutes**, so never push the id-to-method key or draft material that names
    methods. `docs/` also holds the results-audit site with Paper 2's per-method scores: the study page
    must not link to it (and it must not link to the study), and the consent text asks raters not to
    look up the project while rating. Plain HTML and JavaScript only, no external scripts, fonts, CDNs or
    trackers. Nothing is sent anywhere: all answers stay in the browser until the rater downloads them.
  - **Output**: a button saves `plausibility_<rater code>.txt`, which the rater mails to Andreas at the
    address in his invitation (do not put an e-mail address on the page). Contents: study version and
    commit, a random rater code made by the page, self-reported background (ML / XAI / neuroscience /
    other; years of experience), consent "yes", and one line per trial (trial number, stimulus id,
    rating, response time in ms), plus a checksum line. No names and no free-text identity fields.
    Write a parser and validator (`tools/xai_study/plausibility_study/parse_ratings.py`) before
    sending the link.
  - **Blind**: no method names, families or hints anywhere in the page, the stimulus file names or the
    page source. Stimuli get random ids. The id-to-method key stays git-excluded until data
    collection ends; commit its SHA-256 now and the key itself afterwards, so anyone can check it
    was not changed. Co-authors do not rate.
  - **All methods in at most 10 minutes**: one explanation from each of the 30 methods per rater, in
    random order. With about 6 calibration trials and 2 repeats that is 38 trials at about 15 s each.
    The page shows a progress bar and records the total time. Pilot it with 2-3 people (not raters)
    and cut material until the median is at most 10 minutes. Which scene and output each method is
    shown on is balanced across raters, assigned by the rater code, so every method is seen on
    several games.
  - **Common format**: every trial shows the same frame: the game scene (frames f and f+15, with the
    changed output marked) and one question, for example "How convincing is this as an explanation
    of why the marked output changed?". Below it is the method's explanation in its native form
    (map over memory cells, screen heatmap, graph, feature, tuning curve, table) in one uniform
    visual style, with a neutral one-line description of what it shows. Stimuli come from the
    committed records of the new controlled scenes (after 9.5), rendered by a committed script.
  - **Calibrated scale**: a 0-100 slider. Before the trials, two anchor examples fix the ends: 0 =
    clearly unconvincing (for example a random map), 100 = clearly convincing (for example the moving
    object itself highlighted). These anchors are not method outputs, are the same for every rater
    and are shown again at random points in the run (the calibration trials). Two method trials are
    repeated to measure test-retest consistency. Analysis: map each rater's ratings linearly so that
    their own anchor ratings sit at 0 and 100 (report raw ratings too). Exclude a rater, by the
    frozen rules, if the anchors are reversed or the repeats differ by more than a fixed margin.
    Report inter-rater reliability (ICC or Krippendorff's alpha), the plausibility per method with a
    bootstrap interval over raters, and its correlation with faithfulness. Also report the
    rubric-based result for comparison, whichever way it comes out.
  - **Ethics and data protection**: no ethics approval is required (Andreas, 2026-12-20); the
    experts have agreed to take part. The page still starts with a short consent text (purpose, about
    10 minutes, voluntary, anonymous ratings, how to withdraw) and records consent "yes" in the file.
    State in the Methods that participation was voluntary and anonymous and that no ethics approval
    was required. Keep the mails and the rating files apart; only the rating files go into the
    repository, after the study closes.
  - **Sample**: aim for 15-20 raters. Fix a closing date. Report how many were invited, how many
    answered and how many were excluded, with reasons.
- [ ] **9.11 Text**: scene definition and the rating study (Methods; plausibility from 9.10), the count of games and why games drop out (Results,
  Supplementary Note on games), every number, the examples (choose them again from controlled scenes;
  do not keep Q*bert as the example if it no longer qualifies), abstract, Extended Data legends,
  Supplementary Notes. Wording with ChatGPT from correction prompts, numbers checked against the records.
- [ ] **9.12** Rebuild both PDFs, full number check against `NUMBERS_OF_RECORD.md`, and a fresh read-through.

## 10. Paper 2 (Siqi): further work to make the paper solid — proposed, Andreas decides which

Ordered by how likely a reviewer is to ask. Items marked (with 9) are cheapest when done together
with the section-9 re-run.

- [ ] **10.1 More than one scene per game** (with 9). One scene per game means every per-game score
  rests on one 15-frame window. Proposal: 3 controlled scenes per game (the first controlled frame and
  two later ones, for example +300 and +600 frames, each meeting the criterion), and the bootstrap
  resamples games with their scenes nested. Costs about 3x the battery and the e2e control.
- [ ] **10.2 Freeze before scoring**: tag the commit of the code and the written definitions before the
  section-9 re-run (for example `paper2-prereg-scenes`), so that the paper can say the analysis was
  fixed before the scores were seen.
- [ ] **10.3 Reproduction from a clean clone**: on a fresh machine, follow `REPRODUCIBILITY.md` to
  (a) rebuild the ranking and figures from the committed records and (b) regenerate one game's records
  from scratch. Fix every step that fails. This also prepares the GitHub release with its DOI.
- [ ] **10.4 Outside readers**: one neuroscientist (for example Patrick Krauss) and one ML researcher read
  the final PDF before submission; record their questions and how each was answered.
