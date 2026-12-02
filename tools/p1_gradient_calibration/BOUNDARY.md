# Boundary-term gradients for discrete decisions

Paper 1 (TMLR), gradient-calibration study, todo.md section 3.

## Problem

The full-system SOFT-STE step (`jaxtari.diff.soft_replay`) is forward-exact and gives
the exact derivative of every value computed **along the executed path** — every load,
add, shift and store the hard machine ran (the *interior*). It gives nothing for
**which** path runs. A branch is a step function of the value it tests, so its true
derivative is zero almost everywhere, and the STE gradient into the PC never reaches
RAM. This is why the branch-gate sharpness alpha changes no score in section 1. On the
10-game study, SOFT-STE finds 2–3% of the true RAM->RAM dependencies, with 91–95%
precision.

Differentiable rendering has the same problem at visibility edges and solves it with a
boundary term (edge sampling, Li et al. 2018). The analogue here:

    Delta_hat_d[o,u] = d * J_d[o,u]  +  sum_{b flipped by (u,d)} (y_flip,b - y)[o]

for a unit step d in {+1, -1} of the cause u = RAM[u] at f*, and an output o = RAM[o]
at f*+H:

- **interior** `d * J_d[o,u]`: the first-order change along the executed path. `J_d` is
  the forward-mode Jacobian of the replay, with the one-sided address rule below.
- **boundary**: for every decision instance b that the step flips, the effect of running
  the hard machine with that one decision flipped. `y_flip,b` is the RAM at f*+H after
  the flipped run, and `y` is the RAM after the unflipped run.

## Decisions and when a step flips them

The test is first order. At instruction i, the step (u, d) advances every register and
RAM byte v by its tangent: `v' = round(v + d * dv/du) mod 256`, where dv/du is the
interior tangent at i. The *hard* rule of instruction i is then evaluated on v', one
instruction at a time, from the hard state at i.

In the implementation this is literally the soft step's forward pass, which is the hard
rule (Theorem 1), applied to the advanced state, with dispatch on the hard opcode.

- **Flags (would-be flags).** Each cause carries its own status byte `P_u`, the flags as
  the advanced operands would have set them. Every instruction updates `P_u` with the
  hard rule on the advanced state with `P_u` as input, so carry-in (ADC/SBC/ROL/ROR) and
  PLP/RTI from the stack are included. Instructions that do not touch a flag pass it on.
  This is exactly "re-evaluate the last flag-setting instruction on advanced operands and
  carry the result to the branch".
- **Branches** (BPL/BMI, BVC/BVS, BCC/BCS, BNE/BEQ). The branch flips for (u, d) iff the
  branch outcome under `P_u` differs from the hard outcome. Flip run: execute the branch
  with P := `P_u`, then restore P. This gives the right cycle count for a taken branch.
- **Other control flow.** For JMP (ind), RTS and RTI, a step that moves the pointer or the
  stacked return address changes the next PC. Flip run: execute the instruction, then set
  PC to the advanced target.
- **Computed addresses** (zp,X / zp,Y / abs,X / abs,Y / (zp,X) / (zp),Y): the address
  moves to a' = address(advanced state).
  - *Data reads* where a and a' are both RIOT RAM or both cartridge ROM (same bank
    mapping). This is a value change on the same path, so it stays interior. The
    tangent of the read is the one-sided difference `m[a+1]-m[a]` for d=+1 and
    `m[a]-m[a-1]` for d=-1. There are two forward passes, one per sign, and this
    replaces the T-relaxation (`soft_step.set_relaxation(addr_onesided=±1)`).
  - *Stores and read-modify-writes* to a moved address are decisions: the write lands in
    another cell. Flip run: execute the instruction with the index register overridden
    so that it addresses a' (X for zp,X / abs,X / (zp,X); Y for zp,Y / abs,Y / (zp),Y),
    then restore it.
  - *Reads that change region* are also decisions, with the same flip run. These are
    reads that move between RAM / ROM / TIA-RIOT / Superchip window, or land in the
    cartridge hotspot page ($xFE0-$xFFF, where reads may switch banks). Their value
    under the move is not a smooth function of the address, and a bank switch is not a
    value change at all.
- **Unsupported.** Some moves cannot be written as an index-register override and are
  counted, not run:
  - a (zp,X) pointer whose bytes move while X does not;
  - a (zp),Y / abs,Y / abs,X move that would need an index register outside 0..255.

**First order.** One decision is flipped per run. Nested flips (a flip that changes a
later decision) are followed only inside that flip run's hard execution. Interactions
between two decisions flipped by the same step are not added (the sum is over
single-decision runs). Instructions fetched from RAM (self-modifying code) are
dispatched on the hard opcode.

## Cost model

Per scene and sign d, there is one replay pass over the n instructions of the H_max
frames. It carries 128 tangents, through a `vmap`ped `jax.jvp` of the step. It also
carries one advanced one-step evaluation per cause, through a `vmap`ped forward on the
hard opcode. This is about the cost of 128 tangent passes, the same as `jacobian.py`
for one setting, plus 128 batched forward steps per instruction.

Each distinct flipped decision instance (instruction i, kind, alternative outcome) costs
one hard rollout (jutari) from i to f*+H_max. That is at most H_max frames, and serves
every (u, d) that flips it. The cost therefore scales with the number of sensitive
decisions. The intervention oracle instead costs 128 causes x 4 deltas full rollouts per
scene, and it cannot say which decision carries a dependency.

## Validity

- The forward value of the replay equals the hard recording after every frame (asserted,
  as in `jacobian.py`).
- Before every flip, jutari's registers and RAM at instruction i equal the jaxtari
  recording (`flip_runs.jl` asserts this). The two ports are bit-exact, so the hard
  state at any instruction is the same.

## Files

- `jaxtari/jaxtari/diff/soft_boundary.py`: the per-sign interior pass and the flip masks.
- `boundary_pass.py`: per-scene driver. It writes `<scene>_d{+1,-1}` interior Jacobians,
  the decision list and the flip requests.
- `flip_runs.jl`: jutari flip rollouts.
- `boundary.py`: combines the interior term and the flip runs into `Delta_hat_{+1}` and
  `Delta_hat_{-1}`, with the responsible decisions.
- `analyze.py --boundary`: scores against the interventions.
