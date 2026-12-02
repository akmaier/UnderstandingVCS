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

- [ ] **2a. Record scenes** f* = 120, 140, ..., 700 (30 per game), 16 NOOP frames:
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

- [ ] **2b. Jacobians**, two settings (plain SOFT-STE and address relaxation):
  ```bash
  ls $R/scenes/*.npz | xargs -P 3 -I{} sh -c \
    "jaxtari/.venv/bin/python tools/p1_gradient_calibration/jacobian.py {} \
       --settings 10:0,10:1 --out $R/jacobians > $R/logs/jacobian_\$(basename {} .npz).log 2>&1"
  ```
  Expect 600 files. Any `forward != hard` is a real finding: stop and report it.

- [ ] **2c. Interventions** (jutari, needs the updated `intervene.jl` with screen flags):
  ```bash
  SC=$(seq -s, 120 20 700)
  printf '%s\n' breakout elevator_action freeway montezuma_revenge ms_pacman pong \
      road_runner robotank seaquest space_invaders | xargs -P 3 -I{} sh -c \
    "julia --project=jutari tools/p1_gradient_calibration/intervene.jl {} $SC 16 $R/interventions \
       > $R/logs/intervene_{}.log 2>&1"
  ```

- [ ] **2d. Analysis and commit:**
  ```bash
  python3 tools/p1_gradient_calibration/analyze.py --root $R
  python3 tools/p1_gradient_calibration/contexts.py --root $R | tee $R/contexts.txt
  git add $R/jacobians $R/scores.json $R/contexts.json $R/contexts.txt todo.md
  ```
  `analyze.py` must report no invalid scenes. Paste the `contexts.py` table for k = 1,
  3, 10, 30 into the commit message.
