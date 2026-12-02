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
