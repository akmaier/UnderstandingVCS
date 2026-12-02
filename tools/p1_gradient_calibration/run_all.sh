#!/usr/bin/env bash
# Paper-1 gradient-calibration study: full pipeline on the local machine.
#
#   1. record_scene.py  (jaxtari)  - per game, scenes f* = 120, 240, 360, 64 NOOP frames
#   2. intervene.jl     (jutari)   - exact interventions on the same scenes
#   3. jacobian.py      (jaxtari)  - surrogate Jacobians for five relaxation settings
#   4. analyze.py                  - scores -> results/p1_gradcal/scores.json
#   (si_scene_sweep.jl is independent: joystick -> cannon over 71 Space Invaders scenes)
#
#   tools/p1_gradient_calibration/run_all.sh [JOBS]
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${1:-8}
GAMES="pong freeway space_invaders seaquest ms_pacman road_runner montezuma_revenge robotank elevator_action breakout"
SCENES=120,240,360
SETTINGS=10:0,3:0,30:0,10:0.25,10:1
R=results/p1_gradcal
mkdir -p $R/logs
PY=jaxtari/.venv/bin/python

printf '%s\n' $GAMES | xargs -P "$JOBS" -I{} sh -c \
  "$PY tools/p1_gradient_calibration/record_scene.py --game {} --scenes $SCENES --hmax 64 > $R/logs/record_{}.log 2>&1"
for g in $GAMES; do
  julia --project=jutari tools/p1_gradient_calibration/intervene.jl $g $SCENES 64 $R/interventions
done
ls $R/scenes/*.npz | xargs -P "$JOBS" -I{} sh -c \
  "$PY tools/p1_gradient_calibration/jacobian.py {} --settings $SETTINGS >> $R/logs/jacobian_\$(basename {} .npz).log 2>&1"
python3 tools/p1_gradient_calibration/analyze.py --root $R
julia --project=jutari tools/p1_gradient_calibration/si_scene_sweep.jl $R/si_scenes.tsv
