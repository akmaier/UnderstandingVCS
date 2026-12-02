#!/usr/bin/env bash
# Joystick-as-a-cause pipeline (todo.md 3.3) over the joystick games' scenes of a root:
#   joystick_pass.py (jaxtari) -> flip_runs.jl + joystick_runs.jl (jutari), per scene;
# then joystick.py scores them. Paddle games (pong, breakout) read no SWCHA directions.
#
#   tools/p1_gradient_calibration/run_joystick.sh results/p1_gradcal 64 [JOBS]
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$1
HMAX=$2
JOBS=${3:-3}
B=$ROOT/boundary
mkdir -p "$B" "$ROOT/logs"
export ROOT HMAX B
ls "$ROOT"/scenes/*.npz | grep -v -e /pong_ -e /breakout_ | xargs -P "$JOBS" -L 1 sh -c '
  s=$(basename "$0" .npz); g=${s%_f*}; f=${s##*_f}
  { jaxtari/.venv/bin/python tools/p1_gradient_calibration/joystick_pass.py "$0" --hmax $HMAX --out $B \
    && julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl $g $f $HMAX $B/${s}_jflips.req $B/${s}_jflips.bin \
    && julia --project=jutari tools/p1_gradient_calibration/joystick_runs.jl $g $f $HMAX $B/${s}_joy.bin; } \
    > $ROOT/logs/joystick_$s.log 2>&1
  echo "joystick $s exit $?"'
jaxtari/.venv/bin/python tools/p1_gradient_calibration/joystick.py --root "$ROOT"
