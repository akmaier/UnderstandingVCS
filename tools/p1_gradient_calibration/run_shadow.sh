#!/usr/bin/env bash
# Exact difference propagation (todo.md section 5) over every scene under a study root:
#   shadow_run.py (jaxtari) -> flip_runs.jl (jutari) -> boundary.py --shadow, per scene;
# with MODE=joystick: shadow_run.py --joystick -> flip_runs.jl, on the joystick games only
# (paddle games pong / breakout read no SWCHA directions; joystick.py scores them).
#
#   tools/p1_gradient_calibration/run_shadow.sh results/p1_gradcal 64 [JOBS] [ram|joystick]
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$1
HMAX=$2
JOBS=${3:-3}
MODE=${4:-ram}
B=$ROOT/boundary
mkdir -p "$B" "$ROOT/logs"
export ROOT HMAX B MODE
if [ "$MODE" = joystick ]; then
  ls "$ROOT"/scenes/*.npz | grep -v -e /pong_ -e /breakout_
else
  ls "$ROOT"/scenes/*.npz
fi | xargs -P "$JOBS" -L 1 sh -c '
  s=$(basename "$0" .npz); g=${s%_f*}; f=${s##*_f}
  if [ "$MODE" = joystick ]; then
    { jaxtari/.venv/bin/python tools/p1_gradient_calibration/shadow_run.py "$0" --hmax $HMAX --out $B --joystick \
      && julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl $g $f $HMAX $B/${s}_sjflips.req $B/${s}_sjflips.bin; } \
      > $ROOT/logs/shadowjoy_$s.log 2>&1
  else
    { jaxtari/.venv/bin/python tools/p1_gradient_calibration/shadow_run.py "$0" --hmax $HMAX --out $B \
      && julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl $g $f $HMAX $B/${s}_sflips.req $B/${s}_sflips.bin \
      && jaxtari/.venv/bin/python tools/p1_gradient_calibration/boundary.py --shadow $B/$s; } \
      > $ROOT/logs/shadow_$s.log 2>&1
  fi
  echo "shadow $MODE $s exit $?"'
