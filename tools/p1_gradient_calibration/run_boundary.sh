#!/usr/bin/env bash
# Boundary-term pipeline (BOUNDARY.md) over every scene under a study root:
#   boundary_pass.py (jaxtari) -> flip_runs.jl (jutari) -> boundary.py, per scene.
#
#   tools/p1_gradient_calibration/run_boundary.sh results/p1_gradcal 64 [JOBS]
#   tools/p1_gradient_calibration/run_boundary.sh results/p1_gradcal/rep30 16 [JOBS]
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$1
HMAX=$2
JOBS=${3:-3}
B=$ROOT/boundary
mkdir -p "$B" "$ROOT/logs"
export ROOT HMAX B
ls "$ROOT"/scenes/*.npz | xargs -P "$JOBS" -L 1 sh -c '
  s=$(basename "$0" .npz); g=${s%_f*}; f=${s##*_f}
  { jaxtari/.venv/bin/python tools/p1_gradient_calibration/boundary_pass.py "$0" --hmax $HMAX --out $B \
    && julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl $g $f $HMAX $B/${s}_flips.req $B/${s}_flips.bin \
    && jaxtari/.venv/bin/python tools/p1_gradient_calibration/boundary.py $B/$s; } \
    > $ROOT/logs/boundary_$s.log 2>&1
  echo "boundary $s exit $?"'
