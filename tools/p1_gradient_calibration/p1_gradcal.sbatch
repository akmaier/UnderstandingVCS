#!/bin/bash
# Paper-1 gradient-calibration study on one LME cluster node: jaxtari scene recordings
# and surrogate Jacobians (the jutari interventions are cheap and run locally).
#   sbatch tools/p1_gradient_calibration/p1_gradcal.sbatch      (from the worktree root)
#   sbatch --export=ALL,GAMES="ms_pacman robotank" ...           (a subset of games)
#SBATCH --job-name=p1_gradcal
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
set -uo pipefail
WT=${WT:-/cluster/maier/UVCS_p1gradcal}
PY=${PY:-/cluster/maier/UnderstandingVCS/.venv/bin/python}
cd "$WT"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
R=results/p1_gradcal
mkdir -p $R/logs $R/scenes $R/jacobians
GAMES=${GAMES:-"pong freeway space_invaders seaquest ms_pacman road_runner montezuma_revenge robotank elevator_action breakout"}
SETTINGS=10:0,3:0,30:0,10:0.25,10:1
echo "=== node=$(hostname) $(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD) ==="

# smoke test: tiny scene, one setting; stop if the environment is broken
$PY tools/p1_gradient_calibration/record_scene.py --game pong --scenes 5 --hmax 2 --out $R/smoke \
  && $PY tools/p1_gradient_calibration/jacobian.py $R/smoke/pong_f5.npz --settings 10:0 --out $R/smoke \
  || { echo "SMOKE FAILED"; exit 1; }
echo "=== smoke ok $(date -u +%FT%TZ) ==="

printf '%s\n' $GAMES | xargs -P 9 -I{} sh -c \
  "$PY tools/p1_gradient_calibration/record_scene.py --game {} --scenes 120,240,360 --hmax 64 > $R/logs/record_{}.log 2>&1"
echo "=== recordings done $(date -u +%FT%TZ): $(ls $R/scenes/*.npz | wc -l) scenes ==="

ls $R/scenes/*.npz | xargs -P 24 -I{} sh -c \
  "$PY tools/p1_gradient_calibration/jacobian.py {} --settings $SETTINGS > $R/logs/jacobian_\$(basename {} .npz).log 2>&1"
echo "=== jacobians done $(date -u +%FT%TZ): $(ls $R/jacobians/*.npz | wc -l) files ==="
grep -l "Error\|Traceback\|forward !=" $R/logs/*.log && echo "SOME RUNS FAILED"
echo "=== DONE $(date -u +%FT%TZ) ==="
