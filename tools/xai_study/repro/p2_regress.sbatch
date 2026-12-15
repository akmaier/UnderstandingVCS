#!/bin/bash
# p2_regress.sbatch — Paper 2 regression check, first half: re-run the battery on one game.
#
# Runs every runner listed in tools/xai_study/repro/p2_regress_runners.txt on ONE game with
# its default settings (the shared testbed: seed 0, 90-frame prefix, 15-frame horizon),
# NPAR at a time, and logs each runner's wall time, peak memory and exit code to
# $LOGDIR/timing.tsv (plus one log per runner). Second half: p2_regress_compare.py.
# Results of the 2026-12-11 run: p2_regress_check.md.
#
# The runners write their records into tools/xai_study/phase*/out/ of the checkout they run
# in, overwriting the committed ones. So run in a SEPARATE checkout of the commit under test,
# e.g. `git worktree add --detach ../p2_regress HEAD`, with
#   - the ROMs (gitignored) in its xitari/roms/ or tools/rom_sweep/roms/ (symlinks are fine),
#   - an instantiated jutari/ (copying jutari/Manifest.toml from your main checkout keeps the
#     package versions you already have).
# Submit from the root of that checkout (the job runs in SLURM_SUBMIT_DIR):
#   mkdir -p results/slurm             # the --output directory must exist before sbatch
#   sbatch --export=ALL,GAME=pong tools/xai_study/repro/p2_regress.sbatch
#   GAMES="breakout space_invaders seaquest ms_pacman qbert" \
#     sbatch --export=ALL --array=0-4%2 tools/xai_study/repro/p2_regress.sbatch
# Add your site's --partition / --qos / --exclude on the command line. Without Slurm,
# `GAME=pong bash tools/xai_study/repro/p2_regress.sbatch` from the checkout root works too.
#
# Optional env: JULIA_BIN (default: julia on PATH), NPAR (default: the CPUs Slurm gives),
# LOGDIR (default: results/p2_regress/<game>).
# Measured 2026-12-11: 2-8 min per runner, 12-16 min per game on 8 cores (about 82 core-min),
# peak memory 1.2 GB per runner process.
#SBATCH --job-name=p2_regress
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/%x-%A_%a.out
set -euo pipefail
export REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
export JULIA="${JULIA_BIN:-julia}"
NPAR="${NPAR:-${SLURM_CPUS_PER_TASK:-8}}"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${GAMES:-}" ]; then
  read -r -a _games <<< "$GAMES"
  GAME="${_games[$SLURM_ARRAY_TASK_ID]}"
fi
export GAME="${GAME:?set GAME, or GAMES together with --array}"
export LOGDIR="${LOGDIR:-$REPO/results/p2_regress/$GAME}"
RUNNERS="$REPO/tools/xai_study/repro/p2_regress_runners.txt"
[ -f "$RUNNERS" ] || { echo "FATAL: $RUNNERS not found; submit from the checkout root"; exit 1; }
# one core per runner process; parallelism comes from running NPAR runners at once
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
mkdir -p "$LOGDIR"

echo "node=$(hostname) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) game=$GAME start=$(date -u +%FT%TZ)"
# compile once before the parallel runs, so the runners do not race to precompile
JULIA_NUM_PRECOMPILE_TASKS="$NPAR" "$JULIA" --project="$REPO/jutari" \
  -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using JuTari; println("JuTari ready, julia ", VERSION)'
echo "precompiled=$(date -u +%FT%TZ)"

# GNU time gives wall time and peak memory; without it only the wall time is logged
export GNU_TIME=0
/usr/bin/time -f '%e' true > /dev/null 2>&1 && GNU_TIME=1
run_one() {
  local name path flag t0 rc=0
  IFS='|' read -r name path flag <<< "$1"
  t0=$(date +%s)
  if [ "$GNU_TIME" = 1 ]; then
    /usr/bin/time -f "%e %M" -o "$LOGDIR/$name.time" \
      "$JULIA" --project="$REPO/jutari" "$REPO/tools/xai_study/$path" "$flag" "$GAME" \
      > "$LOGDIR/$name.log" 2>&1 || rc=$?
  else
    "$JULIA" --project="$REPO/jutari" "$REPO/tools/xai_study/$path" "$flag" "$GAME" \
      > "$LOGDIR/$name.log" 2>&1 || rc=$?
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$t0" "$(date +%s)" "$rc" \
    "$(tail -1 "$LOGDIR/$name.time" 2>/dev/null || echo)" >> "$LOGDIR/timing.tsv"
}
export -f run_one
printf 'name\tstart\tend\trc\telapsed_s maxrss_kb\n' > "$LOGDIR/timing.tsv"
grep -v -e '^#' -e '^[[:space:]]*$' "$RUNNERS" | xargs -P "$NPAR" -I{} bash -c 'run_one "$@"' _ {}
echo "end=$(date -u +%FT%TZ) failed=$(awk -F'\t' 'NR>1 && $4!=0' "$LOGDIR/timing.tsv" | wc -l)"
