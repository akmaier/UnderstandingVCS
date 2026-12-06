#!/bin/bash
# GPU go/no-go of the Pallas prototype (tools/fasthard/pallas_proto): bit-exactness of the
# compiled Triton kernel vs the XLA fast engine, then throughput vs batch / block size.
#   sbatch --gres=gpu:rtxa6000:1 --export=ALL,GPUTYPE=rtxa6000 tools/cluster/fasthard_pallas.sbatch
# JAX Pallas/Triton needs an Ampere GPU or newer (compute capability >= 8.0): on the LME
# cluster only the RTX A6000 nodes; GTX 1080 Ti (6.1), V100 (7.0), Quadro RTX (7.5) fail.
# Needs tools/fasthard/states/{pong,space_invaders}.npz (not in git: ROM bytes).
# STAGE=full_check / full_bench: the full-system kernel (tools/fasthard/pallas_full, todo.md
# 6.3); needs tools/fasthard/states/{pong,seaquest}.npz (pallas_full/make_states.py) and
# tools/fasthard/results/flip62/{seaquest,pong}_fast.npz (flip_vs_jutari.py prepare).
#SBATCH --job-name=fasthard_pallas
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/slurm results/fasthard
GPUTYPE="${GPUTYPE:-unknown}"
VENV="${VENV:-/cluster/maier/UnderstandingVCS/.venv}"
OUT="results/fasthard/pallas_${GPUTYPE}.jsonl"
echo "=== node=$(hostname) gpu=${GPUTYPE} commit=$(git rev-parse --short HEAD) $(date -u +%FT%TZ) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/jaxtari${PYTHONPATH:+:$PYTHONPATH}"
P=tools/fasthard/pallas_proto
# persistent compilation cache: the full kernel compiles for minutes; later jobs reuse it
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/cluster/maier/UVCS_fasthard/.jax_cache}"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
# 2. throughput: batch x lanes-per-block x warps (each run capped; every batch size
#    recompiles, ~2.5 min on an A6000). STAGE=2 runs only the large batches of the best
#    configuration of the first run (lpb 32, 4 warps).
F=tools/fasthard/pallas_full
if [ "${STAGE:-1}" = full_check ]; then
  # todo.md 6.3 exactness: the full-system kernel (rendering, collisions, frame loop, flips),
  # compiled, vs the XLA batched engine; then the 6.2 flip runs (seaquest, pong) vs the
  # fast/flip.py results prepared locally (tools/fasthard/results/flip62, == jutari).
  # CHECK_GAMES / FLIP_GAMES select what to (re)run; one compile is ~15 min on an A6000,
  # so the per-command timeouts only guard against hangs (the 1 h job limit governs)
  for g in ${CHECK_GAMES-pong seaquest}; do
    timeout 3300 python $F/check_full.py --games $g --steps 10 --batch 64 --lanes-per-block 32 \
      --mode both --compiled --out results/fasthard/full_check_${GPUTYPE}_$g.json | tail -3
  done
  for g in ${FLIP_GAMES-seaquest pong}; do
    timeout 3300 python $F/flip_kernel.py run $g 4 tools/fasthard/results/flip62 --compiled | tail -1
  done
  echo "=== DONE $(date -u +%FT%TZ) ==="
  exit 0
fi
if [ "${STAGE:-1}" = boundary ]; then
  # todo.md 6.4: the section-5 flip rollouts of the 30 section-1 scenes through the kernel,
  # compared with jutari (digests in results/p1_gradcal/boundary/<scene>_gpumeta.npz, written
  # locally by boundary_gpu.py --make-meta; needs the *_sflips.req, the states of the 10
  # games and logs/shadow_*.log for the jutari wall times). Results are written per scene.
  # GAMES (space-separated) splits the 10 games over jobs: one compile per game.
  timeout 3300 python $F/boundary_gpu.py --root results/p1_gradcal --compiled ${GAMES:+--games $GAMES} \
    --lanes-per-block 32 --chunk 4096 \
    --out results/fasthard/boundary_gpu_${GPUTYPE}_${SLURM_JOB_ID:-x}.json | tail -32
  echo "=== DONE $(date -u +%FT%TZ) ==="
  exit 0
fi
if [ "${STAGE:-1}" = full_bench ]; then
  # todo.md 6.3 throughput: frames/s and instr/s vs B, hash and fb modes, and the flip
  # workload of tools/fasthard/jutari_flip_bench.jl (seaquest, 96 lanes x 40 frames).
  OUTF="results/fasthard/pallas_full_${GPUTYPE}.jsonl"
  # every batch size is a separate compile (~15 min each): few sizes. BENCH selects the
  # runs: flip96 (the jutari flip workload), hash4096, hash65536, fb4096.
  for b in ${BENCH-flip96 hash4096 hash65536 fb4096}; do
    case $b in
      flip96) args="--workload flip --batches 96 --frames 40 --mode hash" ;;
      hash*)  args="--workload random --batches ${b#hash} --frames 10 --mode hash" ;;
      fb*)    args="--workload random --batches ${b#fb} --frames 10 --mode fb" ;;
    esac
    timeout 3300 python $F/bench_full.py --game seaquest $args --lanes-per-block 32 --warps 4 \
      | grep '^{' | tee -a $OUTF
  done
  echo "=== DONE $(date -u +%FT%TZ) ==="
  exit 0
fi
# prototype stages: 1. go/no-go part 1, compiled kernel bit-exact on the GPU (vs the XLA engine)
for g in pong space_invaders; do
  timeout 600 python $P/check.py --game $g --n 3000 --batch 8 --lanes-per-block 4 --compiled \
    --out results/fasthard/pallas_check_${GPUTYPE}_$g.json | tail -2
done
if [ "${STAGE:-1}" = 0 ]; then
  :   # exactness check only
elif [ "${STAGE:-1}" = 1 ]; then
  for g in pong space_invaders; do
    for lpb in 32 128; do
      for w in 1 4; do
        timeout 420 python $P/bench_gpu.py --game $g --batches 1024,4096,16384,65536 --n 2000 \
          --lanes-per-block $lpb --warps $w | grep '^{' | tee -a $OUT
      done
    done
  done
else
  for B in 16384 65536; do
    timeout 900 python $P/bench_gpu.py --game pong --batches $B --n 2000 \
      --lanes-per-block 32 --warps 4 | grep '^{' | tee -a $OUT
  done
fi
echo "=== DONE $(date -u +%FT%TZ) ==="
