#!/bin/bash
# GPU go/no-go of the Pallas prototype (tools/fasthard/pallas_proto): bit-exactness of the
# compiled Triton kernel vs the XLA fast engine, then throughput vs batch / block size.
#   sbatch --gres=gpu:rtxa6000:1 --export=ALL,GPUTYPE=rtxa6000 tools/cluster/fasthard_pallas.sbatch
# JAX Pallas/Triton needs an Ampere GPU or newer (compute capability >= 8.0): on the LME
# cluster only the RTX A6000 nodes; GTX 1080 Ti (6.1), V100 (7.0), Quadro RTX (7.5) fail.
# Needs tools/fasthard/states/{pong,space_invaders}.npz (not in git: ROM bytes).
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
# 1. go/no-go part 1: compiled kernel bit-exact on the GPU (vs the XLA engine)
for g in pong space_invaders; do
  timeout 600 python $P/check.py --game $g --n 3000 --batch 8 --lanes-per-block 4 --compiled \
    --out results/fasthard/pallas_check_${GPUTYPE}_$g.json | tail -2
done
# 2. throughput: batch x lanes-per-block x warps (each run capped; every batch size
#    recompiles, ~2.5 min on an A6000). STAGE=2 runs only the large batches of the best
#    configuration of the first run (lpb 32, 4 warps).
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
