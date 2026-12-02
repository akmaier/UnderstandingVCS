#!/bin/bash
# FASTHARD stage 4 GPU measurement plan in one job (tools/fasthard/bench.py).
# PART=a: seaquest hash (1..16384), hash with XLA command buffers for while/conditional,
#         fb, + the stage-3 vmap baseline.
# PART=b: pong hash + fb, + seaquest hash with unroll 4 / without device conds.
# Submit from the repo root of a checkout/worktree on /cluster/<user>:
#   mkdir -p results/slurm
#   sbatch --gres=gpu:rtxa6000:1 --export=ALL,GPUTYPE=rtxa6000,PART=a tools/cluster/fasthard_stage4.sbatch
# Booted states: tools/fasthard/states/<game>.npz (copied from a laptop; not in git).
#SBATCH --job-name=fasthard_s4
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/slurm results/fasthard
GPUTYPE="${GPUTYPE:-unknown}"
PART="${PART:-a}"
VENV="${VENV:-/cluster/maier/UnderstandingVCS/.venv}"
OUT="results/fasthard/s4_${GPUTYPE}_${PART}.jsonl"
echo "=== node=$(hostname) gpu=${GPUTYPE} part=${PART} commit=$(git rev-parse --short HEAD) $(date -u +%FT%TZ) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
lscpu | grep -E "Model name|^CPU\(s\)" || true
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/jaxtari${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY' || exit 1
import os, jax, jaxtari
here = os.path.realpath(os.path.join(os.getcwd(), "jaxtari"))
src = os.path.realpath(jaxtari.__file__)
assert src.startswith(here + os.sep), f"FATAL: imported jaxtari from {src}, expected under {here}"
assert any(d.platform == "gpu" for d in jax.devices()), f"FATAL: no GPU: {jax.devices()}"
print("jaxtari", src, "| jax", jax.__version__, jax.devices())
PY
B="python tools/fasthard/bench.py --cache-dir /cluster/maier/.jax_cache --out $OUT --frames 2 --repeats 1 --max-seconds 120"
if [ "$PART" = a ]; then
  $B --game seaquest --engine batched --mode hash --batches 1,64,256,1024,4096,16384,65536
  XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL" \
    $B --game seaquest --engine batched --mode hash --batches 1,256,4096,16384 --tag cmdbuf
  $B --game seaquest --engine batched --mode fb --batches 1,256,4096
  $B --game seaquest --engine vmap --batches 1,64 --max-seconds 60
else
  $B --game pong --engine batched --mode hash --batches 1,64,256,1024,4096,16384,65536
  $B --game pong --engine batched --mode fb --batches 1,256,4096
  $B --game seaquest --engine batched --mode hash --unroll 4 --batches 1,256,4096
  $B --game seaquest --engine batched --mode hash --no-conds --batches 1,256,4096,16384
  XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL" \
    $B --game seaquest --engine batched --mode hash --no-conds --unroll 4 --batches 256,4096,16384 --tag cmdbuf
fi
echo "=== DONE $(date -u +%FT%TZ) ==="
