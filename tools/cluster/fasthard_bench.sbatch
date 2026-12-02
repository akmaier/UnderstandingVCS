#!/bin/bash
# FASTHARD stage-4 GPU throughput (tools/fasthard/bench.py). Submit from the repo root
# of a checkout/worktree on /cluster/<user> (mkdir -p results/slurm first), e.g.:
#   sbatch --gres=gpu:rtxa6000:1 --export=ALL,GPUTYPE=rtxa6000,ENGINE=vmap,GAMES=seaquest tools/cluster/fasthard_bench.sbatch
# Comma lists in --export are split by sbatch: pass BATCHES=1:64:256 (':' -> ',').
# Booted states: tools/fasthard/states/<game>.npz (copied from a laptop; not in git).
#SBATCH --job-name=fasthard_bench
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/slurm results/fasthard

GPUTYPE="${GPUTYPE:-unknown}"
VENV="${VENV:-/cluster/maier/UnderstandingVCS/.venv}"
ENGINE="${ENGINE:-batched}"
MODES="${MODES:-fb}"; MODES="${MODES//:/ }"
GAMES="${GAMES:-seaquest}"; GAMES="${GAMES//:/ }"
BATCHES="${BATCHES:-1:16:64:256:1024:4096}"; BATCHES="${BATCHES//:/,}"
FRAMES="${FRAMES:-4}"
MAXS="${MAXS:-240}"
REPEATS="${REPEATS:-2}"
UNROLL="${UNROLL:-1}"
CHUNK="${CHUNK:-256}"
TAG="${TAG:-}"
# XLA_EXTRA e.g. "--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL" (pass ';' for ',')
if [ -n "${XLA_EXTRA:-}" ]; then export XLA_FLAGS="${XLA_FLAGS:-} ${XLA_EXTRA//;/,}"; fi
echo "XLA_FLAGS=${XLA_FLAGS:-}"

echo "=== node=$(hostname) gpu=${GPUTYPE} commit=$(git rev-parse --short HEAD) $(date -u +%FT%TZ) ==="
nvidia-smi || echo "WARN: nvidia-smi returned non-zero — continuing"
source "$VENV/bin/activate"
export PYTHONPATH="$PWD/jaxtari${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import os, jax, jaxtari
here = os.path.realpath(os.path.join(os.getcwd(), "jaxtari"))
src = os.path.realpath(jaxtari.__file__)
assert src.startswith(here + os.sep), f"FATAL: imported jaxtari from {src}, expected under {here}"
assert any(d.platform == "gpu" for d in jax.devices()), f"FATAL: no GPU: {jax.devices()}"
print("jaxtari", src, "| jax", jax.__version__, jax.devices())
PY
for g in $GAMES; do for m in $MODES; do
  python tools/fasthard/bench.py --game "$g" --engine "$ENGINE" --mode "$m" \
    --batches "$BATCHES" --frames "$FRAMES" --max-seconds "$MAXS" --repeats "$REPEATS" \
    --unroll "$UNROLL" --chunk "$CHUNK" \
    --cache-dir /cluster/maier/.jax_cache \
    --out "results/fasthard/bench_${GPUTYPE}_${ENGINE}${TAG}.jsonl"
done; done
echo "=== DONE $(date -u +%FT%TZ) ==="
