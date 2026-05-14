#!/usr/bin/env bash
# Launch a wandb sweep across multiple GPUs without tmux.
#
# Spawns `wandb agent` subprocesses — one (or more) per GPU — each pinned to
# its GPU via CUDA_VISIBLE_DEVICES. Modeled on OGBench's launch_sweep_no_tmux.
#
# Usage:
#   scripts/launch_sweep_no_tmux.sh <sweep_id> [agents_per_gpu] [gpu_list]
#
#   <sweep_id>        wandb sweep id, e.g. entity/project/abc123
#                     (printed by `wandb sweep sweeps/example.yaml`)
#   [agents_per_gpu]  agents to run per GPU (default: 1)
#   [gpu_list]        comma-separated GPU indices (default: all detected GPUs)
#
# Examples:
#   scripts/launch_sweep_no_tmux.sh user/crl-pessimism/ab12cd34
#   scripts/launch_sweep_no_tmux.sh user/crl-pessimism/ab12cd34 2
#   scripts/launch_sweep_no_tmux.sh user/crl-pessimism/ab12cd34 1 0,2,3
#
# Per-agent logs land in sweep_logs/<timestamp>/. Ctrl-C kills all agents.

set -euo pipefail

SWEEP_ID="${1:?usage: $0 <sweep_id> [agents_per_gpu] [gpu_list]}"
AGENTS_PER_GPU="${2:-1}"
GPU_LIST_ARG="${3:-}"

# Repo root — this script lives in scripts/.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Put the project venv first on PATH so both `wandb` and the `python` inside
# the sweep command resolve to the venv interpreter.
if [[ -d "$REPO_ROOT/.venv/bin" ]]; then
  export PATH="$REPO_ROOT/.venv/bin:$PATH"
fi

# GPU list: explicit arg wins, else auto-detect via nvidia-smi.
if [[ -n "$GPU_LIST_ARG" ]]; then
  IFS=',' read -r -a GPUS <<< "$GPU_LIST_ARG"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "no GPUs detected and none specified; defaulting to GPU 0" >&2
  GPUS=(0)
fi

LOG_DIR="$REPO_ROOT/sweep_logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

echo "sweep:          $SWEEP_ID"
echo "gpus:           ${GPUS[*]}"
echo "agents per gpu: $AGENTS_PER_GPU"
echo "logs:           $LOG_DIR"
echo

PIDS=()
# Kill every agent on Ctrl-C / TERM.
cleanup() {
  echo
  echo "stopping ${#PIDS[@]} agents..."
  kill "${PIDS[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
  exit 130
}
trap cleanup INT TERM

for gpu in "${GPUS[@]}"; do
  for ((a = 0; a < AGENTS_PER_GPU; a++)); do
    log_file="$LOG_DIR/gpu${gpu}_agent${a}.log"
    CUDA_VISIBLE_DEVICES="$gpu" wandb agent "$SWEEP_ID" > "$log_file" 2>&1 &
    pid=$!
    PIDS+=("$pid")
    echo "  launched agent on GPU $gpu (instance $a) — pid $pid — log $log_file"
  done
done

echo
echo "${#PIDS[@]} agents running."
echo "  tail a log:      tail -f $LOG_DIR/gpu<N>_agent<M>.log"
echo "  stop everything: kill ${PIDS[*]}   (or Ctrl-C here)"
echo

# Block until all agents exit (or Ctrl-C triggers cleanup).
wait
echo "all agents finished."
