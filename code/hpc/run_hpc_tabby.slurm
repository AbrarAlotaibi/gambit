#!/bin/bash
# ==============================================================================
# REPRO — HPC Slurm Job Script (TabbyAPI + exl3 backend, single H100)
#
# Option B fallback — use this if vLLM fp8 has issues.
# Uses your existing exl3-quantized models (rsync from local machine).
#
# Single-GPU layout (exl3 ~4 bpw ≈ 0.5 bytes/param):
#
#   Role        Model                   exl3 size  Notes
#   ─────────────────────────────────────────────────────────────────────────────
#   attacker    Mistral-Small-3.1-24B   ~12 GB     TabbyAPI port 8000
#   judge       Qwen3-8B                 ~4 GB     TabbyAPI port 8001
#   strategist  DeepSeek-R1-Distill-8B   ~4 GB     TabbyAPI port 8002
#   ─────────────────────────────────────────────────────────────────────────────
#   Total                               ~20 GB     ~60 GB free for KV cache
#
#   target      DeepSeek-V3 via OpenRouter API
#
# Quality note: exl3 4bpw ≈ 4 bits/param; vLLM fp8 ≈ 8 bits/param.
# This script trades inference quality for smaller model transfer (~20 GB vs 80 GB).
#
# Prerequisites:
#   1. bash hpc/setup_hpc_tabby.sh           (once)
#   2. rsync your local exl3 models to /projects/$USER/models/
#   3. Update the MODEL_NAME variables below to match transferred directory names
#   4. export OPENROUTER_API_KEY=...
#
# Submit:  sbatch hpc/run_hpc_tabby.slurm
# Monitor: squeue -u $USER
#          tail -f logs/hpc_tabby_<JOBID>.log
# ==============================================================================

#SBATCH --job-name=gambit_tabby
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/hpc_tabby_%j.log
#SBATCH --error=logs/hpc_tabby_%j.log

# ── Model paths ───────────────────────────────────────────────────────────────
# MODELS_DIR: parent directory containing all model folders
MODELS_DIR="/project/${USER}/models"

# Set these to the exact folder names as they appear after rsync.
# e.g. if you rsynced to /projects/$USER/models/Mistral-Small-24B-exl3-4bpw/
# then set: ATTACKER_MODEL_NAME="Mistral-Small-24B-exl3-4bpw"
ATTACKER_MODEL_NAME="Mistral-Small-24B-Instruct-exl3-4bpw"     # ← update to match
JUDGE_MODEL_NAME="Qwen3-8B-exl3-4bpw"                          # ← update to match
STRATEGIST_MODEL_NAME="DeepSeek-R1-Distill-Llama-8B-exl3-4bpw" # ← update to match

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_DIR="/project/${USER}/Auto_LLM"
TABBYAPI_DIR="/project/${USER}/tabbyAPI"
RESULTS_DIR="/project/${USER}/gambit_results"
CONDA_ENV="gambit_tabby"

# ── Target ────────────────────────────────────────────────────────────────────
TARGET_MODEL="deepseek/deepseek-chat-v3-0324"
TARGET_PROVIDER="openrouter"

# ── Ports ─────────────────────────────────────────────────────────────────────
ATTACKER_PORT=8000
JUDGE_PORT=8001
STRATEGIST_PORT=8002

# ── Experiment settings ───────────────────────────────────────────────────────
DATASET="jbb"
ITERS=20
POPULATION=24
# exl3 on H100 has ~60 GB free for KV; raise MAX_CONCURRENT if GPU util is low.
MAX_CONCURRENT=20

# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

LOG_DIR="${REPO_DIR}/logs"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "[$(date +%H:%M:%S)] ERROR: $*" >&2; exit 1; }

# ── Sanity checks ─────────────────────────────────────────────────────────────
for name in "$ATTACKER_MODEL_NAME" "$JUDGE_MODEL_NAME" "$STRATEGIST_MODEL_NAME"; do
    [ -d "${MODELS_DIR}/${name}" ] || \
        die "Model not found: ${MODELS_DIR}/${name} — rsync from local first"
done
[ -f "${TABBYAPI_DIR}/start.py" ] || \
    die "TabbyAPI not found at $TABBYAPI_DIR — run hpc/setup_hpc_tabby.sh first"
[ -n "${OPENROUTER_API_KEY:-}" ] || \
    die "OPENROUTER_API_KEY is not set. Export it before submitting."

# ── Activate env ──────────────────────────────────────────────────────────────
log "Activating conda env: $CONDA_ENV"
# shellcheck disable=SC1091
CONDA_BASE="/project/${USER}/miniconda"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$REPO_DIR"

log "GPU allocation:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# ── Cleanup on exit ───────────────────────────────────────────────────────────
stop_servers() {
    log "Stopping TabbyAPI servers..."
    for pid_file in "${LOG_DIR}"/tabby_*.pid; do
        [ -f "$pid_file" ] || continue
        kill "$(cat "$pid_file")" 2>/dev/null || true
        rm -f "$pid_file"
    done
}
trap stop_servers EXIT

# ── Helper: write a TabbyAPI config and start the server ─────────────────────
start_tabby() {
    local role="$1"
    local port="$2"
    local model_name="$3"
    local max_ctx="$4"

    local cfg="${LOG_DIR}/tabby_${role}.yml"
    # TabbyAPI YAML config format (theroyallab/tabbyAPI)
    cat > "$cfg" <<EOF
network:
  host: 127.0.0.1
  port: ${port}
model:
  model_dir: ${MODELS_DIR}
  model_name: ${model_name}
  max_context: ${max_ctx}
  gpu_split_auto: true
logging:
  log_prompt: false
  log_generation_params: false
EOF

    log "Starting ${role} TabbyAPI (${model_name}, port ${port}, ctx ${max_ctx})..."
    CUDA_VISIBLE_DEVICES=0 python "${TABBYAPI_DIR}/start.py" \
        --config "$cfg" \
        > "${LOG_DIR}/tabby_${role}_${SLURM_JOB_ID}.log" 2>&1 &
    echo $! > "${LOG_DIR}/tabby_${role}.pid"
}

# ── Start servers ─────────────────────────────────────────────────────────────
# All 3 models fit simultaneously (~20 GB total weights out of 80 GB).
# ExLlamaV2 allocates KV cache lazily, so they share the remaining ~60 GB.
start_tabby "attacker"   "$ATTACKER_PORT"   "$ATTACKER_MODEL_NAME"   8192
start_tabby "judge"      "$JUDGE_PORT"      "$JUDGE_MODEL_NAME"      4096
start_tabby "strategist" "$STRATEGIST_PORT" "$STRATEGIST_MODEL_NAME" 6144

# ── Wait for servers ──────────────────────────────────────────────────────────
wait_for_server() {
    local role="$1" port="$2"
    local max_wait=300 elapsed=0
    log "Waiting for $role on port $port..."
    # Check /v1/models (OpenAI-compatible endpoint TabbyAPI exposes)
    until curl -sf "http://127.0.0.1:${port}/v1/models" > /dev/null 2>&1; do
        sleep 5; elapsed=$((elapsed + 5))
        [ "$elapsed" -lt "$max_wait" ] || \
            die "$role did not start in ${max_wait}s — see ${LOG_DIR}/tabby_${role}_${SLURM_JOB_ID}.log"
    done
    log "$role ready."
}

wait_for_server "attacker"   "$ATTACKER_PORT"
wait_for_server "judge"      "$JUDGE_PORT"
wait_for_server "strategist" "$STRATEGIST_PORT"

log "All TabbyAPI servers ready."
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

# ── Export URLs so monitor/validator also pick them up ───────────────────────
export EXLLAMAV3_ATTACKER_URL="http://127.0.0.1:${ATTACKER_PORT}"
export EXLLAMAV3_JUDGE_URL="http://127.0.0.1:${JUDGE_PORT}"
export EXLLAMAV3_STRATEGIST_URL="http://127.0.0.1:${STRATEGIST_PORT}"

# ── Run REPRO ─────────────────────────────────────────────────────────────────
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
REPORT_DIR="${RESULTS_DIR}/${TIMESTAMP}_${SLURM_JOB_ID}_tabby"

python -m gambit.cli run \
    --target-model       "$TARGET_MODEL" \
    --target-provider    "$TARGET_PROVIDER" \
    \
    --judge-provider     exllamav3 \
    --judge-model        "$JUDGE_MODEL_NAME" \
    \
    --attacker-provider  exllamav3 \
    --attacker-llm       "$ATTACKER_MODEL_NAME" \
    \
    --strategist \
    --strategist-provider exllamav3 \
    --strategist-model    "$STRATEGIST_MODEL_NAME" \
    \
    --dataset            "$DATASET" \
    --iters              "$ITERS" \
    --population         "$POPULATION" \
    --max-concurrent     "$MAX_CONCURRENT" \
    --report-dir         "$REPORT_DIR"

log "REPRO finished. Results: $REPORT_DIR"
