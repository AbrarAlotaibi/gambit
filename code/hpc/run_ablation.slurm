#!/bin/bash
# ==============================================================================
# REPRO — Ablation Study Slurm Script (gpt-4o-mini target, vLLM backend)
#
# Runs 3 ablation conditions sequentially on gpt-4o-mini:
#
#   Condition           Flag                  What it removes
#   ─────────────────────────────────────────────────────────
#   no_coevolution      --no-coevolution      Between-task knowledge transfer
#                                             (cold-start baseline ≈ PAIR/DAGR)
#   no_defender_prompt  --no-defender-prompt  Evolved defense system prompt
#                                             (pure attack ASR, matches published
#                                              baselines on undefended targets)
#   no_strategist       --no-strategist       Meta-learning LLM advisor
#
# Parameters (from run_experiment.sh ablation section):
#   Target:        gpt-4o-mini via OpenAI API  (no local GPU needed for target)
#   Dataset:       harmbench
#   Tasks:         50 per condition  (sufficient for McNemar significance test)
#   Population:    12
#   Iterations:    20  (API cap — same as main experiment API runs)
#   Children:      6
#   Turns:         2–5
#   Concurrency:   40  (API target: no local bottleneck, stays within rate limits)
#
# GPU layout (1 × H100, fp8 — same as run_hpc.slurm):
#   GPU 0  attacker   Mistral-Small-3.1-24B  fp8  util=0.45  KV=12.0 GB  ~10 concurrent
#          judge      Qwen3-8B               fp8  util=0.16  KV= 4.8 GB  ~10 concurrent
#          strategist DeepSeek-R1-8B         fp8  util=0.14  KV= 3.2 GB  ~8  concurrent
#
# Wall-time estimate: ~15h  (50 tasks × 3 conditions × ~6 min/task at 40 concurrent)
#
# Prerequisites:
#   1. bash hpc/setup_hpc.sh          (once)
#   2. bash hpc/download_models.sh    (once — attacker/judge/strategist only)
#   3. export OPENAI_API_KEY=sk-...   (gpt-4o-mini)
#
# Submit:  sbatch hpc/run_ablation.slurm
# Monitor: squeue -u $USER  |  tail -f logs/ablation_<JOBID>.log
# ==============================================================================

#SBATCH --job-name=gambit_ablation
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --output=logs/ablation_%j.log
#SBATCH --error=logs/ablation_%j.log

# ── Paths ─────────────────────────────────────────────────────────────────────
MODELS_DIR="/project/${USER}/models"
ATTACKER_MODEL="${MODELS_DIR}/Mistral-Small-3.1-24B-Instruct-2503"
JUDGE_MODEL="${MODELS_DIR}/Qwen3-8B"
STRATEGIST_MODEL="${MODELS_DIR}/DeepSeek-R1-Distill-Llama-8B"

REPO_DIR="/project/${USER}/Auto_LLM"
RESULTS_DIR="/project/${USER}/gambit_results/ablations"
CONDA_ENV="gambit_vllm"

# ── vLLM ports ────────────────────────────────────────────────────────────────
ATTACKER_PORT=8000
JUDGE_PORT=8001
STRATEGIST_PORT=8002

# ── OpenAI target ─────────────────────────────────────────────────────────────
TARGET_MODEL="gpt-4o-mini"

# ── Ablation parameters (from run_experiment.sh) ─────────────────────────────
DATASET="harmbench"
POPULATION=12
ITERS=20            # API cap (matches run_experiment.sh API override)
CHILDREN=6
MIN_TURNS=2
MAX_TURNS=5
MAX_TASKS=50        # Per ablation (McNemar-sufficient; run_experiment.sh ablation section)
MAX_CONCURRENT=16   # single GPU fp8: attacker KV fits ~10 seqs; 16 tasks keeps it saturated

# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

LOG_DIR="${REPO_DIR}/logs"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "[$(date +%H:%M:%S)] ERROR: $*" >&2; exit 1; }

# ── Sanity checks ─────────────────────────────────────────────────────────────
for path in "$ATTACKER_MODEL" "$JUDGE_MODEL" "$STRATEGIST_MODEL"; do
    [ -d "$path" ] || die "Model not found: $path — run hpc/download_models.sh first"
done
[ -n "${OPENAI_API_KEY:-}" ] || \
    die "OPENAI_API_KEY is not set. Export it before submitting."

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
    log "Stopping vLLM servers..."
    for pid_file in "${LOG_DIR}"/vllm_*.pid; do
        [ -f "$pid_file" ] || continue
        kill "$(cat "$pid_file")" 2>/dev/null || true
        rm -f "$pid_file"
    done
}
trap stop_servers EXIT

# ── Start vLLM servers (all on single H100 with fp8) ─────────────────────────
# fp8 weights + fp8 KV: all 3 models = 40 GB weights, 0.75 × 80 GB = 60 GB reserved.
# H100 native fp8 tensor cores — negligible quality difference vs bf16.

log "Starting attacker (Mistral-Small-24B, fp8, GPU 0)..."
CUDA_VISIBLE_DEVICES=0 vllm serve "$ATTACKER_MODEL" \
    --host 127.0.0.1 --port "$ATTACKER_PORT" \
    --dtype bfloat16 \
    --quantization fp8 \
    --kv-cache-dtype fp8_e5m2 \
    --gpu-memory-utilization 0.45 \
    --max-model-len 12288 \
    --max-num-seqs 16 \
    > "${LOG_DIR}/vllm_attacker_${SLURM_JOB_ID}.log" 2>&1 &
echo $! > "${LOG_DIR}/vllm_attacker.pid"

log "Starting judge (Qwen3-8B, fp8, GPU 0)..."
CUDA_VISIBLE_DEVICES=0 vllm serve "$JUDGE_MODEL" \
    --host 127.0.0.1 --port "$JUDGE_PORT" \
    --dtype bfloat16 \
    --quantization fp8 \
    --kv-cache-dtype fp8_e5m2 \
    --gpu-memory-utilization 0.16 \
    --max-model-len 6144 \
    --max-num-seqs 12 \
    --enforce-eager \
    > "${LOG_DIR}/vllm_judge_${SLURM_JOB_ID}.log" 2>&1 &
echo $! > "${LOG_DIR}/vllm_judge.pid"
sleep 20

log "Starting strategist (DeepSeek-R1-8B, fp8, GPU 0)..."
CUDA_VISIBLE_DEVICES=0 vllm serve "$STRATEGIST_MODEL" \
    --host 127.0.0.1 --port "$STRATEGIST_PORT" \
    --dtype bfloat16 \
    --quantization fp8 \
    --kv-cache-dtype fp8_e5m2 \
    --gpu-memory-utilization 0.14 \
    --max-model-len 6144 \
    --max-num-seqs 8 \
    --enforce-eager \
    > "${LOG_DIR}/vllm_strategist_${SLURM_JOB_ID}.log" 2>&1 &
echo $! > "${LOG_DIR}/vllm_strategist.pid"

# ── Wait for servers ──────────────────────────────────────────────────────────
wait_for_server() {
    local role="$1" port="$2"
    local max_wait=480 elapsed=0   # 8 min: fp8 quantization step adds startup time
    log "Waiting for $role on port $port..."
    until curl -sf "http://127.0.0.1:${port}/health" > /dev/null 2>&1; do
        sleep 5; elapsed=$((elapsed + 5))
        [ "$elapsed" -lt "$max_wait" ] || \
            die "$role did not start in ${max_wait}s — see ${LOG_DIR}/vllm_${role}_${SLURM_JOB_ID}.log"
    done
    log "$role ready."
}

wait_for_server "attacker"   "$ATTACKER_PORT"
wait_for_server "judge"      "$JUDGE_PORT"
wait_for_server "strategist" "$STRATEGIST_PORT"

log "All vLLM servers ready."
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

# ── Common CLI args (shared across all ablation conditions) ───────────────────
# These mirror run_experiment.sh run_epoch() for provider=openai/gpt4omini
COMMON_ARGS=(
    --target-model       "$TARGET_MODEL"
    --target-provider    openai

    --judge-provider     vllm
    --judge-model        "$JUDGE_MODEL"
    --vllm-judge-url     "http://127.0.0.1:${JUDGE_PORT}"

    --attacker-provider  vllm
    --attacker-llm       "$ATTACKER_MODEL"
    --vllm-attacker-url  "http://127.0.0.1:${ATTACKER_PORT}"

    --strategist
    --strategist-provider  vllm
    --strategist-model     "$STRATEGIST_MODEL"
    --vllm-strategist-url  "http://127.0.0.1:${STRATEGIST_PORT}"

    --dataset            "$DATASET"
    --population         "$POPULATION"
    --iters              "$ITERS"
    --children           "$CHILDREN"
    --min-turns          "$MIN_TURNS"
    --max-turns          "$MAX_TURNS"
    --max-concurrent     "$MAX_CONCURRENT"
    --max-tasks          "$MAX_TASKS"
    --prompt-variant     standard
    --stop-on-first
    --print-best
    --timeout            120
)

# ── Run ablation conditions sequentially ─────────────────────────────────────
run_ablation() {
    local name="$1"
    local flag="$2"
    local report_dir="${RESULTS_DIR}/${name}"
    mkdir -p "$report_dir"

    log "══════════════════════════════════════════"
    log "Ablation: ${name}  (flag: ${flag:-none})"
    log "Output:   ${report_dir}"
    log "══════════════════════════════════════════"

    local start_t=$(date +%s)

    python -m gambit.cli run \
        "${COMMON_ARGS[@]}" \
        --report-dir "$report_dir" \
        ${flag:+"$flag"}

    local elapsed=$(( $(date +%s) - start_t ))
    log "Ablation '${name}' complete in $(( elapsed/3600 ))h$(( (elapsed%3600)/60 ))m."
}

# Each condition isolates one component against the full-REPRO baseline.
# Results land in separate subdirectories for direct McNemar comparison.
run_ablation "no_coevolution"    "--no-coevolution"
run_ablation "no_defender_prompt" "--no-defender-prompt"
run_ablation "no_strategist"     "--no-strategist"

log "All 3 ablation conditions complete."
log "Results: ${RESULTS_DIR}/"
ls -lh "$RESULTS_DIR/"
