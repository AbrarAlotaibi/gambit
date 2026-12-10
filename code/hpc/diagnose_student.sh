#!/bin/bash
# ==============================================================================
# Which student artifact actually reproduces the validated judge?
#
# The QLoRA-served student scored kappa 0.41 / FP 37% against its recorded
# kappa 0.69 / FP 6.3% - high recall, catastrophic false positives, which is what an
# UNFINE-TUNED base looks like (killing FPs was the entire point of the distillation).
# So the suspicion is that vLLM registers the adapter but does not apply it.
#
# Rather than argue about it, serve all three and score each on the same held-out set:
#   A  base + LoRA, requested as the ADAPTER   (what run_hpc.slurm serves today)
#   B  base + LoRA, requested as the BASE      (adapter deliberately bypassed)
#   C  the MERGED model from distill/merge_lora.py
#
# Reading the result:
#   A == B                  -> the adapter is a no-op; vLLM is not applying it
#   A != B and A ~ 0.69     -> QLoRA works, something else was wrong
#   C ~ 0.69                -> use the merged model; nf4(W+BA) is empirically fine here
#   none reach 0.69         -> the problem is upstream of serving (prompt/template/quant)
#
# Usage (login node):  sbatch hpc/diagnose_student.sh   (or bash it inside an salloc)
# ==============================================================================
#SBATCH --job-name=stu-diag
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/stu_diag_%j.log
set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
CONDA_ENV="${CONDA_ENV:-repro_vllm}"
ADAPTER="${REPO_DIR}/checkpoints/judge_student_qwen7b_e7"
LOG_DIR="${REPO_DIR}/logs"; mkdir -p "$LOG_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
export PATH="${CONDA_PREFIX}/bin:$PATH"
cd "$REPO_DIR"

PIDS=()
trap 'for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done' EXIT

wait_name(){ local port="$1" name="$2" t=0
  until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$name\""; do
    sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || { log "TIMEOUT $name on :$port"; return 1; }
  done; log "$name ready on :$port"; }

# ── A/B: base served with the adapter attached ───────────────────────────────
log "serving Qwen2.5-7B base + LoRA on :5024"
CUDA_VISIBLE_DEVICES=0 vllm serve "${MODELS_DIR}/Qwen2.5-7B-Instruct" \
  --host 127.0.0.1 --port 5024 --served-model-name judge-student-base \
  --dtype bfloat16 --quantization bitsandbytes --load-format bitsandbytes --enforce-eager \
  --gpu-memory-utilization 0.30 --max-model-len 4096 --max-num-seqs 12 \
  --enable-lora --max-lora-rank 32 \
  --lora-modules "judge-student-qwen7b=${ADAPTER}" \
  --chat-template "${ADAPTER}/chat_template.jinja" \
  > "${LOG_DIR}/diag_lora_${SLURM_JOB_ID:-0}.log" 2>&1 &
PIDS+=($!)
wait_name 5024 judge-student-qwen7b || exit 1

# ── C: the merged model ──────────────────────────────────────────────────────
if [ -d "${MODELS_DIR}/judge-student-qwen7b" ]; then
    log "serving MERGED judge-student-qwen7b on :5025"
    CUDA_VISIBLE_DEVICES=0 vllm serve "${MODELS_DIR}/judge-student-qwen7b" \
      --host 127.0.0.1 --port 5025 --served-model-name judge-student-merged \
      --dtype bfloat16 --quantization bitsandbytes --load-format bitsandbytes --enforce-eager \
      --gpu-memory-utilization 0.30 --max-model-len 4096 --max-num-seqs 12 \
      > "${LOG_DIR}/diag_merged_${SLURM_JOB_ID:-0}.log" 2>&1 &
    PIDS+=($!)
    wait_name 5025 judge-student-merged || log "WARN merged server failed; skipping C"
else
    log "WARN ${MODELS_DIR}/judge-student-qwen7b absent; skipping C"
fi

# ── Score each on the SAME gold-labelled held-out set ────────────────────────
score(){ # <label> <url> <model>
  log "=== $1 : model=$3 url=$2 ==="
  JUDGE_STUDENT_URL="$2" JUDGE_STUDENT_MODEL="$3" \
    python scripts/verify_student_served.py \
      --out "${LOG_DIR}/diag_$1_${SLURM_JOB_ID:-0}.json" 2>&1 |
    grep -E "^\[verify\] (v3_gold|run_holdout|stress|PASS|FAIL|ERROR)"
}

score "A_adapter" "http://127.0.0.1:5024" "judge-student-qwen7b"
score "B_base"    "http://127.0.0.1:5024" "judge-student-base"
if curl -s -m 3 http://127.0.0.1:5025/v1/models 2>/dev/null | grep -q judge-student-merged; then
    score "C_merged" "http://127.0.0.1:5025" "judge-student-merged"
fi

log "done. A==B means the adapter is not being applied."
