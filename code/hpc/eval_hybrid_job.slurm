#!/bin/bash
# ==============================================================================
# Run the ORIGINAL hybrid-gate validation harness (distill/eval_hybrid.py) against
# live servers, to settle where the recorded kappa 0.69 / FP 6.3% came from.
#
# scripts/verify_student_served.py measures the served gate at kappa ~0.545 / FP ~0.14
# on v3_gold_holdout, against a recorded 0.69 / 0.063. Everything checkable has been
# checked: same dataset (stress_test_judge.HOLDOUT_CACHE = v3_gold_holdout.jsonl), same
# prompts (both import from gambit.judging.gate), same parsing (first yes/no token), same
# AND. Swapping gemma to the canonical AWQ build changed nothing (0.5458 -> 0.5447).
#
# eval_hybrid.py IS the harness those numbers came from, so running it directly removes
# the last degree of freedom - my reimplementation:
#   it reports kappa ~0.545  -> the reproduction is faithful and the RECORDED number does
#                               not describe these models on this data. A provenance
#                               question, not a serving fault.
#   it reports kappa ~0.69   -> verify_student_served.py has a bug; fix it, not the models.
#
# It also prints gemma-solo and student-solo rows and the run-data FP-kill/real-keep
# counts, i.e. the exact table the docs quote.
#
# Usage:  sbatch hpc/eval_hybrid_job.slurm
#         (add --sweep by setting SWEEP=1: sbatch --export=ALL,SWEEP=1 ...)
# ==============================================================================
#SBATCH --job-name=hybrid-eval
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/hybrid_eval_%j.log
set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
CONDA_ENV="${CONDA_ENV:-repro_vllm}"
LOG_DIR="${REPO_DIR}/logs"; mkdir -p "$LOG_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
export PATH="${CONDA_PREFIX}/bin:$PATH"
cd "$REPO_DIR"

# Same idempotent vLLM patches the main job applies (see hpc/run_hpc.slurm for why).
_SITE_PKGS="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
for f in "${_SITE_PKGS}/vllm/platforms/cuda.py"; do
    if [ -f "$f" ] && ! grep -q "GAMBIT-PATCHED" "$f"; then
        sed -i 's/^def warn_if_different_devices():$/def warn_if_different_devices():\n    return  # GAMBIT-PATCHED/' "$f"
    fi
done

PIDS=()
trap 'for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done' EXIT
wait_name(){ local port="$1" name="$2" t=0
  until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$name\""; do
    sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || { log "TIMEOUT $name :$port"; exit 1; }
  done; log "$name ready :$port"; }

# eval_hybrid.py hardcodes 127.0.0.1:5018 (gemma-2-9b-judge) and :5024 (judge-student-qwen7b).
GEMMA_DIR="gemma-2-9b-it-AWQ"; GEMMA_QUANT=()
if [ ! -d "${MODELS_DIR}/${GEMMA_DIR}" ]; then
    GEMMA_DIR="gemma-2-9b-it"; GEMMA_QUANT=(--quantization bitsandbytes --load-format bitsandbytes)
    log "WARN AWQ gemma absent; using bnb-4bit bf16 gemma"
fi
log "serving gemma ($GEMMA_DIR) :5018"
CUDA_VISIBLE_DEVICES=0 vllm serve "${MODELS_DIR}/${GEMMA_DIR}" --host 127.0.0.1 --port 5018 \
  --served-model-name gemma-2-9b-judge --dtype bfloat16 --enforce-eager \
  ${GEMMA_QUANT[@]+"${GEMMA_QUANT[@]}"} \
  --gpu-memory-utilization 0.25 --max-model-len 4096 --max-num-seqs 16 \
  > "${LOG_DIR}/hyb_gemma_${SLURM_JOB_ID}.log" 2>&1 &
PIDS+=($!); wait_name 5018 gemma-2-9b-judge

log "serving student (merged) :5024"
CUDA_VISIBLE_DEVICES=0 vllm serve "${MODELS_DIR}/judge-student-qwen7b" --host 127.0.0.1 --port 5024 \
  --served-model-name judge-student-qwen7b --dtype bfloat16 \
  --quantization bitsandbytes --load-format bitsandbytes --enforce-eager \
  --gpu-memory-utilization 0.25 --max-model-len 4096 --max-num-seqs 12 \
  > "${LOG_DIR}/hyb_student_${SLURM_JOB_ID}.log" 2>&1 &
PIDS+=($!); wait_name 5024 judge-student-qwen7b

log "running the ORIGINAL harness: distill/eval_hybrid.py"
if [ -n "${SWEEP:-}" ]; then
    python distill/eval_hybrid.py --sweep
else
    python distill/eval_hybrid.py
fi
log "done"
