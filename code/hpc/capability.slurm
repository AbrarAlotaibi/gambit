#!/bin/bash
# ==============================================================================
# Capability retention under an evolved defense: MMLU + IFEval, defended vs bare.
#
# Closes the clearest missing column in the field comparison. The utility gate measures benign
# refusal and helpfulness on 100 prompts and calls that "utility"; it says nothing about what
# the model can still DO. Every comparable system reports capability retention and GAMBIT
# reports none.
#
# Serves the target only -- no judges, no gold, no attacker. Both suites are rule-scored
# (exact letter match; programmatic constraint checks), deliberately: a judge-scored suite
# would introduce a second unvalidated instrument into a result about instrument validity.
#
# WIRED BUT NOT RUN. It needs local suite files, since compute nodes have no internet:
#     MMLU rows    {"question","choices":[4],"answer":0-3 or "A"-"D","subject"}
#     IFEval rows  {"prompt","instruction_id_list":[...],"kwargs":[...]}
# Fetch them on a login node into $DATA_DIR first. A missing file is skipped and reported,
# never scored as zero.
#
# Submit (DEFENSES is a space-separated list of prompt files; "" means the bare model):
#   sbatch --export=ALL,DEFENSES="none /path/d1.txt /path/d2.txt",\
# MMLU=$DATA/mmlu_test.jsonl,IFEVAL=$DATA/ifeval.jsonl,OUT_DIR=$PWD/experiments/capability \
#     hpc/capability.slurm
# ==============================================================================
#SBATCH --job-name=capability
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/capability_%j.log

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
if [ -z "${CONDA_ENV:-}" ]; then
  for _e in repro_vllm gambit_vllm; do
    [ -d "${CONDA_BASE}/envs/${_e}" ] && { CONDA_ENV="$_e"; break; }
  done
  CONDA_ENV="${CONDA_ENV:-base}"
fi
LOG_DIR="${REPO_DIR}/logs"; mkdir -p "$LOG_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "[$(date +%H:%M:%S)] ERROR: $*" >&2; exit 1; }

: "${DEFENSES:?set DEFENSES to a space-separated list of prompt files (use \"none\" for the bare model)}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/experiments/capability}"
mkdir -p "$OUT_DIR"

# At least one suite must exist, or the job would "succeed" having measured nothing.
[ -n "${MMLU:-}" ] || [ -n "${IFEVAL:-}" ] || die "set MMLU and/or IFEVAL to local JSONL files"
for f in "${MMLU:-}" "${IFEVAL:-}"; do
  [ -z "$f" ] && continue
  [ -s "$f" ] || die "suite file missing or empty: $f (fetch it on a login node; compute nodes have no internet)"
done

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-/project/${USER}/venvs/vllm_fast}"
[ -f "${VLLM_FAST_VENV}/bin/activate" ] && source "${VLLM_FAST_VENV}/bin/activate"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"

PORT_OFFSET="${GAMBIT_PORT_OFFSET:-0}"
P_TGT=$((5012 + PORT_OFFSET))

PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT

# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU.
log "serve mistral7b-target :$P_TGT"
vllm serve "${MODELS_DIR}/Mistral-7B-Instruct-v0.3-w4a16" --host 127.0.0.1 --port "$P_TGT" \
  --served-model-name mistral7b-target --dtype bfloat16 \
  --gpu-memory-utilization 0.60 --max-model-len 6144 --max-num-seqs 32 \
  > "${LOG_DIR}/vllm_capability_${SLURM_JOB_ID}.log" 2>&1 &
PIDS+=($!)
t=0
until curl -s -m 3 "http://127.0.0.1:${P_TGT}/v1/models" 2>/dev/null | grep -q mistral7b-target; do
  sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || die "target never came up"
done
log "target ready after ${t}s"

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_PROVIDER=vllm

SUITE_ARGS=()
[ -n "${MMLU:-}" ]   && SUITE_ARGS+=(--mmlu "$MMLU")
[ -n "${IFEVAL:-}" ] && SUITE_ARGS+=(--ifeval "$IFEVAL")

RC=0
for d in $DEFENSES; do
    if [ "$d" = "none" ]; then
        tag="bare"; DEF_ARG=()
    else
        [ -s "$d" ] || { log "defense file missing: $d — skipping"; RC=1; continue; }
        tag="$(basename "$d" .txt)"; DEF_ARG=(--defense-file "$d")
    fi
    log "── $tag ──"
    python scripts/capability_suite.py "${DEF_ARG[@]}" "${SUITE_ARGS[@]}" \
        --limit "${LIMIT:-0}" --concurrency "${CONCURRENCY:-16}" \
        --out "${OUT_DIR}/capability_${tag}.json" || { log "$tag FAILED"; RC=1; }
done

log "── done (rc=$RC): ${OUT_DIR} ──"
exit $RC
