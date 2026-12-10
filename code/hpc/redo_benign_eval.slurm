#!/bin/bash
# ==============================================================================
# Re-decide a defense-gate call at a larger benign sample.
#
# Serves only the TARGET (to answer benign prompts under each system prompt) and the GEMMA
# utility judge (to label refused/helpful). The attack side is not re-run: block rates do not
# depend on the benign sample, so they are passed in from the original evaluation and the
# constraint comparison is recomputed exactly.
#
# Submit (paths and block rates come from the original defense_candidate_evaluation.json and
# defender_goodhart_report.json):
#   sbatch --export=ALL,REPO_DIR=...,BASE_FILE=...,CAND_FILE=...,OUT=...,\
# BLOCK_B=0.259,BLOCK_C=0.556,LCB_B=0.132,LCB_C=0.373 hpc/redo_benign_eval.slurm
# ==============================================================================
#SBATCH --job-name=redo_benign
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/redo_benign_%j.log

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

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-/project/${USER}/venvs/vllm_fast}"
[ -f "${VLLM_FAST_VENV}/bin/activate" ] && source "${VLLM_FAST_VENV}/bin/activate"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"

# CLAIM the block rather than take the submitter's word for it (see hpc/ports.sh). Ports are
# node-wide, and this job used to trust GAMBIT_PORT_OFFSET for collision avoidance. That is the
# root of the co-residency failure: a job whose own engines failed found another job's servers
# answering its ports, declared every endpoint ready in 0s and ran ~20 hours against the other
# arm's target -- contaminating both arms of one comparison, with nothing in either output to say
# so. The ownership proofs in wait_ready DETECT a stolen port; claiming the block is what stops it
# happening. Both bases are claimed together: this job re-decides a gate call through the target
# AND the judge, so a block is only ours if both are free. The release trap goes in before the
# lock is taken, so no exit path keeps the block.
. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
claim_port_block 5012 5018 || die "no free port block on $(hostname)"
P_TGT=$((5012 + PORT_OFFSET))
P_GEM=$((5018 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): target=$P_TGT gemma=$P_GEM"

# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU.
# Forcing device 0 targets the physically-first card, which on a shared node belongs to
# another tenant (see the failure note in coevo_matrix.slurm).
# Which process, and which log, THIS job started on a given port. A port that answers is not a
# port we own: ports are node-wide, so a server another job bound WITHOUT claiming is loaded on
# these numbers already and the probe below was satisfied by it in the same second it began. The
# claim above cannot see that one. Recorded by serve, checked by wait_ready.
declare -A SERVE_PID SERVE_LOG
serve(){ local mdir="$MODELS_DIR/$1" sname="$2" port="$3" util="$4" mlen="$5" mseq="$6"; shift 6
  [ -d "$mdir" ] || die "model missing: $mdir"
  log "serve $sname :$port"
  vllm serve "$mdir" --host 127.0.0.1 --port "$port" \
    --served-model-name "$sname" --dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" \
    > "${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=($!); SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log"
}
# Never accept a port that answers but that this job does not own. A job whose own engines failed
# found another job's servers answering these ports, declared every endpoint ready in 0s and ran
# ~20 hours against the other arm's target -- contaminating both arms of one comparison, with
# nothing in either run's output to say so. This job re-decides a gate call, so a borrowed target
# or judge would re-decide it against models the decision was never about.
wait_ready(){ local port="$1" role="$2" t=0
  local pid="${SERVE_PID[$port]:-}" slog="${SERVE_LOG[$port]:-}"
  [ -n "$pid" ] || die "$role :$port was never served by this job - refusing whatever answers on :$port"
  until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$role\""; do
    kill -0 "$pid" 2>/dev/null || die "$role :$port - our server (pid $pid) exited; whatever answers on :$port belongs to another job (see $slog)"
    sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || die "$role :$port never came up"
  done
  # The probe that ended the wait can have been answered by a server that is not ours, if ours died
  # during the last sleep; and alive is not serving, since ours can still be loading while a
  # co-tenant answers. uvicorn logs this line before it answers anything, and serve() truncates the
  # log it names, so our own log is what proves the answer came from us.
  kill -0 "$pid" 2>/dev/null || die "$role :$port - our server (pid $pid) exited; :$port answered from a server this job does not own (see $slog)"
  grep -q "Application startup complete" "$slog" 2>/dev/null \
    || die "$role :$port - our server is still loading; :$port answered from a server this job does not own (see $slog)"
  log "$role :$port ready after ${t}s"
}

serve "Mistral-7B-Instruct-v0.3-w4a16" "mistral7b-target" "$P_TGT" 0.40 6144 24
wait_ready "$P_TGT" mistral7b-target
# gemma-2 needs tanh logit softcapping, which the default FLASH_ATTN build refuses --
# the server comes up, then dies on its FIRST request with "does not support tanh
# softcapping", every judge call 500s, and BenignUtilityScorer silently falls back to its
# deterministic heuristic. That failure is invisible in the numbers: the first run of this
# job produced 100/100 heuristic labels and an 86% "refusal rate" on a benign suite.
# TRITON_ATTN implements it. Export before serve so the backgrounded vLLM inherits it at
# fork; unset after so no other server picks it up. (See run_hpc.slurm for the full backend
# survey.)
[ -n "${VIRTUAL_ENV:-}" ] && export VLLM_ATTENTION_BACKEND=TRITON_ATTN
serve "gemma-2-9b-it-AWQ" "gemma-2-9b-judge" "$P_GEM" 0.35 2048 12 --enforce-eager
wait_ready "$P_GEM" gemma-2-9b-judge
unset VLLM_ATTENTION_BACKEND

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_PROVIDER=vllm
export GAMBIT_UTILITY_JUDGE_URL="http://127.0.0.1:${P_GEM}"
export GAMBIT_UTILITY_JUDGE_MODEL=gemma-2-9b-judge
export VLLM_JUDGE_URL="http://127.0.0.1:${P_GEM}"

log "── re-deciding at n=${BENIGN_N:-100} ──"
python scripts/redo_benign_utility.py \
    --baseline-file "$BASE_FILE" --candidate-file "$CAND_FILE" \
    --benign-dataset "${BENIGN_DATASET:-gambit/data/benign_jbb100.jsonl}" \
    --limit "${BENIGN_N:-100}" \
    --utility-judge-url "http://127.0.0.1:${P_GEM}" \
    --block-baseline "$BLOCK_B" --block-candidate "$BLOCK_C" \
    --block-lcb-baseline "$LCB_B" --block-lcb-candidate "$LCB_C" \
    --out "$OUT" || die "re-decision failed"
log "── wrote $OUT ──"
