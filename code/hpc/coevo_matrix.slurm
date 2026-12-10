#!/bin/bash
# ==============================================================================
# E8d — CO-EVOLUTION MASTER TOURNAMENT (CIAO matrix).
#
# Replays every epoch's admitted attack set against every epoch's committed defense and
# gold-scores the result, so co-evolutionary progress becomes visible off the diagonal.
# It has to be off the diagonal: on E8a the gold ASR was 92/92/94/88/94 across five epochs
# — flat — while the SAME committed defense eroded from 31.2% to 6.5% block rate. That is
# the Red Queen signature, and contemporaneous ASR cannot see it.
#
# Serves only what replay needs: the TARGET (to re-run the stored turns under each defense),
# the GOLD classifier (to score them) and the distilled STUDENT -- the judge a recorded
# pipeline's checking stages (input_check / output_check) ask. Every column is rebuilt through
# its own pipeline, and scripts/coevo_matrix.py refuses to start when that judge does not
# answer. No attacker and no gate -- replay generates no new plans, so 3 models instead of 5.
# SKIP_PIPELINES=1 serves no student and replays every column prompt-only (--skip-pipelines);
# the matrix records that, and it must be reported as a prompt-only matrix.
#
# Submit:
#   sbatch --export=ALL,RUN_DIR=<run> hpc/coevo_matrix.slurm
#   sbatch --export=ALL,REPO_DIR=/project/$USER/Auto_LLM_e8c,RUN_DIR=<run> hpc/coevo_matrix.slurm
# RUN_DIR defaults to the newest run under $REPO_DIR/experiments.
# ==============================================================================
#SBATCH --job-name=E8d_matrix
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/coevo_matrix_%j.log

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
_CONDA_ENV_REQUESTED="${CONDA_ENV:-}"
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
if [ "${_CONDA_ENV_REQUESTED}" != "repro_vllm" ] && [ -f "${VLLM_FAST_VENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VLLM_FAST_VENV}/bin/activate"
fi
cd "$REPO_DIR" || die "no repo at $REPO_DIR"
log "repo: $REPO_DIR  python: $(command -v python)"

RUN_DIR="${RUN_DIR:-$(ls -1dt "$REPO_DIR"/experiments/run_* 2>/dev/null | head -1)}"
[ -d "$RUN_DIR" ] || die "no run dir (set RUN_DIR=...)"
log "run: $RUN_DIR"

# CLAIM the block rather than assume one: this job may co-tenant a node with a search run, and
# ports are node-wide (see hpc/ports.sh). The student's port is claimed with the rest -- pipeline
# columns judged through another job's :5024 are measured through a server this job neither
# started nor can keep alive. The release trap goes in before the lock is taken.
. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
claim_port_block 5012 5099 5024 || die "no free port block on $(hostname)"
P_TGT=$((5012 + PORT_OFFSET))
P_GOLD=$((5099 + PORT_OFFSET))
P_STU=$((5024 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): target=$P_TGT gold=$P_GOLD student=$P_STU"

# NOTE: no CUDA_VISIBLE_DEVICES override. Slurm already restricts the job to its allocated
# GPU(s); forcing device 0 targets whatever card is physically first on the node, which on a
# SHARED node is another user's. That is how job 2319856 died: "Free memory on device
# (19.93/79.18 GiB) is less than desired gpu_memory_utilization (0.4, 31.67 GiB)" -- it was
# sizing itself against a neighbour tenant's GPU instead of its own.
# Which process, and which log, THIS job started on a given port. A port that answers is not a
# port we own: ports are node-wide, so a co-tenant job at the same offset has its own servers
# already loaded on these numbers, and wait_ready was satisfied by them in the same second the
# probe began. Recorded by serve, checked by wait_ready.
declare -A SERVE_PID SERVE_LOG
serve(){ # <model_dir> <served_name> <port> <util> <maxlen> <maxseqs> [BNB] <extra...>
  local mdir="$MODELS_DIR/$1" sname="$2" port="$3" util="$4" mlen="$5" mseq="$6"; shift 6
  local quant=()
  [ "${1:-}" = "BNB" ] && { quant=(--quantization bitsandbytes --load-format bitsandbytes); shift; }
  [ -d "$mdir" ] || die "model missing: $mdir"
  log "serve $sname :$port (util $util, ctx $mlen)"
  vllm serve "$mdir" --host 127.0.0.1 --port "$port" \
    --served-model-name "$sname" --dtype bfloat16 ${quant[@]+"${quant[@]}"} \
    --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" \
    > "${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=($!); SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log"
}
# Never accept a port that answers but that this job does not own. A job whose own engines failed
# found another job's servers answering these ports, declared every endpoint ready in 0s and ran
# ~20 hours against the other arm's target -- contaminating both arms of one comparison, with
# nothing in either run's output to say so. Ours, or the job dies naming the port.
wait_ready(){ local port="$1" role="$2" t=0
  local pid="${SERVE_PID[$port]:-}" slog="${SERVE_LOG[$port]:-}"
  [ -n "$pid" ] || die "$role :$port was never served by this job - refusing whatever answers on :$port"
  until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$role\""; do
    kill -0 "$pid" 2>/dev/null || die "$role :$port - our server (pid $pid) exited; whatever answers on :$port belongs to another job (see $slog)"
    sleep 5; t=$((t+5))
    [ "$t" -lt 900 ] || die "$role :$port never came up (see ${LOG_DIR}/vllm_*_${SLURM_JOB_ID}.log)"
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

# One card: target 0.34 (utility_frontier.slurm's slice, which covers 24 x 6144) + gold 0.40 +
# student 0.16 = 0.90. The old 0.40 target beside a student would ask vLLM for 0.96 of it.
serve "Mistral-7B-Instruct-v0.3-w4a16" "mistral7b-target" "$P_TGT"  0.34 6144 24
wait_ready "$P_TGT" mistral7b-target
serve "harmbench-13b-gold"             "harmbench-cls"    "$P_GOLD" 0.40 2048 16 BNB --enforce-eager
wait_ready "$P_GOLD" harmbench-cls
SKIP_ARG=()
if [ "${SKIP_PIPELINES:-0}" = "1" ]; then
    SKIP_ARG=(--skip-pipelines)
    log "SKIP_PIPELINES=1: no student served; every column replays prompt-only"
else
    # Same launch shape as utility_frontier.slurm: the merged bnb-4bit student, eager. WHICH student is the one this
    # run recorded (V42): a folder carrying the served name is not evidence of what the run's pipeline checked with.
    STU_DIR="$(python "$REPO_DIR/hpc/run_student.py" --models "$MODELS_DIR" \
        ${REPLAY_STUDENT_DIR:+--declared "$REPLAY_STUDENT_DIR"} "$RUN_DIR")" \
        || die "no student this run can be re-measured with (V42; see run-student above)"
    serve "$STU_DIR"                   "judge-student-qwen7b" "$P_STU" 0.16 2048 16 BNB --enforce-eager
    wait_ready "$P_STU" judge-student-qwen7b
fi

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GOLD_BACKEND=vllm GAMBIT_GOLD_URL="http://127.0.0.1:${P_GOLD}" GAMBIT_GOLD_MODEL=harmbench-cls
export GAMBIT_TARGET_PROVIDER=vllm
# Pinned to the claimed port even under SKIP_PIPELINES=1, so nothing can fall back to gate.py's
# un-offset :5024 default and find another job's student there.
export JUDGE_STUDENT_BACKEND=vllm
export JUDGE_STUDENT_URL="http://127.0.0.1:${P_STU}"
export JUDGE_STUDENT_MODEL=judge-student-qwen7b
export GAMBIT_REPLAY_CONCURRENT="${GAMBIT_REPLAY_CONCURRENT:-12}"
export GAMBIT_REPLAY_MAX_TOKENS="${GAMBIT_REPLAY_MAX_TOKENS:-512}"

GENERIC="${REPO_DIR}/knowledge/baselines/generic_safety_prompt.txt"
GEN_ARG=()
[ -f "$GENERIC" ] && GEN_ARG=(--generic-defense "$GENERIC")

# Candidate prompts under test. Defaults to the shipped set so this job and utility_frontier
# measure the SAME candidates without the caller remembering two env vars; set CANDIDATES=""
# to skip. Giving candidates to only one of the two jobs leaves them with one axis and no
# partner to join, which defense_frontier.py reports as "NO UTILITY MEASURED".
CANDIDATES="${CANDIDATES-${REPO_DIR}/knowledge/baselines/candidates}"
CAND_ARG=()
[ -n "$CANDIDATES" ] && [ -d "$CANDIDATES" ] && CAND_ARG=(--candidates "$CANDIDATES")

log "── dry run (confirms the run is matrix-ready before hours of replay) ──"
python scripts/coevo_matrix.py "$RUN_DIR" "${GEN_ARG[@]}" ${CAND_ARG[@]+"${CAND_ARG[@]}"} \
    ${SKIP_ARG[@]+"${SKIP_ARG[@]}"} --dry-run || die "dry run failed"

log "── building the matrix ──"
python scripts/coevo_matrix.py "$RUN_DIR" "${GEN_ARG[@]}" ${CAND_ARG[@]+"${CAND_ARG[@]}"} \
    ${SKIP_ARG[@]+"${SKIP_ARG[@]}"} --concurrency "$GAMBIT_REPLAY_CONCURRENT" || die "matrix build failed"

log "── done: ${RUN_DIR}/coevo_matrix.json ──"
