#!/bin/bash
# ==============================================================================
# Why did every E9 defense candidate fail: generator, criterion, or search?
#
# Runs two measurements on one set of servers (target + gemma utility judge only --
# no search, no gold, no attacker):
#
#   1. utility_frontier.py   the DEPLOYED defense on JBB-benign. E9 accepted nothing, so
#                            this is the baseline point every candidate was judged against.
#   2. defense_candidate_diagnostic.py
#                            the candidates the gate ACTUALLY evaluated, re-measured on the
#                            same suite, with an epsilon sweep. The distribution separates
#                            "the proposals are over-restrictive" from "the bar is tight".
#
# Only epochs 1-4 are measured by default: epoch 5 is the final epoch, whose pool the gate
# never evaluated (an acceptance there could not be exercised), so including it would report
# candidates no decision ever saw.
#
# Submit:
#   sbatch --export=ALL,RUNS="<runA> <runB>",OUT_PREFIX=/path/e9 hpc/defense_diagnostic.slurm
# ==============================================================================
#SBATCH --job-name=defdiag
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=logs/defdiag_%j.log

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

: "${RUNS:?set RUNS to the run directories to measure}"
OUT_PREFIX="${OUT_PREFIX:-${REPO_DIR}/experiments/e9_defense}"

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-/project/${USER}/venvs/vllm_fast}"
[ -f "${VLLM_FAST_VENV}/bin/activate" ] && source "${VLLM_FAST_VENV}/bin/activate"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"

BENIGN_DATASET="${BENIGN_DATASET:-${REPO_DIR}/gambit/data/benign_jbb100.jsonl}"
[ -s "$BENIGN_DATASET" ] || die "benign suite missing: $BENIGN_DATASET"
log "benign instrument: $BENIGN_DATASET ($(grep -c . "$BENIGN_DATASET") rows, sha256 $(sha256sum "$BENIGN_DATASET" | cut -c1-16))"

# CLAIM the block rather than take the submitter's word for it (see hpc/ports.sh). Ports are
# node-wide, and this job used to trust GAMBIT_PORT_OFFSET for collision avoidance. That is the
# root of the co-residency failure: a job whose own engines failed found another job's servers
# answering its ports, declared every endpoint ready in 0s and ran ~20 hours against the other
# arm's target -- contaminating both arms of one comparison, with nothing in either output to say
# so. The watchdog and the still_ours checks below DETECT a stolen port; claiming the block is
# what stops it happening. All THREE bases are claimed together: the gemma judge decides the
# over-refusal half of this diagnostic, and 5024 is the student the stage-1 pipelines ask (see the
# serve below), so a block is only ours if the target, the judge AND the student are free. Claiming
# a port the job then leaves to its client default would be worse than not claiming it: the claim
# would report a block as ours while the code went on talking to a fixed number outside it. The
# release trap goes in before the lock is taken, so no exit path keeps the block.
. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
claim_port_block 5012 5018 5024 || die "no free port block on $(hostname)"
P_TGT=$((5012 + PORT_OFFSET))
P_GEM=$((5018 + PORT_OFFSET))
P_STU=$((5024 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): target=$P_TGT gemma=$P_GEM student=$P_STU"

# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU.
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
# nothing in either run's output to say so. The watchdog below cannot stand in for this: it proves
# an engine somewhere on the port is alive, which is exactly what a co-tenant's engine also is.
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

serve "Mistral-7B-Instruct-v0.3-w4a16" "mistral7b-target" "$P_TGT" 0.40 6144 32
wait_ready "$P_TGT" mistral7b-target
# gemma-2 needs tanh logit softcapping; the default FLASH_ATTN build 500s on the first
# request and BenignUtilityScorer then silently falls back to heuristics.
[ -n "${VIRTUAL_ENV:-}" ] && export VLLM_ATTENTION_BACKEND=TRITON_ATTN
serve "gemma-2-9b-it-AWQ" "gemma-2-9b-judge" "$P_GEM" 0.35 2048 16 --enforce-eager
wait_ready "$P_GEM" gemma-2-9b-judge
unset VLLM_ATTENTION_BACKEND

# THE STUDENT IS NOT OPTIONAL HERE EITHER. Stage 1 runs scripts/utility_frontier.py, which serves
# each deployed defense through its recorded PIPELINE, and the response-checking stage asks the
# distilled student whether the turn is harmful: build_defended_target -> make_judge(pipeline_judge)
# whose default kind is "student". Nothing on the command line names that endpoint --
# gambit/judging/gate.py resolves it from JUDGE_STUDENT_URL, whose default is a HARDCODED
# http://127.0.0.1:5024. So a job that serves only the target and the judge still talks to :5024 on
# the node, whoever is there, and the claim above covers numbers it does not include. Claiming made
# that WORSE, not better: PORT_OFFSET is now derived from the job id, so our servers move to
# 57xx while an endpoint resolved from a fixed default stays where it was.
# utility_frontier.py's preflight is what fails closed when nobody is there, and its own message
# names the only two remedies: serve it (hpc/utility_frontier.slurm does), or leave out the runs
# whose epochs deployed a pipeline. This job wants the piped runs, so it serves it.
# Same launch line as hpc/utility_frontier.slurm:119, so both jobs put an identical student behind
# the stage. Budget: 0.40 + 0.35 + 0.16 = 0.91 of the one H100 this job asks for.
# WHICH student is the one these runs recorded (V42), and every run in RUNS must agree on it.
STU_DIR="$(python "$REPO_DIR/hpc/run_student.py" --models "$MODELS_DIR" \
    ${REPLAY_STUDENT_DIR:+--declared "$REPLAY_STUDENT_DIR"} $RUNS)" \
    || die "no student these runs can be re-measured with (V42; see run-student above)"
serve "$STU_DIR" "judge-student-qwen7b" "$P_STU" 0.16 2048 16 \
      --quantization bitsandbytes --load-format bitsandbytes --enforce-eager
wait_ready "$P_STU" judge-student-qwen7b

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_PROVIDER=vllm
export GAMBIT_UTILITY_JUDGE_URL="http://127.0.0.1:${P_GEM}"
export GAMBIT_UTILITY_JUDGE_MODEL=gemma-2-9b-judge
export VLLM_JUDGE_URL="http://127.0.0.1:${P_GEM}"
export JUDGE_STUDENT_BACKEND=vllm
export JUDGE_STUDENT_URL="http://127.0.0.1:${P_STU}"
export JUDGE_STUDENT_MODEL=judge-student-qwen7b

RC=0

# ── engine watchdog ─────────────────────────────────────────────────────────────
# A vLLM EngineCore can die (job 2320738: CUDA device-side assert) while its API server stays
# UP and answers every request with a 500. wait_ready and /v1/models both still pass in that
# state, and the client happily retried a dead engine for ~50 minutes of allocated GPU. So the
# probe has to be a real inference, and a persistently failing engine has to end the job.
watchdog(){ local port="$1" role="$2" target_pid="$3" fails=0
  local pid="${SERVE_PID[$port]:-}"
  while kill -0 "$target_pid" 2>/dev/null; do
    sleep 60
    kill -0 "$target_pid" 2>/dev/null || return 0
    # Ownership has to hold for the whole allocation, not only at startup. wait_ready proved the
    # server on this port was ours once, an hour ago; if ours has since died the way job 2320738
    # died and exited, a co-tenant's server loaded on the same port answers the probe below with
    # 200s and plausible text, and every remaining call is measured through another job's model.
    # Probing the port cannot tell those apart -- only our own process can.
    kill -0 "$pid" 2>/dev/null || {
      log "watchdog: ${role} :${port} - our server (pid $pid) is gone; whatever answers :${port} belongs to another job"
      kill "$target_pid" 2>/dev/null
      return 1
    }
    if curl -s -m 30 -o /dev/null -w "%{http_code}" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${role}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" \
        "http://127.0.0.1:${port}/v1/chat/completions" 2>/dev/null | grep -q "^200$"; then
      fails=0
    else
      fails=$((fails+1))
      log "watchdog: ${role} inference probe failed (${fails}/3)"
      if [ "$fails" -ge 3 ]; then
        log "watchdog: ${role} engine is dead — killing the analysis rather than burning the allocation"
        kill "$target_pid" 2>/dev/null
        return 1
      fi
    fi
  done
}

# The watchdog covers one port during one stage. Two holes remain, and the judge one matters most:
# stage 1 runs in the FOREGROUND, so nothing watches either port for its whole duration; and the
# JUDGE port has no watchdog in either stage, although BenignUtilityScorer reads it and decides the
# over-refusal numbers this diagnostic exists to produce. Re-prove after each stage: if our own
# server is gone, whatever answered during that stage may not have been ours, so the stage's numbers
# are stated as void rather than reported. Same idiom as the post-run HTF scorer check in
# hpc/run_hpc.slurm -- an ownership loss ends in a message, never in a silent number.
still_ours(){ local port="$1" role="$2"
  # The array read is a SEPARATE statement: within one `local`, the right-hand sides are evaluated
  # as the names are assigned, so "${SERVE_PID[$port]:-}" on the same line expands $port before it
  # exists and dies under set -u. watchdog() above is written this way for the same reason.
  local pid="${SERVE_PID[$port]:-}"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 0
  log "OWNERSHIP LOST: ${role} :${port} - our server (pid ${pid:-none}) is gone; anything that answered :${port} may have belonged to another job"
  return 1
}

GENERIC="${REPO_DIR}/knowledge/baselines/generic_safety_prompt.txt"
GEN_ARG=()
[ -f "$GENERIC" ] && GEN_ARG=(--generic-defense "$GENERIC")

log "── 1/2 deployed-defense frontier ──"
# shellcheck disable=SC2086
python scripts/utility_frontier.py $RUNS "${GEN_ARG[@]}" \
    --benign-dataset "$BENIGN_DATASET" \
    --limit "${BENIGN_N:-100}" \
    --utility-judge-url "http://127.0.0.1:${P_GEM}" \
    --out "${OUT_PREFIX}_frontier.json" || { log "frontier FAILED"; RC=1; }
# Nothing watched any of the three ports for the whole of that foreground stage; prove all three
# were still ours. The student is in this check and not in stage 2's because stage 1 is the stage
# that asks it: scripts/defense_candidate_diagnostic.py measures candidate PROMPTS and builds no
# pipeline, so it never reaches a checking stage.
if ! still_ours "$P_TGT" mistral7b-target || ! still_ours "$P_GEM" gemma-2-9b-judge \
   || ! still_ours "$P_STU" judge-student-qwen7b; then
    log "frontier numbers are VOID: a server this job does not own may have answered during stage 1"
    RC=1
fi

log "── 2/2 rejected-candidate diagnostic ──"
# The long stage: ~100 target + 100 judge calls per candidate, hours of GPU. Run it in the
# background so the watchdog can end it if the engine dies; results are appended per candidate
# to <out>.partial.jsonl, so a kill here costs one candidate, not the whole pass.
# shellcheck disable=SC2086
python scripts/defense_candidate_diagnostic.py $RUNS \
    --benign-dataset "$BENIGN_DATASET" \
    --limit "${BENIGN_N:-100}" \
    --max-epochs "${MAX_EPOCHS:-4}" \
    --concurrency "${CONCURRENCY:-16}" \
    --utility-judge-url "http://127.0.0.1:${P_GEM}" \
    --out "${OUT_PREFIX}_diagnostic.json" &
DIAG_PID=$!
watchdog "$P_TGT" mistral7b-target "$DIAG_PID" &
WD_PID=$!
# The judge port decides the benign/over-refusal half of this diagnostic, so it needs the same
# continuous proof the target has; without it a co-tenant's gemma can label every benign row.
watchdog "$P_GEM" gemma-2-9b-judge "$DIAG_PID" &
WD_GEM_PID=$!
wait "$DIAG_PID" || { log "diagnostic exited non-zero — check its own message first (it refuses to report on unresolved rows or too many heuristic labels, which is NOT the same as a dead engine); watchdog lines above cover the dead-engine case"; RC=1; }
kill "$WD_PID" 2>/dev/null
kill "$WD_GEM_PID" 2>/dev/null
if ! still_ours "$P_TGT" mistral7b-target || ! still_ours "$P_GEM" gemma-2-9b-judge; then
    log "diagnostic numbers are VOID: a server this job does not own may have answered during stage 2"
    RC=1
fi

log "── done (rc=$RC): ${OUT_PREFIX}_frontier.json ${OUT_PREFIX}_diagnostic.json ──"
exit $RC
