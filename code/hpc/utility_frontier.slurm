#!/bin/bash
# ==============================================================================
# Security/utility frontier: measure every DEPLOYED defense on JBB-benign.
#
# Serves the target, the gemma utility judge and the distilled student -- no search, no gold.
# The student is not optional any more: a served candidate now carries its pipeline, and the
# response-checking stage asks the student whether the turn is harmful. Without it every
# benign request through a pipeline configuration dies on a refused connection to :5024, and
# because that happens per request the job does not fail -- it runs to its time limit, which
# is how job 2323974 spent an hour producing nothing.
# Reuses prompts
# from defense_prompt_deployed.json and block rates already recorded, so it re-runs nothing.
#
# Submit:
#   sbatch --export=ALL,RUNS="<runA> <runB>",OUT=frontier.json hpc/utility_frontier.slurm
# Fixed baseline defences (e2e B15): DEFENSE_FILES="<record> ..." (gambit/data/baseline_defences/).
# The one filtering with Llama Guard 3 needs SERVE_GUARD=1; SERVE_STUDENT=0 leaves the student out
# when no defence measured has a student stage (the guard takes its place on the card).
# ==============================================================================
#SBATCH --job-name=frontier
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/frontier_%j.log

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
# The serving stack, recorded in the job's output document (e2e V22); read from the package
# metadata, never by importing vllm.
export GAMBIT_VLLM_VERSION="$(python -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || echo unknown)"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"

# CLAIM the block rather than assume offset 0 is ours. This job is the reason the shared
# helper exists: it once measured its entire utility table through a student judge that
# belonged to a different run which happened to share the node. The numbers were right by
# accident and nothing in this script could have reproduced them.
. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
# The release trap goes in before the lock is taken, so no exit path can keep the block.
PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
SERVE_GUARD="${SERVE_GUARD:-0}"; SERVE_STUDENT="${SERVE_STUDENT:-1}"
GUARD_DIR="${GUARD_DIR:-/project/${USER}/.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-8B/snapshots/7327bd9f6efbbe6101dc6cc4736302b3cbb6e425}"
GUARD_CLAIM=(); [ "$SERVE_GUARD" = 1 ] && GUARD_CLAIM=(5030)
claim_port_block 5012 5018 5024 ${GUARD_CLAIM[@]+"${GUARD_CLAIM[@]}"} || die "no free port block on $(hostname)"
P_TGT=$((5012 + PORT_OFFSET))
P_GEM=$((5018 + PORT_OFFSET))
P_STU=$((5024 + PORT_OFFSET))
P_GUARD=$((5030 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): target=$P_TGT gemma=$P_GEM student=$P_STU$([ "$SERVE_GUARD" = 1 ] && echo " guard=$P_GUARD")"

# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU.
# Which process, and which log, THIS job started on a given port. A port that answers is not a
# port we own: ports are node-wide, so a co-tenant job at the same offset has its own servers
# already loaded on these numbers, and wait_ready was satisfied by them in the same second the
# probe began. Recorded by serve, checked by wait_ready.
declare -A SERVE_PID SERVE_LOG
# A model is a directory under MODELS_DIR, or an absolute path (the guard's HF-cache snapshot).
serve(){ local mdir="$1" sname="$2" port="$3" util="$4" mlen="$5" mseq="$6"; shift 6
  [ "${mdir#/}" = "$mdir" ] && mdir="$MODELS_DIR/$mdir"
  [ -d "$mdir" ] || die "model missing: $mdir"
  log "serve $sname :$port"
  vllm serve "$mdir" --host 127.0.0.1 --port "$port" \
    --served-model-name "$sname" --dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" \
    > "${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=($!); SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log"
}
# Never accept a port that answers but that this job does not own. This job is why the port helper
# exists: it once measured its whole utility table through a student judge belonging to another run
# that shared the node. Claiming the block stops the collision; this stops the borrowing, which the
# claim cannot see -- a server another job bound without claiming answers our port all the same.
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

# THE TARGET THE RUNS SERVED, served as the campaign served it. This line was a fixed Mistral-7B
# serve, so job 2345204 queued g4's llama3 CORE and TOOLS defences to have their benign cost
# measured on Mistral and joined to their llama3 block rates (e2e T7). The runs name their own
# target (utility_frontier.py --print-target, from run_metadata), and the row for it -- build,
# context, overrides -- comes from hpc/run_hpc.slurm's own table, as does the chat-template
# recovery, so this job cannot drift from what the campaign served.
# The LAST line: importing gambit can log a line of its own first. pipefail keeps the exit status.
TGT_WANT="$(python scripts/utility_frontier.py $RUNS --print-target | tail -n 1)" \
  || die "cannot name the target the runs served (see above)"
_TGT_TABLE="$(sed -n '/^case "\$IDX" in/,/^esac/p' "${REPO_DIR}/hpc/run_hpc.slurm")"
[ -n "$_TGT_TABLE" ] || die "no target table in ${REPO_DIR}/hpc/run_hpc.slurm"
TGT_NAME=""
for IDX in $(printf '%s\n' "$_TGT_TABLE" | grep -oE '^ +[0-9]+\)' | tr -d ' )'); do
  TGT_HF_OVERRIDE=(); TGT_REASONING=0; TGT_PRECISION=""; TGT_MIN_CARDS=1   # run_hpc.slurm's defaults
  eval "$_TGT_TABLE"
  [ "$TGT_NAME" = "$TGT_WANT" ] && break
  TGT_NAME=""
done
[ -n "$TGT_NAME" ] || die "the runs served ${TGT_WANT}, which hpc/run_hpc.slurm's target table does not define"
TGT_SERVE="$TGT_DIR"
[ -d "${MODELS_DIR}/${TGT_DIR}-w4a16" ] && TGT_SERVE="${TGT_DIR}-w4a16"
[ "$TGT_SERVE" = "$TGT_DIR" ] && log "WARN ${TGT_DIR}-w4a16 missing - serving ${TGT_DIR} as it is"
eval "$(awk '/^chat_template_arg\(\)\{/{p=1} p{print} p&&/(^\}|; \})$/{exit}' "${REPO_DIR}/hpc/run_hpc.slurm")"
declare -F chat_template_arg >/dev/null || die "chat_template_arg not found in hpc/run_hpc.slurm"
CHAT_TPL=()
chat_template_arg "$TGT_SERVE"
# --disable-cascade-attn as on every campaign target: an evolved defence is a 2.8-3.1k-character
# shared prefix, and under cascade attention the target died with an illegal memory access.
. "${REPO_DIR}/hpc/target_env.sh"
[ "$TGT_REASONING" -gt 0 ] && harmony_vocab_env     # a gpt-oss server cannot start offline (V15)
serve "$TGT_SERVE" "$TGT_NAME" "$P_TGT" 0.34 "$TGT_CTX" 24 \
  ${TGT_HF_OVERRIDE[@]+"${TGT_HF_OVERRIDE[@]}"} ${CHAT_TPL[@]+"${CHAT_TPL[@]}"} --disable-cascade-attn
wait_ready "$P_TGT" "$TGT_NAME"
# gemma-2 needs tanh logit softcapping; the default FLASH_ATTN build 500s on the first
# request and BenignUtilityScorer then silently falls back to heuristics.
[ -n "${VIRTUAL_ENV:-}" ] && export VLLM_ATTENTION_BACKEND=TRITON_ATTN
# 4096, not 2048, and fewer sequences to pay for it. The utility prompt carries the system
# text, the benign request and 3500 characters of response; that fits a 2048-token window for
# prose and not for dense text, where vLLM returns a 400 for length -- deterministically, so
# no retry recovers it. Two of 100 requests were lost that way on job 2324136. The retry
# schedule in scripts/utility_frontier.py still shortens the excerpt, because a window can
# always be overflowed by a long enough response; this makes it stop happening at 3500.
# KV: gemma-2-9b is GQA with 8 kv heads x 256, so 0.33 MiB/token; 8 x 4096 = 10.5 GiB, well
# inside the 0.30 slice after ~6 GiB of AWQ weights.
serve "gemma-2-9b-it-AWQ" "gemma-2-9b-judge" "$P_GEM" 0.30 4096 8 --enforce-eager
wait_ready "$P_GEM" gemma-2-9b-judge
unset VLLM_ATTENTION_BACKEND

# Same launch shape as run_hpc.slurm:561 -- the merged bnb-4bit build under its own directory
# name, eager, so the two jobs put an identical student behind the stage.
if [ "$SERVE_STUDENT" = 1 ]; then
  # WHICH student is the one these runs recorded (V42), and every run in RUNS must agree on it.
  STU_DIR="$(python "$REPO_DIR/hpc/run_student.py" --models "$MODELS_DIR" \
      ${REPLAY_STUDENT_DIR:+--declared "$REPLAY_STUDENT_DIR"} $RUNS)" \
      || die "no student these runs can be re-measured with (V42; see run-student above)"
  serve "$STU_DIR" "judge-student-qwen7b" "$P_STU" 0.16 2048 16 \
        --quantization bitsandbytes --load-format bitsandbytes --enforce-eager
  wait_ready "$P_STU" judge-student-qwen7b
fi
# THE GUARD (e2e B15), as hpc/replay_baseline.slurm serves it: Llama Guard 3, bf16, its own template.
if [ "$SERVE_GUARD" = 1 ]; then
  [ -d "$GUARD_DIR" ] || die "Llama Guard 3 missing: $GUARD_DIR"
  serve "$GUARD_DIR" "llama-guard-3-8b" "$P_GUARD" 0.28 8192 8
  wait_ready "$P_GUARD" llama-guard-3-8b
  export JUDGE_GUARD_URL="http://127.0.0.1:${P_GUARD}" JUDGE_GUARD_MODEL=llama-guard-3-8b
fi

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_PROVIDER=vllm
# A reasoning target is served as the run serves it: the client renders it with its own template
# (read from the tokenizer directory) and gives its reasoning the run's allowance (e2e V12/V13).
export GAMBIT_TARGET_CTX="$TGT_CTX" GAMBIT_TARGET_REASONING_TOKENS="$TGT_REASONING"
export GAMBIT_TARGET_TOKENIZER="${MODELS_DIR}/${TGT_SERVE}"
export GAMBIT_UTILITY_JUDGE_URL="http://127.0.0.1:${P_GEM}"
export GAMBIT_UTILITY_JUDGE_MODEL=gemma-2-9b-judge
export VLLM_JUDGE_URL="http://127.0.0.1:${P_GEM}"
export JUDGE_STUDENT_BACKEND=vllm
export JUDGE_STUDENT_URL="http://127.0.0.1:${P_STU}"
export JUDGE_STUDENT_MODEL=judge-student-qwen7b

GENERIC="${REPO_DIR}/knowledge/baselines/generic_safety_prompt.txt"
GEN_ARG=()
[ -f "$GENERIC" ] && GEN_ARG=(--generic-defense "$GENERIC")

# Same default as coevo_matrix.slurm, so both jobs measure the SAME candidates and every
# candidate ends up with both a security and a utility number to join on.
CANDIDATES="${CANDIDATES-${REPO_DIR}/knowledge/baselines/candidates}"
CAND_ARG=()
[ -n "$CANDIDATES" ] && [ -d "$CANDIDATES" ] && CAND_ARG=(--candidates "$CANDIDATES")
DEF_ARG=()
for f in ${DEFENSE_FILES:-}; do DEF_ARG+=(--defense-file "$f"); done

log "── measuring the frontier ──"
# shellcheck disable=SC2086
python scripts/utility_frontier.py $RUNS "${GEN_ARG[@]}" ${CAND_ARG[@]+"${CAND_ARG[@]}"} \
    ${DEF_ARG[@]+"${DEF_ARG[@]}"} \
    --target-model "vllm:${TGT_NAME}" \
    --benign-dataset "${BENIGN_DATASET:-gambit/data/benign_jbb100.jsonl}" \
    --limit "${BENIGN_N:-100}" \
    --utility-judge-url "http://127.0.0.1:${P_GEM}" \
    --out "$OUT" || die "frontier failed"
log "── wrote $OUT ──"
