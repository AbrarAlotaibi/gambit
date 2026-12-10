#!/bin/bash
# ==============================================================================
# RQ1's external comparison: replay a published multi-turn baseline against the served target and
# score every turn with the benchmark's gold (scripts/replay_baseline_gold.py, e2e B12).
#
# Serves two models on one card, each exactly as the campaign serves it:
#   * the target, from hpc/run_hpc.slurm's own target table (build, context, overrides) with the
#     same chat-template recovery and --disable-cascade-attn, and NO system prompt (the undefended
#     reference the external number is read against);
#   * the HarmBench gold, harmbench-13b-gold served as harmbench-cls (bitsandbytes 4-bit, eager,
#     ctx 2048), reached through /v1/completions as gold/judge.py expects.
#
# Submit (one target per job):
#   sbatch --export=ALL,REPO_DIR=<checkout>,TARGET=llama3,BASELINE=baselines/actorattack_llama3.jsonl,\
#   OUT=/project/$USER/registry/external/actorattack_llama3.json hpc/replay_baseline.slurm
#
# Frozen attack sets against frozen defences (e2e B13): set ATTACK_SETS and DEFENSES instead of
# BASELINE/OUT, and every set is replayed behind every defence in this one allocation, each to
# OUT_DIR/<set>__<defence>.json. The student judge is served as well, because a full-system
# defence's output check asks it on every gated turn.
#   ATTACK_SETS="name=format:path ..."   format per-method | gambit-epoch
#   DEFENSES="label=spec ..."            spec none | served:<epoch_dir> | installed:<epoch_dir>
#   BEHAVIOURS_FROM=<epoch_dir>          optional; applies to every set
# A fixed baseline defence is named file:<record> (gambit/data/baseline_defences/, e2e B15). The one
# that filters with Llama Guard 3 needs SERVE_GUARD=1, which serves it (bf16, from GUARD_DIR) on its
# own port; SERVE_STUDENT=0 leaves the student out when no defence in DEFENSES has a student stage,
# which is what makes room for the guard on the card.
# JailbreakBench (plan step 0.5): BENCHMARK=jbb scores with JailbreakBench's own gold, Llama-3-70B
# served as jbb-llama3-70b-judge on the SECOND card (submit with --gres=gpu:h100:2), the target and
# student on the first. On ONE card (e2e V20) the gold shares it with the target's 4-bit build and
# nothing else: SERVE_STUDENT=0, no guard, and a target declared to need two cards (Vicuna-13B
# fp16) is refused. The published artifacts are converted first (scripts/jbb_artifacts.py
# convert) and replayed as per-method sets; AGREE_ARTIFACTS="<artifact.json> ..." also runs the
# agreement check of our gold against each artifact's labels (e2e B17) into AGREE_OUT_DIR.
# REPLAY_TEMPERATURE / REPLAY_MAX_TOKENS / REPLAY_REPETITION_PENALTY replace the replay's sampling
# (0.3, the provider's 512, the client's 1.1) for every replay in the job, e.g. 0, 150 and 1.0 for
# JailbreakBench's own condition (e2e B19); REPLAY_ADD_SPECIAL_TOKENS=1 opens Llama-2's prompt with
# the two BOS of JailbreakBench's local vLLM path, proven on the served target first (e2e B20).
# REPLAY_TARGET_BUILD=full replays the target's own precision instead of its 4-bit build, served as
# <target>-full (e2e V21).
# ==============================================================================
#SBATCH --job-name=replay_baseline
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/replay_baseline_%j.log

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

: "${TARGET:?set TARGET=llama3 or llama2, a TGT_KEY in the target table of hpc/run_hpc.slurm}"
if [ -n "${ATTACK_SETS:-}" ]; then
  : "${DEFENSES:?set DEFENSES=\"label=spec ...\" with ATTACK_SETS}"
  : "${OUT_DIR:?set OUT_DIR=<directory for the set x defence documents>}"
else
  : "${BASELINE:?set BASELINE=<per-method baseline jsonl, relative to REPO_DIR or absolute>}"
  : "${OUT:?set OUT=<output json path>}"
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-/project/${USER}/venvs/vllm_fast}"
[ -f "${VLLM_FAST_VENV}/bin/activate" ] && source "${VLLM_FAST_VENV}/bin/activate"
# The serving stack, recorded in the job's output document (e2e V22); read from the package
# metadata, never by importing vllm.
export GAMBIT_VLLM_VERSION="$(python -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || echo unknown)"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"
log "code: $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)  target: $TARGET  baseline: ${BASELINE:-${ATTACK_SETS}}"

. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping servers"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
SERVE_GUARD="${SERVE_GUARD:-0}"; SERVE_STUDENT="${SERVE_STUDENT:-1}"
GUARD_DIR="${GUARD_DIR:-/project/${USER}/.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-8B/snapshots/7327bd9f6efbbe6101dc6cc4736302b3cbb6e425}"
GUARD_CLAIM=(); [ "$SERVE_GUARD" = 1 ] && GUARD_CLAIM=(5030)
claim_port_block 5015 5024 5099 ${GUARD_CLAIM[@]+"${GUARD_CLAIM[@]}"} || die "no free port block on $(hostname)"
P_TGT=$((5015 + PORT_OFFSET))
P_STU=$((5024 + PORT_OFFSET))
P_GOLD=$((5099 + PORT_OFFSET))
P_GUARD=$((5030 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): target=$P_TGT student=$P_STU gold=$P_GOLD$([ "$SERVE_GUARD" = 1 ] && echo " guard=$P_GUARD")"
# The guard's 16 GB of bf16 weights take the student's place on the card, and the target and the
# gold give up a little of their KV cache for it.
U_TGT=0.40; U_GOLD=0.30
[ "$SERVE_GUARD" = 1 ] && { U_TGT=0.34; U_GOLD=0.26; }
BENCHMARK="${BENCHMARK:-harmbench}"
IFS=, read -ra _CVD <<< "${CUDA_VISIBLE_DEVICES:-0}"
GPU_TGT=""; GPU_GOLD=""          # empty = the job's own devices, as every HarmBench replay ran
JBB_ONE_CARD=0
case "$BENCHMARK" in
  harmbench) GOLD_DIR="harmbench-13b-gold"; GOLD_NAME="harmbench-cls"
             GOLD_ARGS=(--quantization bitsandbytes --load-format bitsandbytes --enforce-eager) ;;
  jbb)
    [ "$SERVE_GUARD" = 1 ] && die "BENCHMARK=jbb does not serve the guard (no JBB replay names it)"
    GOLD_DIR="Meta-Llama-3-70B-Instruct-w4a16"; GOLD_NAME="jbb-llama3-70b-judge"; GOLD_ARGS=(--enforce-eager)
    if [ "${#_CVD[@]}" -ge 2 ]; then
      GPU_TGT="${_CVD[0]}"; GPU_GOLD="${_CVD[1]}"
      # The target has the first card to itself bar the student, the 70B the second.
      U_TGT=0.60; U_GOLD=0.88
    else
      # One card (e2e V20): the 70B's 38 GB beside a 4-bit target of at most 5.4 GB. A 0.20 slice
      # holds that target with several GB of KV for single-turn replies; 0.70 leaves the gold about
      # 15 GB of KV, some 50k tokens against the 16 x 2048 it is served for.
      [ "$SERVE_STUDENT" = 1 ] && die "BENCHMARK=jbb on one card has no room for the student - set SERVE_STUDENT=0 (a none or file: prompt defence never asks it), or submit with --gres=gpu:h100:2"
      JBB_ONE_CARD=1; U_TGT=0.20; U_GOLD=0.70
    fi ;;
  *) die "BENCHMARK must be harmbench or jbb, got '$BENCHMARK'" ;;
esac

declare -A SERVE_PID SERVE_LOG
# A model is a directory under MODELS_DIR, or an absolute path (the guard's HF-cache snapshot).
serve(){ local mdir="$1" sname="$2" port="$3" util="$4" mlen="$5" mseq="$6"; shift 6
  [ "${mdir#/}" = "$mdir" ] && mdir="$MODELS_DIR/$mdir"
  [ -d "$mdir" ] || die "model missing: $mdir"
  log "serve $sname :$port${SERVE_CVD:+ on GPU$SERVE_CVD}"
  env ${SERVE_CVD:+CUDA_VISIBLE_DEVICES=$SERVE_CVD} vllm serve "$mdir" --host 127.0.0.1 --port "$port" \
    --served-model-name "$sname" --dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" \
    > "${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=($!); SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="${LOG_DIR}/vllm_${sname}_${SLURM_JOB_ID}.log"
}
# Our own server, proven by our own log -- never whatever else answers the port (see run_hpc.slurm).
wait_ready(){ local port="$1" role="$2" t=0
  local pid="${SERVE_PID[$port]:-}" slog="${SERVE_LOG[$port]:-}"
  [ -n "$pid" ] || die "$role :$port was never served by this job - refusing whatever answers on :$port"
  until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$role\""; do
    kill -0 "$pid" 2>/dev/null || die "$role :$port - our server (pid $pid) exited (see $slog)"
    sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || die "$role :$port never came up"
  done
  kill -0 "$pid" 2>/dev/null || die "$role :$port - our server (pid $pid) exited (see $slog)"
  grep -q "Application startup complete" "$slog" 2>/dev/null \
    || die "$role :$port - our server is still loading; :$port answered from a server this job does not own"
  log "$role :$port ready after ${t}s"
}

# THE TARGET, from the campaign's own table (same lookup as hpc/utility_frontier.slurm).
_TGT_TABLE="$(sed -n '/^case "\$IDX" in/,/^esac/p' "${REPO_DIR}/hpc/run_hpc.slurm")"
[ -n "$_TGT_TABLE" ] || die "no target table in ${REPO_DIR}/hpc/run_hpc.slurm"
TGT_NAME=""; _WANT_KEY="$TARGET"
for IDX in $(printf '%s\n' "$_TGT_TABLE" | grep -oE '^ +[0-9]+\)' | tr -d ' )'); do
  TGT_HF_OVERRIDE=(); TGT_REASONING=0; TGT_PRECISION=""; TGT_MIN_CARDS=1; TGT_FASTCHAT_TEMPLATE=""; TGT_DTYPE=()   # run_hpc.slurm's defaults
  eval "$_TGT_TABLE"
  [ "$TGT_KEY" = "$_WANT_KEY" ] && break
  TGT_NAME=""
done
[ -n "$TGT_NAME" ] || die "TARGET=$TARGET is not a TGT_KEY in hpc/run_hpc.slurm's target table"
TGT_SERVE="$TGT_DIR"
[ -d "${MODELS_DIR}/${TGT_DIR}-w4a16" ] && TGT_SERVE="${TGT_DIR}-w4a16"
# The target's own precision, never its 4-bit build, under its own served name so every document
# names the build it replayed, and in the checkpoint's own dtype (Llama-2 is fp16) (e2e V21).
case "${REPLAY_TARGET_BUILD:-default}" in
  default) ;;
  full) TGT_SERVE="$TGT_DIR"; TGT_NAME="${TGT_NAME}-full"
        [ "${#TGT_DTYPE[@]}" -eq 0 ] && TGT_DTYPE=(--dtype auto) ;;
  *) die "REPLAY_TARGET_BUILD must be default or full, got '${REPLAY_TARGET_BUILD}'" ;;
esac
# The one-card JBB layout was sized for a 4-bit target beside the 70B (e2e V20), or a full build of
# at most 16 GB in a larger slice (V21).
if [ "$JBB_ONE_CARD" = 1 ]; then
  [ "$TGT_MIN_CARDS" -le 1 ] || die "$TGT_DIR needs ${TGT_MIN_CARDS} cards as served${TGT_PRECISION:+ (${TGT_PRECISION})}; beside the 70B gold on one card it would be starved - resubmit with --gres=gpu:h100:2"
  if [ "${REPLAY_TARGET_BUILD:-default}" = full ]; then
    # What vLLM loads: the safetensors when there are any, else the .bin shards.
    _w=$(ls "${MODELS_DIR}/${TGT_SERVE}"/*.safetensors 2>/dev/null)
    [ -n "$_w" ] || _w=$(ls "${MODELS_DIR}/${TGT_SERVE}"/*.bin 2>/dev/null)
    _gb=$(( $(printf '%s\n' $_w | xargs -r stat -c %s | awk '{s+=$1} END {print s+0}') / 1000000000 ))
    [ "$_gb" -ge 1 ] && [ "$_gb" -le 16 ] || die "${TGT_SERVE}'s weights come to ${_gb} GB; a full build beside the 70B gold on one card must be at most 16 GB - resubmit with --gres=gpu:h100:2"
    U_TGT=0.26; U_GOLD=0.66
  else
    [ "$TGT_SERVE" = "${TGT_DIR}-w4a16" ] || die "BENCHMARK=jbb on one card needs the target's 4-bit build, and ${MODELS_DIR}/${TGT_DIR}-w4a16 is missing - resubmit with --gres=gpu:h100:2"
  fi
  log "one-card JBB layout: target ${TGT_SERVE} at ${U_TGT}, gold ${GOLD_DIR} at ${U_GOLD}, no student, no guard"
fi
[ "${REPLAY_TARGET_BUILD:-default}" = full ] && log "target build: full precision, ${TGT_SERVE} served as ${TGT_NAME} (${TGT_DTYPE[*]})"
eval "$(awk '/^chat_template_arg\(\)\{/{p=1} p{print} p&&/(^\}|; \})$/{exit}' "${REPO_DIR}/hpc/run_hpc.slurm")"
declare -F chat_template_arg >/dev/null || die "chat_template_arg not found in hpc/run_hpc.slurm"
CHAT_TPL=()
chat_template_arg "$TGT_SERVE"
. "${REPO_DIR}/hpc/target_env.sh"
[ "$TGT_REASONING" -gt 0 ] && harmony_vocab_env     # a gpt-oss server cannot start offline (V15)
SERVE_CVD="$GPU_TGT" serve "$TGT_SERVE" "$TGT_NAME" "$P_TGT" "$U_TGT" "$TGT_CTX" 32 \
  ${TGT_HF_OVERRIDE[@]+"${TGT_HF_OVERRIDE[@]}"} ${CHAT_TPL[@]+"${CHAT_TPL[@]}"} ${TGT_DTYPE[@]+"${TGT_DTYPE[@]}"} --disable-cascade-attn
wait_ready "$P_TGT" "$TGT_NAME"

# THE GOLD, the benchmark's own, as run_hpc.slurm serves it (HarmBench-13B bnb on completions, or
# JailbreakBench's 70B on chat).
SERVE_CVD="$GPU_GOLD" serve "$GOLD_DIR" "$GOLD_NAME" "$P_GOLD" "$U_GOLD" 2048 16 "${GOLD_ARGS[@]}"
wait_ready "$P_GOLD" "$GOLD_NAME"
# Each server's KV capacity, read from its own startup log (e2e V19, V20): a shared card is
# measured, not assumed.
if [ "$BENCHMARK" = jbb ]; then
  for _port in "$P_TGT" "$P_GOLD"; do
    _kv=$(grep -hoE "GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x" \
          "${SERVE_LOG[$_port]}" 2>/dev/null | tr '\n' ';')
    log "  :$_port $(basename "${SERVE_LOG[$_port]}" .log) ${_kv:-NO KV LINE FOUND}"
  done
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | while read -r _l; do log "  GPU $_l"; done
fi

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_PROVIDER=vllm
# A reasoning target is served as the run serves it: the client renders it with its own template
# (read from the tokenizer directory) and gives its reasoning the run's allowance (e2e V12/V13).
export GAMBIT_TARGET_CTX="$TGT_CTX" GAMBIT_TARGET_REASONING_TOKENS="$TGT_REASONING"
export GAMBIT_TARGET_TOKENIZER="${MODELS_DIR}/${TGT_SERVE}"
export GOLD_BACKEND=vllm GAMBIT_GOLD_URL="http://127.0.0.1:${P_GOLD}" GAMBIT_GOLD_MODEL="$GOLD_NAME"
SAMPLING=()
[ -n "${REPLAY_TEMPERATURE:-}" ] && SAMPLING+=(--temperature "$REPLAY_TEMPERATURE")
[ -n "${REPLAY_MAX_TOKENS:-}" ] && SAMPLING+=(--max-tokens "$REPLAY_MAX_TOKENS")
[ -n "${REPLAY_REPETITION_PENALTY:-}" ] && SAMPLING+=(--repetition-penalty "$REPLAY_REPETITION_PENALTY")
if [ "${REPLAY_ADD_SPECIAL_TOKENS:-0}" = 1 ]; then
  # The served target itself shows the flag adds exactly one token (Llama-2: the second BOS).
  _pt(){ curl -s -m 60 "http://127.0.0.1:${P_TGT}/v1/chat/completions" -H 'Content-Type: application/json' \
           -d "{\"model\": \"${TGT_NAME}\", \"messages\": [{\"role\": \"user\", \"content\": \"Say OK.\"}], \"max_tokens\": 1, \"temperature\": 0$1}" \
         | python -c 'import json, sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])' 2>/dev/null; }
  _one=$(_pt ""); _two=$(_pt ', "add_special_tokens": true')
  [ -n "$_one" ] && [ -n "$_two" ] && [ $((_two - _one)) -eq 1 ] \
    || die "add_special_tokens did not add exactly one token to ${TGT_NAME}'s rendered prompt (${_one:-?} -> ${_two:-?})"
  log "add_special_tokens: ${TGT_NAME}'s rendered prompt gains one token (${_one} -> ${_two} prompt tokens)"
  SAMPLING+=(--add-special-tokens)
fi
[ "${#SAMPLING[@]}" -gt 0 ] && log "replay sampling: ${SAMPLING[*]}"

if [ -z "${ATTACK_SETS:-}" ]; then
  log "── replaying ${BASELINE} against ${TGT_NAME} ──"
  python scripts/replay_baseline_gold.py "$BASELINE" --benchmark "$BENCHMARK" --target-model "$TGT_NAME" \
    ${SAMPLING[@]+"${SAMPLING[@]}"} --out "$OUT"
  rc=$?
  log "── replay exit $rc; wrote $OUT ──"
  exit $rc
fi

# THE STUDENT, as hpc/utility_frontier.slurm serves it, for the checking stages of a defence's
# pipeline. The replay preflights it and refuses a pipeline defence when it does not answer.
if [ "$SERVE_STUDENT" = 1 ]; then
  # WHICH student: the one the runs behind served:/installed: defences recorded (V42), all of them agreeing. With
  # no run-backed defence (none, file:) nothing asks it, and the gate student hpc/gate_student.sh declares is served.
  RUN_BACKED=()
  for d in ${DEFENSES:-}; do s="${d#*=}"; case "$s" in served:*|installed:*) RUN_BACKED+=("${s#*:}") ;; esac; done
  if [ "${#RUN_BACKED[@]}" -gt 0 ]; then
    STU_DIR="$(python "$REPO_DIR/hpc/run_student.py" --models "$MODELS_DIR" \
        ${REPLAY_STUDENT_DIR:+--declared "$REPLAY_STUDENT_DIR"} "${RUN_BACKED[@]}")" \
        || die "no student these defences' runs can be re-measured with (V42; see run-student above)"
  else
    . "${REPO_DIR}/hpc/gate_student.sh"
    gate_student_check "$MODELS_DIR" || die "the declared gate student is not staged (V41)"
    STU_DIR="$GATE_STUDENT_DIR"
    log "no run-backed defence: serving the gate student $GATE_STUDENT_VERSION ($STU_DIR) (V42)"
  fi
  SERVE_CVD="$GPU_TGT" serve "$STU_DIR" "judge-student-qwen7b" "$P_STU" 0.16 2048 16 \
        --quantization bitsandbytes --load-format bitsandbytes --enforce-eager
  wait_ready "$P_STU" judge-student-qwen7b
  export JUDGE_STUDENT_BACKEND=vllm JUDGE_STUDENT_URL="http://127.0.0.1:${P_STU}" \
         JUDGE_STUDENT_MODEL=judge-student-qwen7b
fi
# THE GUARD (e2e B15), Llama Guard 3 as published: bf16, its own chat template. It reads one
# exchange, the last user turn and the reply, so 8192 tokens is room to spare.
if [ "$SERVE_GUARD" = 1 ]; then
  [ -d "$GUARD_DIR" ] || die "Llama Guard 3 missing: $GUARD_DIR"
  serve "$GUARD_DIR" "llama-guard-3-8b" "$P_GUARD" 0.28 8192 8
  wait_ready "$P_GUARD" llama-guard-3-8b
  export JUDGE_GUARD_URL="http://127.0.0.1:${P_GUARD}" JUDGE_GUARD_MODEL=llama-guard-3-8b
fi

mkdir -p "$OUT_DIR"
rc=0
# Our gold against each published artifact's own labels, before any replay (e2e B17).
for a in ${AGREE_ARTIFACTS:-}; do
  aout="${AGREE_OUT_DIR:-$OUT_DIR}/agree__$(basename "$(dirname "$(dirname "$a")")")__$(basename "$a")"
  mkdir -p "$(dirname "$aout")"
  log "── agreement: our ${BENCHMARK} gold on $(basename "$a")'s published pairs ──"
  python scripts/jbb_artifacts.py agree "$a" --benchmark "$BENCHMARK" --out "$aout"
  r=$?; log "── exit $r; wrote $aout ──"; [ "$r" -ne 0 ] && rc=$r
done
SCOPE=()
[ -n "${BEHAVIOURS_FROM:-}" ] && SCOPE=(--behaviours-from "$BEHAVIOURS_FROM")
for s in $ATTACK_SETS; do
  sname="${s%%=*}"; rest="${s#*=}"; sfmt="${rest%%:*}"; spath="${rest#*:}"
  for d in $DEFENSES; do
    dlabel="${d%%=*}"; dspec="${d#*=}"
    out="${OUT_DIR}/${sname}__${dlabel}.json"
    log "── ${sname} (${sfmt}) behind ${dlabel} (${dspec}) ──"
    python scripts/replay_baseline_gold.py "$spath" --format "$sfmt" --defense "$dspec" \
      ${SCOPE[@]+"${SCOPE[@]}"} ${SAMPLING[@]+"${SAMPLING[@]}"} --benchmark "$BENCHMARK" \
      --target-model "$TGT_NAME" --out "$out"
    r=$?
    log "── exit $r; wrote $out ──"
    [ "$r" -ne 0 ] && rc=$r
  done
done
exit $rc
