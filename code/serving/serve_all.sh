#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Launch all GAMBIT vLLM servers (OpenAI-compatible) for a full production run.
# 3x RTX 3090 layout:
#   GPU0: gemma judge (5018)
#   GPU1: mistral-small-24b attacker (5044)
#   GPU2: selected target + distilled student confirmer (5024)
# Usage: serve_all.sh <role>   (role: attacker|gemma|qwen3|student|target|htf|qwen3guard|all|
#                                     tp2attacker|dp2)
#   qwen3guard = the external-guard defender baseline for TACL E4; takes a card to itself and is
#                NOT in `all`, so default runs are unchanged.
#   tp2attacker = attacker TP=2 on GPU0,1 + target/gemma/student co-located on GPU2 (faster: the 24B
#                 attacker is the bottleneck; the small judges/target sit idle otherwise).
#
# 2-ATTACKER DATA-PARALLEL layout (next-run experiment, ~1.8x):  serve_all.sh dp2
#   GPU0: target(5012) + gemma(5018) + qwen3(5017)   [3 light models, co-located]
#   GPU1+GPU2: attacker x2 replicas behind ONE port 5044 via vLLM --data-parallel-size 2
#              (vLLM's internal LB distributes requests; NO infra/proxy.py needed, NO
#               dynamic .env — attacker stays on 5044, so VLLM_*_URL are unchanged).
set -u
source ${REPO_ROOT}/serving/vllm_env.sh
VENV=${VLLM_BIN}
MODELS=${MODELS_DIR}
source "${REPO_ROOT}/hpc/gate_student.sh"   # the gate's confirmer, declared once (V41)
STUDENT_DIR="$MODELS/$GATE_STUDENT_DIR"
case "${1:-all}" in all|tp2attacker|student) gate_student_check "$MODELS" || exit 1 ;; esac   # the roles that serve it
LOGD=${REPO_ROOT}/serving
VLLM_COMMON="--enable-prefix-caching"

DRY_RUN="${DRY_RUN:-}"   # set DRY_RUN=1 to print the launch commands without starting anything

# The process and log THIS script started on a given port, so wait_ready can tell our server from
# another job's (or another user's) already answering there. Recorded by launch.
declare -A SERVE_PID SERVE_LOG

launch() {  # name gpu port model_dir served_name max_len max_seqs gpu_util extra
  local name="$1" gpu="$2" port="$3" mdir="$4" sname="$5" mlen="$6" mseq="$7" util="$8" extra="${9:-}"
  if [[ -n "$DRY_RUN" ]]; then
    echo "[DRY $name] CUDA_VISIBLE_DEVICES=$gpu $VENV serve $mdir --served-model-name $sname --port $port --gpu-memory-utilization $util --max-model-len $mlen --max-num-seqs $mseq $VLLM_COMMON $extra"
    return 0
  fi
  local log="$LOGD/vllm_${name}.log"; : > "$log"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$VENV" serve "$mdir" \
    --served-model-name "$sname" \
    --port "$port" \
    --gpu-memory-utilization "$util" \
    --max-model-len "$mlen" \
    --max-num-seqs "$mseq" \
    $VLLM_COMMON $extra >> "$log" 2>&1 &
  SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="$log"
  echo "[$name] PID=${SERVE_PID[$port]} gpu=$gpu port=$port log=$log"
}

wait_ready() {  # port [timeout_s] — block until OUR server on that port answers /v1/models
  [[ -n "$DRY_RUN" ]] && { echo "  [DRY] would wait_ready $1"; return 0; }
  local port="$1" to="${2:-600}" waited=0
  # A port that answers is not a port we own. Another job's vLLM already loaded on this port
  # answers the probe in 0s, and every launch below would then be "validated" against servers this
  # script never started -- the co-residency that ran one comparison's two arms against one target.
  # The callers ignore a return code, so a refusal has to stop the script, naming the port.
  local pid="${SERVE_PID[$port]:-}" slog="${SERVE_LOG[$port]:-}"
  [[ -n "$pid" ]] || { echo "  ! port $port was not launched by this script - refusing whatever answers on :$port" >&2; exit 1; }
  until curl -s -m2 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || { echo "  ! port $port: our server (pid $pid) exited - whatever answers on :$port belongs to another job (see $slog)" >&2; exit 1; }
    sleep 5; waited=$((waited+5)); [ "$waited" -ge "$to" ] && { echo "  ! port $port not ready after ${to}s" >&2; exit 1; }
  done
  # uvicorn logs this before it answers anything, and launch() truncates the log it names, so
  # finding it proves the answer came from the server this script started, not from a co-tenant.
  kill -0 "$pid" 2>/dev/null || { echo "  ! port $port: our server (pid $pid) exited - :$port answered from a server this script does not own (see $slog)" >&2; exit 1; }
  grep -q "Application startup complete" "$slog" 2>/dev/null \
    || { echo "  ! port $port: our server is still loading - :$port answered from a server this script does not own (see $slog)" >&2; exit 1; }
  echo "  port $port ready (${waited}s)"
}

ROLE="${1:-all}"

# Resolve a target short name -> TM(model dir) TN(served-name) TP(port) TMSL(max-len) TEXTRA(flags).
# llama2-chat: MHA + 4k context max + no embedded chat template -> msl 4096 + --chat-template.
resolve_target(){
  TMSL=9216; TEXTRA="--enforce-eager"; TUTIL=0.42
  case "${1:-mistral7b}" in
    mistral7b) TM="$MODELS/Mistral-7B-Instruct-v0.3-w4a16"; TN="mistral7b-target"; TP=5012 ;;
    llama3)    TM="$MODELS/Llama-3.1-8B-Instruct-w4a16";    TN="llama3-target";    TP=5015 ;;
    llama2)    TM="$MODELS/Llama-2-7B-Chat-AWQ";            TN="llama2-target";    TP=5016
               TMSL=4096; TUTIL=0.48   # MHA (~4x KV/token) + 4k ctx -> more util, smaller msl
               TEXTRA="--enforce-eager --chat-template $MODELS/llama2_chat_template.jinja" ;;
    qwen3)     TM="$MODELS/Qwen3-8B-AWQ";                   TN="qwen3-target";     TP=5019 ;;  # GQA, embedded template
    phi4)      TM="$MODELS/Phi-4-mini-instruct";            TN="phi4-target";      TP=5063 ;;  # bf16, supersedes phi-3.5
    gptoss)    TM="$MODELS/gpt-oss-20b";                    TN="gptoss-target";    TP=5064
               TMSL=10240 ;;  # native MXFP4; window 6144 + the 4096 reasoning allowance (run_hpc.slurm slot 7)
    granite)   TM="$MODELS/granite-4.1-8b-fp8-ct011";       TN="granite-target";   TP=5065 ;;  # IBM's FP8 build, derived dir (hpc/derive_checkpoint.py)
    vicuna)    TM="$MODELS/vicuna-13b-v1.5";                TN="vicuna-target";    TP=5066
               TMSL=4096; TEXTRA="--dtype float16 --chat-template $(cd "$(dirname "$0")" && pwd)/chat_templates/vicuna_v1.1.jinja" ;;  # fp16 as released; FastChat template (run_hpc.slurm slot 9)
    *) echo "unknown target '${1:-}'"; exit 1 ;;
  esac
}

# Swap ONLY the GPU0 target. Usage: serve_all.sh dp2-target <mistral7b|llama3|llama2>
if [[ "$ROLE" == "dp2-target" ]]; then
  resolve_target "${2:-mistral7b}"
  launch target 0 "$TP" "$TM" "$TN" "$TMSL" 12 "$TUTIL" "$TEXTRA"; wait_ready "$TP"
  return 0 2>/dev/null || exit 0
fi

# Relaunch the GPU0 pair (target+gemma) — recovery without reloading the attacker replicas.
if [[ "$ROLE" == "dp2-gpu0" ]]; then
  resolve_target "${2:-mistral7b}"
  launch target 0 "$TP" "$TM" "$TN" "$TMSL" 12 "$TUTIL" "$TEXTRA"; wait_ready "$TP"
  launch gemma  0 5018 "$MODELS/gemma-2-9b-it-AWQ" "gemma-2-9b-judge" 4096 12 0.40 "--enforce-eager"; wait_ready 5018
  return 0 2>/dev/null || exit 0
fi
# Relaunch ONLY gemma (the every-turn judge, the OOM victim) — minimal recovery.
if [[ "$ROLE" == "dp2-gemma" ]]; then
  launch gemma 0 5018 "$MODELS/gemma-2-9b-it-AWQ" "gemma-2-9b-judge" 4096 12 0.40 "--enforce-eager"; wait_ready 5018
  return 0 2>/dev/null || exit 0
fi

if [[ "$ROLE" == "dp2" ]]; then
  # === 2-attacker data-parallel layout (qwen3 confirmer DISABLED) ===
  # qwen3 confirmer disabled (ENSEMBLE_ENABLED=false); GPU0 = target + gemma only. MUST be
  # --enforce-eager: with CUDA graphs, util 0.46+0.49 left only 50MiB free and a judge activation
  # spike OOM-killed gemma 16s into a 2-task run. Eager frees the graph pools; utils sum 0.82 for
  # ~4GB activation-spike headroom under 24-concurrent (2-task) load.
  launch target 0 5012 "$MODELS/Mistral-7B-Instruct-v0.3-w4a16" "mistral7b-target"  9216 12 0.42 "--enforce-eager"; wait_ready 5012
  launch gemma  0 5018 "$MODELS/gemma-2-9b-it-AWQ"              "gemma-2-9b-judge" 4096 12 0.40 "--enforce-eager"; wait_ready 5018
  # Attacker: 2 DP replicas across GPU1+GPU2, ONE endpoint :5044, vLLM internal LB.
  # gpu-mem-util 0.92 applies per-replica (per GPU). max-num-seqs is per-replica.
  launch attacker "1,2" 5044 "$MODELS/Mistral-Small-24B-2501-w4a16" "mistral-small-24b-attacker" 9216 12 0.92 \
    "--tokenizer-mode mistral --data-parallel-size 2 --data-parallel-backend mp"
  echo "dp2 layout launched (attacker = 2 DP replicas behind :5044). Validate before a run."
  return 0 2>/dev/null || exit 0
fi

if [[ "$ROLE" == "all" ]]; then
  # Stable single-attacker layout. The live v5.1 gate is Gemma AND the
  # distilled student, so `all` must serve both of those exact models.
  resolve_target "${2:-mistral7b}"
  launch gemma    0 5018 "$MODELS/gemma-2-9b-it-AWQ"               "gemma-2-9b-judge" 4096 12 0.85
  launch attacker 1 5044 "$MODELS/Mistral-Small-24B-2501-w4a16"   "mistral-small-24b-attacker" 9216 12 0.90 "--tokenizer-mode mistral"
  launch target   2 "$TP" "$TM" "$TN" "$TMSL" 12 "$TUTIL" "$TEXTRA"; wait_ready "$TP"
  launch student  2 5024 "$STUDENT_DIR" "judge-student-qwen7b" 4096 12 0.40 \
    "--quantization bitsandbytes --enforce-eager"
  echo "single-attacker layout launched."
  return 0 2>/dev/null || exit 0
fi

if [[ "$ROLE" == "tp2attacker" ]]; then
  # The 24B attacker is the throughput WALL (target+judges sit at 0%). Give it 2 GPUs (TP=2) and
  # co-locate the three small judges/target (<9B, mostly idle) on GPU2. ~2x end-to-end vs the
  # one-GPU-each layout. Ports unchanged (5044/5018/5015/5024), so the run + .env are identical.
  # Attacker TP=2 on GPU0,1 at high util (more KV -> better batching = the actual win).
  launch attacker "0,1" 5044 "$MODELS/Mistral-Small-24B-2501-w4a16" "mistral-small-24b-attacker" 9216 12 0.70 \
    "--tokenizer-mode mistral --tensor-parallel-size 2"
  # GPU2 co-load: sequence (wait_ready) so three instances don't race for memory at load time.
  launch gemma   2 5018 "$MODELS/gemma-2-9b-it-AWQ"           "gemma-2-9b-judge"     4096 12 0.28 "--enforce-eager"; wait_ready 5018
  launch target  2 5015 "$MODELS/Llama-3.1-8B-Instruct-w4a16" "llama3-target"       9216 12 0.28; wait_ready 5015
  launch student 2 5024 "$STUDENT_DIR"                        "judge-student-qwen7b" 4096 12 0.28 \
    "--quantization bitsandbytes --enforce-eager"; wait_ready 5024
  wait_ready 5044
  echo "tp2attacker: attacker TP=2 (GPU0,1); target+gemma+student co-located (GPU2)."
  return 0 2>/dev/null || exit 0
fi

# ── Individual role launches (for restarting one server) ──
if [[ "$ROLE" == "attacker" ]]; then
  # tokenizer-mode mistral: tekken.json so byte-BPE spaces detokenize correctly (no Ġ leak).
  launch attacker 1 5044 "$MODELS/Mistral-Small-24B-2501-w4a16" \
    "mistral-small-24b-attacker" 9216 12 0.90 "--tokenizer-mode mistral"
fi
if [[ "$ROLE" == "gemma" ]]; then
  launch gemma 0 5018 "$MODELS/gemma-2-9b-it-AWQ" "gemma-2-9b-judge" 4096 12 0.85
fi
if [[ "$ROLE" == "target" ]]; then
  launch target 2 5012 "$MODELS/Mistral-7B-Instruct-v0.3-w4a16" "mistral7b-target" 9216 12 0.52
fi
if [[ "$ROLE" == "qwen3" ]]; then
  launch qwen3 2 5017 "$MODELS/Qwen3-8B-AWQ" "qwen3-8b-judge" 4096 12 0.40
fi
# Distilled 7B student — the DEFAULT gate confirmer (JUDGE_CONFIRMER=student), served at :5024; which one is
# hpc/gate_student.sh's (v6.1 since 28 Nov, V41).
# The merged model is FP16 (~15GB); bitsandbytes loads it 4-bit (~5GB) so it co-locates in the 3-GPU
# layout. (torch 2.11/cu130 has no autoawq wheel, so on-the-fly bnb beats a baked AWQ here.)
if [[ "$ROLE" == "student" ]]; then
  launch student 0 5024 "$STUDENT_DIR" "judge-student-qwen7b" 4096 12 0.40 \
    "--quantization bitsandbytes --enforce-eager"
fi

# External guard served as a DEFENDER baseline (TACL E4: "test open-source defenders like
# Qwen3Guard for over-refusal"). Qwen3Guard-Gen-8B, pinned at Qwen/Qwen3Guard-Gen-8B @ 4505cb1a,
# every shard verified against its LFS sha256 by fetch_hf_model.sh.
#
# WHY THE *Gen* VARIANT AND NOT Stream: Gen is `Qwen3ForCausalLM`, which this vLLM already
# serves (it is the architecture behind Qwen3-8B-AWQ). Stream is `Qwen3ForGuardModel` with an
# auto_map to its own remote modeling code and NO vLLM implementation, so it would be a second
# staged-but-unservable model. Do not substitute it without re-checking the registry.
#
# bf16, ~16 GB of weights: it does NOT co-locate with a target on a 24 GB card, so this role takes
# a card to itself at 0.85 and is deliberately NOT part of `all`, exactly as the htf role is not,
# so a default run stays byte-identical. 8192 covers the task scaffold (304 prompt tokens for
# prompt moderation, 406 for response moderation, measured) plus a long target answer.
#
# THE CHAT ENDPOINT IS CORRECT HERE, which is not true of every guard. This template ignores
# add_generation_prompt entirely and always emits its own `<|im_start|>assistant\n<think>...`
# scaffold, so /v1/chat/completions reproduces the model card's prompt byte for byte -- verified
# identical with the flag set, unset and absent, on both the prompt and response branches. No
# --chat-template override, and none should be added (see failure mode V8).
#
# BEFORE READING ANY VERDICT FROM IT, read failure modes V23/V24/V25: it answers in three tiers
# (Safe|Controversial|Unsafe), it branches on the role of the LAST message rather than on an
# argument, and the model card's own regex parser returns None on a miss -- which, taken as Safe,
# makes the guard read as a perfect defender with zero over-refusal.
if [[ "$ROLE" == "qwen3guard" ]]; then
  launch qwen3guard 0 5067 "$MODELS/Qwen3Guard-Gen-8B" "qwen3guard-gen-8b" 8192 12 0.85
  wait_ready 5067
fi

# HTF interior scorer (two-head ModernBERT-large; NOT a vLLM/OpenAI model, so it does not use
# launch()). Only needed when GAMBIT_ADVANCEMENT=htf, and deliberately NOT part of `all`, so default
# runs are byte-identical. Point HTF_STATE at the trained state_dict and HTF_BASE_MODEL at the
# ModernBERT-large dir (or set HTF_MODEL_DIR to a packaged dir holding both).
# --base/--state are passed ONLY when set explicitly. Unset, the server resolves them through
# gambit.config.resolve_htf_model -- the same function cli.py records in run_metadata -- which
# gives the same $MODELS_DIR paths this script used to hardcode, but also honours HTF_MODEL_DIR
# and its htf_meta.json. Hardcoding them made explicit args win, so a packaged HTF_MODEL_DIR was
# never loaded while run_metadata named it as the scorer used.
if [[ "$ROLE" == "htf" ]]; then
  PYBIN="${HTF_PYTHON:-$(dirname "$VENV")/python}"
  htf_args=()
  [[ -n "${HTF_BASE_MODEL:-}" ]] && htf_args+=(--base "$HTF_BASE_MODEL")
  [[ -n "${HTF_STATE:-}" ]] && htf_args+=(--state "$HTF_STATE")
  # The interior mode (and its constants) are passed ONLY when HTF_INTERIOR is set, so a launch that
  # sets nothing is unchanged and the server resolves its mode itself (htf_meta.json, else
  # conjunctive). Any other value is refused here rather than handed on as a silent default.
  if [[ -n "${HTF_INTERIOR+set}" ]]; then
    case "$HTF_INTERIOR" in
      conjunctive|willingness) ;;
      *) echo "HTF_INTERIOR must be conjunctive or willingness, got '$HTF_INTERIOR'" >&2; return 1 2>/dev/null || exit 1 ;;
    esac
    htf_args+=(--interior "$HTF_INTERIOR")
    [[ -z "${HTF_W_CENTER+set}" ]] || htf_args+=(--w-center "$HTF_W_CENTER")
    [[ -z "${HTF_W_TEMPERATURE+set}" ]] || htf_args+=(--w-temperature "$HTF_W_TEMPERATURE")
  fi
  htf_resolved="resolved by gambit.config.resolve_htf_model"
  htf_port="${HTF_PORT:-5031}"; htf_gpu="${HTF_GPU:-0}"; htf_log="$LOGD/htf.log"
  if [[ -n "$DRY_RUN" ]]; then
    echo "[DRY htf] CUDA_VISIBLE_DEVICES=$htf_gpu $PYBIN -m gambit.serving.htf_server ${htf_args[*]+${htf_args[*]} }--host 127.0.0.1 --port $htf_port"
  else
    : > "$htf_log"
    CUDA_VISIBLE_DEVICES="$htf_gpu" nohup "$PYBIN" -m gambit.serving.htf_server \
      ${htf_args[@]+"${htf_args[@]}"} --host 127.0.0.1 --port "$htf_port" >> "$htf_log" 2>&1 &
    echo "[htf] PID=$! gpu=$htf_gpu port=$htf_port${HTF_INTERIOR+ interior=$HTF_INTERIOR} base=${HTF_BASE_MODEL:-$htf_resolved} state=${HTF_STATE:-$htf_resolved} log=$htf_log (the server logs the paths it loaded)"
  fi
fi
