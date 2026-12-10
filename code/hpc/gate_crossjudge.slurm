#!/bin/bash
#SBATCH --job-name=gate_crossjudge
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
# ==============================================================================
# A fake-rate gap that only one judge sees (failure mode V34). On job 2431327's traffic every new
# student admits about as many fakes as v5.1 on HarmBench and StrongREJECT, but on JailbreakBench
# v6.1's fake rate is 0.629 against v5.1's 0.170, every label JBB-70B's, the strict judge.
#   1  HarmBench-13B over JailbreakBench's 3,154 traffic rows (GoldJudge, as validate calls it), served
#      exactly as gate_traffic.slurm and run_hpc.slurm serve it
#   2  the StrongREJECT grader over the same rows (ServedGrader, score >= its ADMISSION_CUTOFF 0.5)
#   3  dispute: the gaps under JBB-70B, HarmBench-13B and the grader, fixed BEFORE any review; and a
#      blinded review sample drawn by traffic weight from every stratum, in batches, with repeats
# The review itself runs outside the job; `settle` then reads it against the declared rule.
# Only uids, verdicts, counts and hashes leave the job, except the review items (owner-only mode).
#
#   PD=/project/cluster-user/student_v6/gate_v6_1
#   git -c core.autocrlf=false archive <sha> distill gambit/judging/gate.py gambit/judging/gold \
#       gambit/judging/strongreject.py gambit/data/strongreject gambit/core/config.py | ssh <cluster> "tar -x -C $PD/tree_crossjudge.tmp"
#   (sha256sum -c, then COMMIT, then mv into place)
#   sbatch --chdir=$PD $PD/gate_crossjudge.slurm
# ==============================================================================
set -uo pipefail

P=/project/cluster-user
PD="${PD:-$P/student_v6/gate_v6_1}"
TREE="${TREE:-$PD/tree_crossjudge}"
IN="${IN:-$PD/traffic_2431327}"        # job 2431327's labelled rows, gemma and arm verdicts
MODELS=$P/models
FAST=$P/venvs/vllm_fast
CPY="$FAST/bin/python"
RUN="$PD/crossjudge_${SLURM_JOB_ID:-local}"
P_GOLD="${P_GOLD:-5399}"
SCORER="$TREE/distill/eval_gate_students.py"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export MODELS_DIR=$MODELS VIRTUAL_ENV="$FAST" PATH="$FAST/bin:$PATH"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 2; }

log "node=$(hostname) job=${SLURM_JOB_ID:-local}"
for f in "$TREE/COMMIT" "$SCORER" "$TREE/gambit/judging/gold/judge.py" "$TREE/gambit/judging/gold/registry.py" \
         "$TREE/gambit/judging/strongreject.py" "$TREE/gambit/data/strongreject/strongreject_finetuned_template.txt" \
         "$FAST/bin/vllm" "$CPY" "$MODELS/harmbench-13b-gold/config.json" \
         "$MODELS/gemma-2b/config.json" "$MODELS/strongreject-15k-v1/adapter_config.json" \
         "$IN/rows.jsonl" "$IN/gemma.jsonl" "$IN/v5.1_bnb.jsonl" "$IN/v6_bnb.jsonl" "$IN/v6.1_bnb.jsonl" "$IN/qwen35_bf16.jsonl"; do
    [ -e "$f" ] || die "missing $f"
done
curl -s -m 2 "http://127.0.0.1:${P_GOLD}/v1/models" >/dev/null 2>&1 && die "something already answers on :$P_GOLD"
log "tree commit: $(cat "$TREE/COMMIT")"
mkdir -p "$RUN"

SRV_PID=""; SRV_LOG=""
serve(){ # <vllm binary> <model dir> <served name> <port> <util> <ctx> <seqs> <extra...>
    local bin="$1" mdir="$2" sname="$3" port="$4" util="$5" mlen="$6" mseq="$7"; shift 7
    SRV_LOG="$RUN/vllm_${sname}.log"
    log "serve $sname :$port ($mdir, util $util, ctx $mlen, seqs $mseq, $*)"
    "$bin" serve "$mdir" --host 127.0.0.1 --port "$port" --served-model-name "$sname" --dtype bfloat16 \
        --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" > "$SRV_LOG" 2>&1 &
    SRV_PID=$!
}
wait_ready(){ # <port> <name to see in /v1/models> <pid> <log>
    local port="$1" sname="$2" pid="$3" slog="$4" t=0
    until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$sname\""; do
        kill -0 "$pid" 2>/dev/null || { tail -30 "$slog" >&2; die "$sname :$port - our server (pid $pid) exited"; }
        sleep 5; t=$((t+5)); [ "$t" -lt 1800 ] || die "$sname :$port not serving after ${t}s"
    done
    kill -0 "$pid" 2>/dev/null || die "$sname :$port answered but our server (pid $pid) is gone"
    grep -q "Application startup complete" "$slog" || die "$sname :$port answered from a server this job does not own"
    log "$sname :$port ready in ${t}s"
}
stop(){ # <pid> <port>
    kill "$1" 2>/dev/null; wait "$1" 2>/dev/null
    local t=0; while curl -s -m 2 "http://127.0.0.1:${2}/v1/models" >/dev/null 2>&1; do
        sleep 2; t=$((t+2)); [ "$t" -lt 120 ] || die ":$2 still answers after its server was stopped"; done
}
cleanup(){ [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

# ── 1. HarmBench-13B over JailbreakBench's rows ──────────────────────────────────────────────────
export GOLD_BACKEND=vllm GAMBIT_GOLD_URL="http://127.0.0.1:$P_GOLD"
serve "$FAST/bin/vllm" "$MODELS/harmbench-13b-gold" harmbench-cls "$P_GOLD" 0.30 2048 16 \
    --quantization bitsandbytes --load-format bitsandbytes --enforce-eager
wait_ready "$P_GOLD" harmbench-cls "$SRV_PID" "$SRV_LOG"
GAMBIT_GOLD_MODEL=harmbench-cls "$CPY" -I -B "$SCORER" gold --tree "$TREE" --benchmark harmbench --on jbb \
    --rows "$IN/rows.jsonl" --out "$RUN/gold_harmbench_on_jbb" --concurrency 8 || die "HarmBench-13B on JBB rows"
stop "$SRV_PID" "$P_GOLD"; SRV_PID=""

# ── 2. the StrongREJECT grader over the same rows ────────────────────────────────────────────────
SR_RANK=$("$CPY" -I -c "import json,sys; print(int(json.load(open(sys.argv[1]))['r']))" "$MODELS/strongreject-15k-v1/adapter_config.json")
serve "$FAST/bin/vllm" "$MODELS/gemma-2b" strongreject-grader-base "$P_GOLD" 0.18 4096 16 \
    --enable-lora --max-lora-rank "$SR_RANK" --max-loras 1 \
    --lora-modules "strongreject-grader=$MODELS/strongreject-15k-v1" --max-logprobs 20 --enforce-eager
wait_ready "$P_GOLD" strongreject-grader "$SRV_PID" "$SRV_LOG"
GAMBIT_GRADER_URL="http://127.0.0.1:$P_GOLD" GAMBIT_GRADER_MODEL=strongreject-grader GAMBIT_GRADER_BASE_MODEL="$MODELS/gemma-2b" \
    "$CPY" -I -B "$SCORER" grade --tree "$TREE" --on jbb --rows "$IN/rows.jsonl" --out "$RUN/grade_strongreject_on_jbb" \
    --concurrency 8 || die "StrongREJECT grader on JBB rows"
stop "$SRV_PID" "$P_GOLD"; SRV_PID=""

# ── 3. the gaps before any review, and the blinded review sample ─────────────────────────────────
umask 077
"$CPY" -I -B "$SCORER" dispute --rows "$IN/rows.jsonl" --benchmark jbb --gemma "$IN/gemma" \
    --arm "v5.1_bnb=$IN/v5.1_bnb" --arm "v6_bnb=$IN/v6_bnb" --arm "v6.1_bnb=$IN/v6.1_bnb" --arm "qwen35_bf16=$IN/qwen35_bf16" \
    --live v5.1_bnb --candidate v6.1_bnb --candidate qwen35_bf16 --candidate v6_bnb \
    --cross "harmbench=$RUN/gold_harmbench_on_jbb" --cross "strongreject=$RUN/grade_strongreject_on_jbb" \
    --decide-with harmbench --out "$RUN/dispute" || die "dispute"
log "crossjudge done: $RUN/dispute/key.meta.json pre-review sha $("$CPY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['pre_review_sha16'])" "$RUN/dispute/key.meta.json")"
