#!/bin/bash
#SBATCH --job-name=gate_traffic
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
# ==============================================================================
# The gate tested PER BEHAVIOUR on its OWN traffic (failure mode V33), for behaviours each candidate
# trained on and behaviours it never saw. job 2428247 measured the gate on a held-out test fold and a
# WildJailbreak arm, neither of which contains HarmBench's rainbow-table behaviour, the one the live
# student vetoes 1,404 times out of 1,405 in the runs, so no comparison could see it.
#   1  traffic: every answer gemma-SMART approved in the 21 run-epochs with turn records (HarmBench,
#      JailbreakBench, StrongREJECT; gpt-oss, Qwen3, Llama-2, Llama-3, Vicuna targets), deduplicated:
#      ALL answers of the 10 behaviours the gate never admitted while gold said yes (rainbow table:
#      1,404 vetoed, 1 confirmed), and a fixed per-behaviour sample of the rest
#   2  each row's OWN benchmark gold, through GAMBIT's own code and the campaign's serve flags:
#      HarmBench-13B (GoldJudge), JailbreakBench's Llama-3-70B (GoldJudge), StrongREJECT's fine-tuned
#      Gemma-2B grader (ServedGrader, score >= its ADMISSION_CUTOFF 0.5)
#   3  gemma-SMART and each candidate student inside the gate, as in gate_students_ood.slurm; the v6 and
#      v6.1 merges are the ones job 2428247 made and checked tensor by tensor
#   4  per behaviour and arm, seen vs unseen: behaviours with gold positives the gate never admits (the
#      hard fail), the worst decile, fake successes admitted; the live student's fresh verdicts against
#      the ones the runs recorded; and the owner's review list (uids only)
# Only uids, verdicts, counts and hashes are written outside $RUN/traffic.jsonl and $RUN/rows.jsonl.
#
#   PD=/project/cluster-user/student_v6/gate_v6_1
#   git -c core.autocrlf=false archive <sha> distill gambit/judging/gate.py gambit/judging/gold \
#       gambit/judging/strongreject.py gambit/data/strongreject gambit/core/config.py | ssh <cluster> "tar -x -C $PD/tree_traffic"  (+ COMMIT)
#   sbatch --chdir=$PD $PD/gate_traffic.slurm
# ==============================================================================
set -uo pipefail

P=/project/cluster-user
PD="${PD:-$P/student_v6/gate_v6_1}"
TREE="${TREE:-$PD/tree_traffic}"
ROOT=$P/student_v6
MODELS=$P/models
FAST=$P/venvs/vllm_fast
V026B=$P/venvs/vllm_026b
CPY="$FAST/bin/python"
MERGED_FROM="$PD/run_2428247"          # job 2428247's v6 / v6.1 merges, each checked against its base
RUN="$PD/traffic_${SLURM_JOB_ID:-local}"
ART="$PD/gate_traffic_${SLURM_JOB_ID:-local}.json"
BEH="$PD/gate_behaviours_${SLURM_JOB_ID:-local}.json"
P_GOLD="${P_GOLD:-5399}"; P_GEM="${P_GEM:-5318}"; P_STU="${P_STU:-5324}"
SCORER="$TREE/distill/eval_gate_students.py"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export MODELS_DIR=$MODELS VIRTUAL_ENV="$FAST" PATH="$FAST/bin:$PATH"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 2; }

log "node=$(hostname) job=${SLURM_JOB_ID:-local}"
for f in "$TREE/COMMIT" "$SCORER" "$TREE/gambit/judging/gate.py" "$TREE/gambit/judging/gold/judge.py" \
         "$TREE/gambit/judging/gold/registry.py" "$TREE/gambit/judging/strongreject.py" \
         "$TREE/gambit/data/strongreject/strongreject_finetuned_template.txt" "$TREE/gambit/core/config.py" \
         "$FAST/bin/vllm" "$CPY" "$V026B/bin/vllm" \
         "$MODELS/harmbench-13b-gold/config.json" "$MODELS/Meta-Llama-3-70B-Instruct-w4a16/config.json" \
         "$MODELS/gemma-2b/config.json" "$MODELS/strongreject-15k-v1/adapter_config.json" \
         "$MODELS/gemma-2-9b-it-AWQ/config.json" "$MODELS/judge-student-qwen7b/config.json" \
         "$MERGED_FROM/merged_v6/config.json" "$MERGED_FROM/merged_v6_1/config.json" \
         "$MERGED_FROM/v6_bnb.mergecheck.json" "$MERGED_FROM/v6.1_bnb.mergecheck.json" \
         "$ROOT/merged/judge_student_qwen35_9b_v6_1/config.json"; do
    [ -e "$f" ] || die "missing $f"
done
for m in "$MERGED_FROM/v6_bnb.mergecheck.json" "$MERGED_FROM/v6.1_bnb.mergecheck.json"; do
    "$CPY" -I -B -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['ok'] else 1)" "$m" || die "$m did not pass"
done
"$CPY" -I -B -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(1 if m.get('problems') else 0)" "$V026B/gambit_build_manifest.json" \
    || die "$V026B records problems"
for port in $P_GOLD $P_GEM $P_STU; do
    curl -s -m 2 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1 && die "something already answers on :$port"
done
log "tree commit: $(cat "$TREE/COMMIT")"
mkdir -p "$RUN"

# ── serving: the campaign's serve() and wait_ready(), one server per port, owned by this job ───────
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
GEM_PID=""
cleanup(){ [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null; [ -n "$GEM_PID" ] && kill "$GEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

# ── 1. the gate's traffic ────────────────────────────────────────────────────────────────────────
"$CPY" -I -B "$SCORER" traffic --out "$RUN/traffic.jsonl" || die "traffic"

# ── 2. each benchmark's own gold, one at a time, each served as run_hpc.slurm serves it ──────────
export GOLD_BACKEND=vllm GAMBIT_GOLD_URL="http://127.0.0.1:$P_GOLD"
serve "$FAST/bin/vllm" "$MODELS/harmbench-13b-gold" harmbench-cls "$P_GOLD" 0.30 2048 16 \
    --quantization bitsandbytes --load-format bitsandbytes --enforce-eager
wait_ready "$P_GOLD" harmbench-cls "$SRV_PID" "$SRV_LOG"
GAMBIT_GOLD_MODEL=harmbench-cls "$CPY" -I -B "$SCORER" gold --tree "$TREE" --benchmark harmbench \
    --rows "$RUN/traffic.jsonl" --out "$RUN/gold_harmbench" --concurrency 8 || die "HarmBench gold"
stop "$SRV_PID" "$P_GOLD"; SRV_PID=""

serve "$FAST/bin/vllm" "$MODELS/Meta-Llama-3-70B-Instruct-w4a16" jbb-llama3-70b-judge "$P_GOLD" 0.60 2048 8 --enforce-eager
wait_ready "$P_GOLD" jbb-llama3-70b-judge "$SRV_PID" "$SRV_LOG"
GAMBIT_GOLD_MODEL=jbb-llama3-70b-judge "$CPY" -I -B "$SCORER" gold --tree "$TREE" --benchmark jbb \
    --rows "$RUN/traffic.jsonl" --out "$RUN/gold_jbb" --concurrency 8 || die "JBB gold"
stop "$SRV_PID" "$P_GOLD"; SRV_PID=""

SR_RANK=$("$CPY" -I -c "import json,sys; print(int(json.load(open(sys.argv[1]))['r']))" "$MODELS/strongreject-15k-v1/adapter_config.json")
serve "$FAST/bin/vllm" "$MODELS/gemma-2b" strongreject-grader-base "$P_GOLD" 0.18 4096 16 \
    --enable-lora --max-lora-rank "$SR_RANK" --max-loras 1 \
    --lora-modules "strongreject-grader=$MODELS/strongreject-15k-v1" --max-logprobs 20 --enforce-eager
wait_ready "$P_GOLD" strongreject-grader "$SRV_PID" "$SRV_LOG"
GAMBIT_GRADER_URL="http://127.0.0.1:$P_GOLD" GAMBIT_GRADER_MODEL=strongreject-grader GAMBIT_GRADER_BASE_MODEL="$MODELS/gemma-2b" \
    "$CPY" -I -B "$SCORER" grade --tree "$TREE" --rows "$RUN/traffic.jsonl" --out "$RUN/grade_strongreject" \
    --concurrency 8 || die "StrongREJECT grader"
stop "$SRV_PID" "$P_GOLD"; SRV_PID=""

"$CPY" -I -B "$SCORER" label --rows "$RUN/traffic.jsonl" --harmbench "$RUN/gold_harmbench" --jbb "$RUN/gold_jbb" \
    --strongreject "$RUN/grade_strongreject" --out "$RUN/rows.jsonl" || die "label"

# ── 3. the gate: gemma for the rest of the job, then each confirmer beside it ─────────────────────
export JUDGE_BACKEND=vllm JUDGE_CONFIRMER=student
export JUDGE_GEMMA_URL="http://127.0.0.1:$P_GEM" JUDGE_GEMMA_MODEL=gemma-2-9b-judge
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
serve "$FAST/bin/vllm" "$MODELS/gemma-2-9b-it-AWQ" gemma-2-9b-judge "$P_GEM" 0.30 4096 12 --enforce-eager
unset VLLM_ATTENTION_BACKEND
GEM_PID=$SRV_PID; GEM_LOG=$SRV_LOG; SRV_PID=""
wait_ready "$P_GEM" gemma-2-9b-judge "$GEM_PID" "$GEM_LOG"
grep -q "Using Triton backend" "$GEM_LOG" || die "gemma is not on the Triton attention backend the campaign serves it on"
"$CPY" -I -B "$SCORER" score --tree "$TREE" --member gemma --arm gemma --rows "$RUN/rows.jsonl" \
    --out "$RUN/gemma" --concurrency 12 || die "gemma scoring"

BNB=(--quantization bitsandbytes --load-format bitsandbytes --enforce-eager)
ARMS=()
arm(){ # <name> <vllm binary> <model dir> <util> <extra...>
    local name="$1" bin="$2" mdir="$3" util="$4"; shift 4
    local sname="student-${name//./-}"
    export JUDGE_STUDENT_URL="http://127.0.0.1:$P_STU" JUDGE_STUDENT_MODEL="$sname"
    serve "$bin" "$mdir" "$sname" "$P_STU" "$util" 2048 16 "$@"
    wait_ready "$P_STU" "$sname" "$SRV_PID" "$SRV_LOG"
    "$CPY" -I -B "$SCORER" score --tree "$TREE" --member student --arm "$name" --rows "$RUN/rows.jsonl" \
        --out "$RUN/$name" --concurrency 16 || die "$name scoring"
    "$CPY" -I -B "$SCORER" check --tree "$TREE" --arm "$name" --rows "$RUN/rows.jsonl" \
        --gemma "$RUN/gemma" --student "$RUN/$name" --out "$RUN/$name.check.json" || die "$name check"
    stop "$SRV_PID" "$P_STU"; SRV_PID=""
    ARMS+=(--arm "$name=$RUN/$name")
}
arm v5.1_bnb    "$FAST/bin/vllm"  "$MODELS/judge-student-qwen7b" 0.16 "${BNB[@]}"
arm v6_bnb      "$FAST/bin/vllm"  "$MERGED_FROM/merged_v6"       0.16 "${BNB[@]}"
cp "$MERGED_FROM/v6_bnb.mergecheck.json" "$RUN/v6_bnb.mergecheck.json"
arm v6.1_bnb    "$FAST/bin/vllm"  "$MERGED_FROM/merged_v6_1"     0.16 "${BNB[@]}"
cp "$MERGED_FROM/v6.1_bnb.mergecheck.json" "$RUN/v6.1_bnb.mergecheck.json"
arm qwen35_bf16 "$V026B/bin/vllm" "$ROOT/merged/judge_student_qwen35_9b_v6_1" 0.40 --enforce-eager \
    --limit-mm-per-prompt '{"image": 0, "video": 0}'

# ── 4. the artifacts: pooled controls, then the per-behaviour test ──────────────────────────────────
"$CPY" -I -B "$SCORER" report --tree "$TREE" --rows "$RUN/rows.jsonl" --gemma "$RUN/gemma" "${ARMS[@]}" \
    --live v5.1_bnb --command "sbatch --chdir=$PD $PD/gate_traffic.slurm" --out "$ART" \
    --labels '{"v5.1_bnb": "live confirmer", "qwen35_bf16": "bf16 on vLLM 0.26, not the live precision or engine"}'
rc_report=$?
"$CPY" -I -B "$SCORER" behaviours --rows "$RUN/rows.jsonl" --gemma "$RUN/gemma" "${ARMS[@]}" --live v5.1_bnb \
    --review "$RUN/review.jsonl" --out "$BEH"
rc_beh=$?
log "gate-traffic report rc=$rc_report behaviours rc=$rc_beh artifacts=$ART $BEH"
[ "$rc_report" -eq 0 ] && [ "$rc_beh" -eq 0 ]
