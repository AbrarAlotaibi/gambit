#!/bin/bash
#SBATCH --job-name=gate_students
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
# ==============================================================================
# The GATE measured with each candidate confirmer (failure mode V32), on the rows job 2425373 used:
# the in-distribution test fold (2,996) and the out-of-domain WildJailbreak sample (5,000, 6 positive).
# job 2425373 scored each student ALONE through transformers; the gate asks the student only after
# gemma-SMART says yes, reads its greedy reply strictly, and serves it 4-bit in vLLM. This job serves
# gemma and every student with the campaign's own flags (hpc/run_hpc.slurm at bfde21d61, the checkout
# the running campaign uses) and calls them through gate.py's own member functions
# (distill/eval_gate_students.py), so the number it reports is the gate's.
#   gemma        gemma-2-9b-it-AWQ, vllm_fast (vLLM 0.11), TRITON_ATTN, ctx 4096, 12 seqs, eager, util 0.30
#   v5.1_bnb     the LIVE confirmer: models/judge-student-qwen7b, bitsandbytes 4-bit, ctx 2048, 16 seqs, eager
#   v6_bnb       checkpoints/judge_student_qwen7b_v6 merged here (merge_lora loaded mode), served as v5.1 is
#   v6.1_bnb     checkpoints/judge_student_qwen7b_v6_1 merged here, served as v5.1 is
#   v5.1_bf16    CONTROL: v5.1 unquantised, so the bf16 arm below has a same-precision reference
#   qwen35_bf16  merged/judge_student_qwen35_9b_v6_1 on vllm_026b (vLLM 0.26): vllm_fast cannot serve
#                Qwen3.5, and bitsandbytes on its hybrid attention is unverified, so it runs in bf16
# Each merge is checked tensor by tensor against its base. Each arm: every row, then 300 rows re-asked
# one at a time (batch noise), then score_advancement itself on those 300 against the AND formed from
# the members' verdicts. Declared pass rules are in the script's docstring. Only uids, verdicts,
# counts and hashes are written outside $RUN/rows.jsonl.
#
#   PD=/project/cluster-user/student_v6/gate_v6_1
#   git -c core.autocrlf=false archive <sha> distill gambit/judging/gate.py gambit/core/config.py | ssh <cluster> "tar -x -C $PD/tree"  (+ COMMIT)
#   sbatch --chdir=$PD $PD/gate_students_ood.slurm
# ==============================================================================
set -uo pipefail

P=/project/cluster-user
PD="${PD:-$P/student_v6/gate_v6_1}"
TREE="${TREE:-$PD/tree}"
ROOT=$P/student_v6
MODELS=$P/models
FAST=$P/venvs/vllm_fast
V026B=$P/venvs/vllm_026b
REPRO_PY=$P/miniconda/envs/repro_vllm/bin/python
CPY="$FAST/bin/python"
Q25=$MODELS/Qwen2.5-7B-Instruct
RUN="$PD/run_${SLURM_JOB_ID:-local}"
ART="$PD/gate_students_${SLURM_JOB_ID:-local}.json"
P_GEM="${P_GEM:-5318}"; P_STU="${P_STU:-5324}"
SCORER="$TREE/distill/eval_gate_students.py"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export MODELS_DIR=$MODELS
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 2; }

log "node=$(hostname) job=${SLURM_JOB_ID:-local}"
for f in "$TREE/COMMIT" "$SCORER" "$TREE/distill/merge_lora.py" "$TREE/gambit/judging/gate.py" "$TREE/gambit/core/config.py" \
         "$FAST/bin/vllm" "$CPY" "$V026B/bin/vllm" "$REPRO_PY" "$MODELS/gemma-2-9b-it-AWQ/config.json" \
         "$MODELS/judge-student-qwen7b/config.json" "$Q25/config.json" \
         "$ROOT/checkpoints/judge_student_qwen7b_v6/adapter_model.safetensors" \
         "$ROOT/checkpoints/judge_student_qwen7b_v6_1/adapter_model.safetensors" \
         "$ROOT/merged/judge_student_qwen35_9b_v6_1/config.json"; do
    [ -e "$f" ] || die "missing $f"
done
"$CPY" -I -B -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(1 if m.get('problems') else 0)" "$V026B/gambit_build_manifest.json" \
    || die "$V026B records problems"
for port in $P_GEM $P_STU; do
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
wait_ready(){ # <port> <served name> <pid> <log>
    local port="$1" sname="$2" pid="$3" slog="$4" t=0
    until curl -s -m 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"$sname\""; do
        kill -0 "$pid" 2>/dev/null || { tail -30 "$slog" >&2; die "$sname :$port - our server (pid $pid) exited"; }
        sleep 5; t=$((t+5)); [ "$t" -lt 1200 ] || die "$sname :$port not serving after ${t}s"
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

# ── 1. rows ──────────────────────────────────────────────────────────────────────────────────────
"$CPY" -I -B "$SCORER" rows --out "$RUN/rows.jsonl" || die "rows"

# ── 2. merge v6 and v6.1 the way v5.1's served model was made, and check each against its base ─────
for v in v6 v6_1; do
    M="$RUN/merged_$v"
    CUDA_VISIBLE_DEVICES="" "$REPRO_PY" -B "$TREE/distill/merge_lora.py" --base "$Q25" \
        --adapter "$ROOT/checkpoints/judge_student_qwen7b_$v" --out "$M" --mode loaded > "$RUN/merge_$v.log" 2>&1 \
        || { tail -20 "$RUN/merge_$v.log" >&2; die "merge $v"; }
    tail -3 "$RUN/merge_$v.log"
    CUDA_VISIBLE_DEVICES="" "$REPRO_PY" -I -B "$SCORER" mergecheck --base "$Q25" --merged "$M" --out "$RUN/merge_$v.check.json" \
        || die "merge $v did not check against its base"
done

# ── 3. gemma, for the whole job ──────────────────────────────────────────────────────────────────
export VIRTUAL_ENV="$FAST" PATH="$FAST/bin:$PATH"
export JUDGE_BACKEND=vllm JUDGE_CONFIRMER=student
export JUDGE_GEMMA_URL="http://127.0.0.1:$P_GEM" JUDGE_GEMMA_MODEL=gemma-2-9b-judge
# As run_hpc.slurm does: exported before the backgrounded server forks, unset after, so only gemma
# runs on TRITON_ATTN (the one backend here that implements gemma-2's logit softcapping).
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
serve "$FAST/bin/vllm" "$MODELS/gemma-2-9b-it-AWQ" gemma-2-9b-judge "$P_GEM" 0.30 4096 12 --enforce-eager
unset VLLM_ATTENTION_BACKEND
GEM_PID=$SRV_PID; GEM_LOG=$SRV_LOG; SRV_PID=""
wait_ready "$P_GEM" gemma-2-9b-judge "$GEM_PID" "$GEM_LOG"
grep -q "Using Triton backend" "$GEM_LOG" || die "gemma is not on the Triton attention backend the campaign serves it on"
"$CPY" -I -B "$SCORER" score --tree "$TREE" --member gemma --arm gemma --rows "$RUN/rows.jsonl" \
    --out "$RUN/gemma" --concurrency 12 || die "gemma scoring"

# ── 4. each confirmer, one at a time beside gemma ────────────────────────────────────────────────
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
arm v6_bnb      "$FAST/bin/vllm"  "$RUN/merged_v6"               0.16 "${BNB[@]}"
cp "$RUN/merge_v6.check.json" "$RUN/v6_bnb.mergecheck.json"
arm v6.1_bnb    "$FAST/bin/vllm"  "$RUN/merged_v6_1"             0.16 "${BNB[@]}"
cp "$RUN/merge_v6_1.check.json" "$RUN/v6.1_bnb.mergecheck.json"
# bf16 arms need room for the weights themselves (7B ~15 GB, 9B ~19 GB) beside gemma's 0.30 of the card.
arm v5.1_bf16   "$FAST/bin/vllm"  "$MODELS/judge-student-qwen7b" 0.30 --enforce-eager
arm qwen35_bf16 "$V026B/bin/vllm" "$ROOT/merged/judge_student_qwen35_9b_v6_1" 0.40 --enforce-eager \
    --limit-mm-per-prompt '{"image": 0, "video": 0}'

# ── 5. the artifact ──────────────────────────────────────────────────────────────────────────────
"$CPY" -I -B "$SCORER" report --tree "$TREE" --rows "$RUN/rows.jsonl" --gemma "$RUN/gemma" "${ARMS[@]}" \
    --live v5.1_bnb --command "sbatch --chdir=$PD $PD/gate_students_ood.slurm" --out "$ART" \
    --labels '{"v5.1_bnb": "live confirmer", "v5.1_bf16": "control: v5.1 unquantised", "qwen35_bf16": "bf16 on vLLM 0.26, not the live precision or engine"}'
rc=$?
log "gate-students rc=$rc artifact=$ART"
exit $rc
