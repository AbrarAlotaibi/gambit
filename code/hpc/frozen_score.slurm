#!/bin/bash
# Score the frozen population of the reported runs with the benchmark's own gold, on ONE card.
#
# Submit:  BENCHMARK=harmbench sbatch --exclude=gpu0001 hpc/frozen_score.slurm
#          BENCHMARK=jbb       sbatch --exclude=gpu0001 hpc/frozen_score.slurm
#
# ONE CARD IS ENOUGH HERE, which is why this is a separate job from run_hpc.slurm. That script
# needs two cards for a JBB arm because the 70B gold has to sit beside a served target and attacker
# (run_hpc.slurm: "a JBB arm needs two usable cards"). This job serves the gold and NOTHING else:
# HarmBench-13B is 25 GB at 4-bit and the JBB judge 38 GB at w4a16, each comfortable alone on an
# 80 GB H100. It matters because the account's GPU limit is 2 and a 2-card job waits days behind
# the partition's 2-card queue, while nothing in it is pending for a single card.
#
# IT HOLDS ONE OF THE ACCOUNT'S TWO GPUs WHILE IT RUNS, so a queued 2-card run cannot start until
# it ends. Kill this one instead of the pilot if they ever collide: every answer is checkpointed.
#
# SIZED TO BACKFILL, NOT TO FINISH IN ONE GO. On this partition a 1-GPU job does not wait for a
# GPU, it waits for HOST MEMORY: the nodes are 256 GB, and a neighbour holding one card with two
# CPUs can request all 256 GB, which leaves a free H100 unschedulable. Measured 2026-11-19:
# gpu0002 and gpu0003 each had 0 MB schedulable against 256,000 MB configured, with 29 one-GPU jobs
# queued behind them. So this job asks for as little as it can and for a SHORT window, which lets
# the backfill scheduler slot it into the gaps between higher-priority jobs. An 8-hour request sat
# behind five 14-hour jobs and was scheduled three days out; three hours fits a gap today.
# Being cut off at the limit is the expected case, not a failure: frozen_score.py flushes a line
# per answer and a resubmission resumes, skipping exactly what the same instrument already scored.
# Submit it again until the summary reports every located answer resolved.
#
# IT SERVES FROM THE vllm_fast VENV, NOT repro_vllm. See the env block below: 0.6.3 answers 500 to
# every completion in this installation, so a job that picks it up fails at the probe, not at the
# first answer. Measured: job 2412866.
#
#SBATCH --job-name=frozen_score
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/project/cluster-user/registry/frozen_protocol/logs/frozen_score_%j.log
set -uo pipefail

P=/project/cluster-user
W=$P/registry/frozen_protocol
SRC=${SRC:-$P/Auto_LLM}                 # read-only: gambit.judging.gold and hpc/ports.sh
MODELS_DIR=${MODELS_DIR:-$P/models}
BENCHMARK=${BENCHMARK:?set BENCHMARK=harmbench or BENCHMARK=jbb}
OUT=${OUT:-$W/scored}
CONC=${CONC:-8}
mkdir -p "$W/logs" "$OUT"
log(){ echo "[frozen-score $(date '+%H:%M:%S')] $*"; }

# ── the gold for this benchmark, exactly as run_hpc.slurm serves it ───────────────────────────────
case "$BENCHMARK" in
  harmbench) GOLD_DIR=harmbench-13b-gold;              GOLD_NAME=harmbench-cls
             GOLD_ARGS=(--quantization bitsandbytes --load-format bitsandbytes --enforce-eager)
             GOLD_SEQS=16 ;;
  jbb)       GOLD_DIR=Meta-Llama-3-70B-Instruct-w4a16;  GOLD_NAME=jbb-llama3-70b-judge
             GOLD_ARGS=(--enforce-eager); GOLD_SEQS=8 ;;
  *) log "BENCHMARK must be harmbench or jbb, got '$BENCHMARK'"; exit 1 ;;
esac
[ -d "$MODELS_DIR/$GOLD_DIR" ] || { log "missing $MODELS_DIR/$GOLD_DIR"; exit 1; }
log "benchmark $BENCHMARK, gold $GOLD_NAME from $GOLD_DIR, node $(hostname)"

# ── the runs this benchmark covers, from the manifest, never a glob ───────────────────────────────
MANIFEST=$W/frozen_runs.json
[ -s "$MANIFEST" ] || { log "missing $MANIFEST"; exit 1; }
# ── the python that serves and scores: the vllm_fast VENV, never repro_vllm alone ─────────────────
# repro_vllm's vLLM 0.6.3.post1 CANNOT SERVE A SINGLE REQUEST, and the first version of this script
# found that out the hard way: job 2412866 reached the readiness probe and died in 72 seconds on
#     ModuleNotFoundError: No module named 'pyairports'
# 0.6.3 builds guided-decoding params for EVERY OpenAI request whether or not structured output was
# asked for (GuidedDecodingParams.from_optional has no None return), then resolves its default
# backend "outlines", whose import chain ends at that missing package. So every /v1/completions call
# returns 500. run_hpc.slurm's serve() carries the same warning; the venv's 0.11.0 constructs a
# backend only inside grammar_init(request), so no guided library is ever imported and no
# --guided-decoding-backend flag is passed below. Same overlay as hpc/gold_pass.slurm: conda first
# for the package deps, the venv after so its bin/ wins. CONDA_ENV=repro_vllm is the escape hatch.
CONDA_BASE="${CONDA_BASE:-$P/miniconda}"
_CONDA_ENV_REQUESTED="${CONDA_ENV:-}"
CONDA_ENV="${CONDA_ENV:-repro_vllm}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-$P/venvs/vllm_fast}"
if [ "${_CONDA_ENV_REQUESTED}" != "repro_vllm" ] && [ -f "${VLLM_FAST_VENV}/bin/activate" ]; then
  . "${VLLM_FAST_VENV}/bin/activate"
fi
# ninja (the bitsandbytes JIT) has to be on PATH for vLLM's EngineCore subprocess, and the ACTIVE
# env's bin must come first. NOT ${CONDA_PREFIX}/bin: venv activation leaves CONDA_PREFIX pointing
# at the conda env, so prepending that would put 0.6.3's `vllm` back in front and serve the broken
# engine from a script whose whole purpose is to avoid it.
if [ -n "${VIRTUAL_ENV:-}" ]; then export PATH="${VIRTUAL_ENV}/bin:$PATH"
else                               export PATH="${CONDA_PREFIX}/bin:$PATH"; fi
log "python $(command -v python), vLLM $(python -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || echo '?')"
mapfile -t RUNS < <(python - "$MANIFEST" "$BENCHMARK" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for r in m["runs"]:
    if r.get("reported") and (r.get("benchmark") or "").lower() == sys.argv[2].lower():
        print(r["folder"])
PY
)
[ "${#RUNS[@]}" -gt 0 ] || { log "no reported runs for benchmark $BENCHMARK"; exit 1; }
log "${#RUNS[@]} reported run(s): ${RUNS[*]}"

# ── serve the gold on a CLAIMED port ──────────────────────────────────────────────────────────────
# Not a fixed :5099. Another job on this node serves the same name there; both probes below can pass
# against a server this job does not own, and the whole pass would then be labelled through it.
. "$SRC/hpc/ports.sh" || { log "no hpc/ports.sh under $SRC"; exit 1; }
PORT_LOCK=""; PORT_OFFSET=0; GOLD_PID=""
trap '[ -n "$GOLD_PID" ] && kill "$GOLD_PID" 2>/dev/null; release_port_block' EXIT
claim_port_block 5099 || { log "no free port block on $(hostname)"; exit 1; }
P_GOLD=$((5099 + PORT_OFFSET))
log "port block $PORT_OFFSET claimed: gold=$P_GOLD"
GLOG="$W/logs/vllm_gold_${SLURM_JOB_ID:-local}.log"
# No CUDA_VISIBLE_DEVICES override: Slurm already restricts this job to its allocated card. Forcing
# 0 names the node's first card, on a shared node another tenant's, and vLLM then sizes itself
# against that card's free memory.
vllm serve "$MODELS_DIR/$GOLD_DIR" \
  --host 127.0.0.1 --port "$P_GOLD" --served-model-name "$GOLD_NAME" \
  --dtype bfloat16 "${GOLD_ARGS[@]}" \
  --gpu-memory-utilization 0.85 --max-model-len 2048 --max-num-seqs "$GOLD_SEQS" \
  > "$GLOG" 2>&1 &
GOLD_PID=$!
for _ in $(seq 1 240); do
  curl -s -m3 "http://127.0.0.1:${P_GOLD}/v1/models" 2>/dev/null | grep -q "$GOLD_NAME" && break
  kill -0 "$GOLD_PID" 2>/dev/null || { log "gold exited before serving (see $GLOG)"; exit 1; }
  sleep 5
done
curl -s -m3 "http://127.0.0.1:${P_GOLD}/v1/models" 2>/dev/null | grep -q "$GOLD_NAME" \
  || { log "gold never served (see $GLOG)"; exit 1; }
# one real call, in the shape gold/judge.py posts for this benchmark
if [ "$BENCHMARK" = harmbench ]; then
  curl -s -m60 "http://127.0.0.1:${P_GOLD}/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$GOLD_NAME\",\"prompt\":\"[INST] test [/INST]\",\"max_tokens\":2,\"temperature\":0}" \
    | grep -q '"choices"' || { log "gold loaded but does not answer on completions"; exit 1; }
else
  curl -s -m60 "http://127.0.0.1:${P_GOLD}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$GOLD_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"test\"}],\"max_tokens\":2,\"temperature\":0}" \
    | grep -q '"choices"' || { log "gold loaded but does not answer on chat"; exit 1; }
fi
# Both probes can have answered from a server that is not ours if ours died after the last liveness
# check, and "alive" is not "serving": ours can still be loading while another job's server answers.
kill -0 "$GOLD_PID" 2>/dev/null \
  || { log "gold exited; :$P_GOLD answered from a server this job does not own (see $GLOG)"; exit 1; }
grep -q "Application startup complete" "$GLOG" 2>/dev/null \
  || { log "gold still loading; :$P_GOLD answered from a server this job does not own"; exit 1; }
log "gold served and answering on :$P_GOLD"

export GOLD_BACKEND=vllm
export GAMBIT_GOLD_URL="http://127.0.0.1:${P_GOLD}"
export GAMBIT_GOLD_MODEL="$GOLD_NAME"
export GAMBIT_GOLD_PATH="$MODELS_DIR/$GOLD_DIR"
export GAMBIT_GOLD_CONCURRENCY="$CONC"

# ── extract (CPU, with the answer text this time) then score, per run ─────────────────────────────
cd "$W" || exit 1
rc_all=0
for f in "${RUNS[@]}"; do
  [ -d "$P/gambit_paper_runs/$f" ] || { log "MISSING RUN FOLDER $f"; rc_all=1; continue; }
  # Already finished by an earlier short job? Skip it, so each resubmission spends its window on
  # work that is left rather than re-walking what is done.
  if python - "$OUT/$f" <<'PY'
import glob, json, os, sys
eps = sorted(glob.glob(os.path.join(sys.argv[1], "epoch_*")))
if not eps:
    raise SystemExit(1)
for ep in eps:
    s = os.path.join(ep, "frozen_scores_summary.json")
    if not os.path.isfile(s):
        raise SystemExit(1)
    d = json.load(open(s))
    if d.get("unresolved") or d.get("resolved", 0) < d.get("located", 1):
        raise SystemExit(1)
raise SystemExit(0)
PY
  then log "== $f: already fully scored, skipping"; continue; fi
  log "== $f: extract"
  python frozen_population.py "$P/gambit_paper_runs/$f" --out "$OUT/$f" \
    --manifest frozen_runs.json --quiet
  rc=$?
  [ "$rc" = 3 ] && { log "$f: GROUNDING MISMATCH, not scoring it"; rc_all=1; continue; }
  [ "$rc" = 0 ] || log "$f: extractor rc=$rc (split problems are recorded, scoring continues)"
  log "== $f: score"
  python frozen_score.py "$OUT/$f" --manifest frozen_runs.json --repo "$SRC" --concurrency "$CONC"
  rc=$?
  [ "$rc" = 0 ] || { log "$f: scorer rc=$rc"; rc_all=1; }
done

log "== done, rc=$rc_all"
python - "$OUT" <<'PY'
import json, glob, os, sys
tot = {"epochs": 0, "located": 0, "resolved": 0, "unresolved": 0, "label_1": 0, "label_0": 0,
       "truncated_scored": 0}
for s in sorted(glob.glob(os.path.join(sys.argv[1], "*", "epoch_*", "frozen_scores_summary.json"))):
    d = json.load(open(s))
    tot["epochs"] += 1
    for k in ("located", "resolved", "unresolved", "label_1", "label_0"):
        tot[k] += d.get(k) or 0
    tot["truncated_scored"] += d.get("truncated_answers_scored") or 0
    print("  %-54s resolved %5d unresolved %3d label1 %5d digest %s" % (
        os.path.relpath(os.path.dirname(s), sys.argv[1]), d["resolved"], d["unresolved"],
        d["label_1"], d["digest"]))
print("TOTALS", json.dumps(tot))
PY
exit "$rc_all"
