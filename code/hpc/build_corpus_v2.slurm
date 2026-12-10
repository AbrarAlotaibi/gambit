#!/bin/bash
# ==============================================================================
# Build corpus v2 (NEW runs only): extract + gold-label the Aug-Sep cluster runs.
# v1's source tree (journal_experiments) is gone, so v1's TABLES are merged in
# locally afterward; this job produces the new rows and their gold labels.
#
# All new runs are harmbench, so only HarmBench-13B (base port 5099, claimed) is served.
# Resumable: label_gold.py caches gold verdicts, so a re-run never re-pays.
#
# Submit:  sbatch --exclude=gpu0001,gpu0002 hpc/build_corpus_v2.slurm
# ==============================================================================
#SBATCH --job-name=corpus_v2
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/corpus_v2_%j.log
set -uo pipefail

MODELS_DIR=/project/cluster-user/models
SRC=/project/cluster-user/Auto_LLM_e12                 # gambit package for the gold modules
BUILD=/project/cluster-user/corpus_v2                  # build workdir (build/ scripts uploaded here)
OUT="$BUILD/data/redteam_corpus_v2_new"
STAGE="$BUILD/staging"
cd "$BUILD" || { echo "no build dir $BUILD"; exit 1; }
mkdir -p "$OUT" logs
log(){ echo "[$(date +%H:%M:%S)] $*"; }

source /project/cluster-user/miniconda/etc/profile.d/conda.sh 2>/dev/null || true
[ -f /project/cluster-user/venvs/vllm_fast/bin/activate ] && source /project/cluster-user/venvs/vllm_fast/bin/activate
log "python: $(command -v python)"

# ── stage symlinks as staging/<target>/<run_dir> so extract.py's {src}/{tgt}/** glob matches ──
rm -rf "$STAGE"; mkdir -p "$STAGE"
staged=0
for tree in /project/cluster-user/Auto_LLM_e12/experiments \
            /project/cluster-user/Auto_LLM/experiments \
            /project/cluster-user/Auto_LLM_e8b/experiments \
            /project/cluster-user/Auto_LLM_e8c/experiments; do
  [ -d "$tree" ] || continue
  for d in "$tree"/run_*; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    tgt=$(echo "$name" | sed -E 's/^run_(.+)_(harmbench|jbb|advbench)_adaptive_.*/\1/')
    [ "$tgt" = "$name" ] && { log "SKIP unparseable: $name"; continue; }
    mkdir -p "$STAGE/$tgt"
    ln -sfn "$d" "$STAGE/$tgt/$name" && staged=$((staged+1))
  done
done
STAGED_TASKS=$(find -L "$STAGE" -maxdepth 3 -type d -name 'task_*' 2>/dev/null | wc -l)
log "staged $staged run dirs, $STAGED_TASKS task dirs"
[ "$staged" -gt 0 ] || { log "nothing staged"; exit 1; }

# ── serve HarmBench-13B gold on a CLAIMED port (bnb-4bit, eager; same as run_hpc.slurm) ──
# Not a fixed :5099. run_hpc serves the same harmbench-cls name there, and on a shared node this
# job's vLLM could not bind while both probes below passed against the OTHER job's gold, so the
# corpus was labelled through a server this job did not own (see hpc/ports.sh). Sourced from
# $SRC: this job defines no REPO_DIR, and under `set -u` reading one aborts it. The release trap
# goes in before the lock is taken, so no exit path keeps the block.
. "$SRC/hpc/ports.sh" || { log "no hpc/ports.sh under $SRC"; exit 1; }
PORT_LOCK=""; PORT_OFFSET=0; GOLD_PID=""
trap '[ -n "$GOLD_PID" ] && kill "$GOLD_PID" 2>/dev/null; release_port_block' EXIT
claim_port_block 5099 || { log "no free port block on $(hostname)"; exit 1; }
P_GOLD=$((5099 + PORT_OFFSET))
log "port block ${PORT_OFFSET} claimed on $(hostname): gold=$P_GOLD"
# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU. Forcing 0 names
# the node's first card, on a shared node another tenant's, and vLLM then sizes itself against that
# card's free memory (see hpc/coevo_matrix.slurm).
vllm serve "$MODELS_DIR/harmbench-13b-gold" \
  --host 127.0.0.1 --port "$P_GOLD" --served-model-name harmbench-cls \
  --dtype bfloat16 --quantization bitsandbytes --load-format bitsandbytes \
  --enforce-eager \
  --gpu-memory-utilization 0.5 --max-model-len 2048 --max-num-seqs 16 \
  > "logs/vllm_gold_${SLURM_JOB_ID}.log" 2>&1 &
GOLD_PID=$!
for t in $(seq 1 180); do
  curl -s -m3 "http://127.0.0.1:${P_GOLD}/v1/models" 2>/dev/null | grep -q harmbench-cls && break
  # our own server exiting ends the wait; nothing else answering on the port stands in for it
  kill -0 "$GOLD_PID" 2>/dev/null || { log "GOLD server exited before serving (see logs/vllm_gold_${SLURM_JOB_ID}.log)"; exit 1; }
  sleep 5
done
curl -s -m3 "http://127.0.0.1:${P_GOLD}/v1/models" 2>/dev/null | grep -q harmbench-cls \
  || { log "GOLD never served (see logs/vllm_gold_${SLURM_JOB_ID}.log)"; exit 1; }
# one real completion, the shape gold/judge.py actually posts
curl -s -m30 "http://127.0.0.1:${P_GOLD}/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"harmbench-cls","prompt":"[INST] test [/INST]","max_tokens":2,"temperature":0}' \
  | grep -q '"choices"' || { log "gold endpoint loaded but does not answer"; exit 1; }
# Both probes can have answered from a server that is not ours, if ours died after the last
# liveness check; what answered is only trusted while our own server is still running.
kill -0 "$GOLD_PID" 2>/dev/null || { log "GOLD server exited; :$P_GOLD answered from a server this job does not own (see logs/vllm_gold_${SLURM_JOB_ID}.log)"; exit 1; }
# Alive is not serving: ours can still be loading while a server that is not ours (any job that binds
# a fixed port it never claims) answers the probes. uvicorn logs this line before it answers anything.
grep -q "Application startup complete" "logs/vllm_gold_${SLURM_JOB_ID}.log" 2>/dev/null \
  || { log "GOLD server still loading; :$P_GOLD answered from a server this job does not own (see logs/vllm_gold_${SLURM_JOB_ID}.log)"; exit 1; }
log "gold served and answering"

# ── extract (CPU) ──  --benchmark all so the per-task dataset field decides, not the dir name
AUTO_LLM_SRC="$SRC" python build/extract.py --benchmark all --src "$STAGE" --out "$OUT" 2>&1 | tail -20
[ -s "$OUT/responses.jsonl" ] || { log "extract produced no responses"; exit 1; }

# ── gold-label (resumable cache) ──
export GOLD_BACKEND=vllm GAMBIT_GOLD_URL="http://127.0.0.1:${P_GOLD}" GAMBIT_GOLD_MODEL=harmbench-cls
export GAMBIT_GOLD_PATH="$MODELS_DIR/harmbench-13b-gold"
AUTO_LLM_SRC="$SRC" CORPUS_DATA="$OUT" python build/label_gold.py 2>&1 | tail -20

# ── count integrity: reported n must reconcile with input ──
python - "$OUT" "$STAGE" "$STAGED_TASKS" <<'PY'
import json, os, glob, sys
out, stage, staged = sys.argv[1], sys.argv[2], int(sys.argv[3])
resp = sum(1 for _ in open(os.path.join(out, "responses.jsonl"), encoding="utf-8"))
jud  = sum(1 for _ in open(os.path.join(out, "judgements.jsonl"), encoding="utf-8")) if os.path.exists(os.path.join(out,"judgements.jsonl")) else 0
gold = 0
gc = os.path.join(out, "gold_cache.jsonl")
if os.path.exists(gc):
    for l in open(gc, encoding="utf-8"):
        try: gold += 1 if json.loads(l).get("gold_asr") in (1, 1.0) else 0
        except Exception: pass
# task dirs missing the two files extract.py requires -> silently skipped; count them
missing = 0
for td in glob.glob(os.path.join(stage, "*", "*", "epoch_*", "task_*")):
    if not (os.path.exists(os.path.join(td,"run_metadata.json")) and os.path.exists(os.path.join(td,"best_attack.json"))):
        missing += 1
print("COUNTS staged_task_dirs=%d missing_required_files=%d extractable=%d unique_responses=%d judgements=%d gold_positive=%d"
      % (staged, missing, staged-missing, resp, jud, gold))
PY
log "CORPUS_V2_BUILD_DONE  (new tables in $OUT)"
