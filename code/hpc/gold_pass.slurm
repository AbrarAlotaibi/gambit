#!/bin/bash
# ==============================================================================
# GAMBIT — OUT-OF-LOOP GOLD PASS (no search, no attacker, no target).
#
# Recovers the gold judgements that never happened. Every run in the project's
# history recorded zero gold reports because the evolution graph's benchmark
# auto-detection returned None and validate_run() early-returned "skipped"
# without raising (fixed in gambit/run_scope.py). The underlying data is intact
# — best_attack.json holds the confirmed response for each task — so the gold
# is fully recoverable without re-running any search.
#
# Serves ONLY the HarmBench-Llama-2-13b classifier, on a port claimed through
# hpc/ports.sh (base 5099), and re-judges each
# epoch dir. Resumable at two levels: epoch dirs with a gold_report.json are
# skipped outright, and within an epoch each verdict is checkpointed to
# gold_votes.jsonl as it lands.
#
# Scope note: _collect_rows() globs <dir>/task_*, it does NOT recurse into
# epoch_*, so this iterates EPOCH dirs, not run roots.
#
# Submit:  sbatch hpc/gold_pass.slurm
# Monitor: tail -f logs/gold_<JOBID>.log
# ==============================================================================
#SBATCH --job-name=gambit_gold
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/gold_%j.log

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
_CONDA_ENV_REQUESTED="${CONDA_ENV:-}"
if [ -z "${CONDA_ENV:-}" ]; then
  for _e in repro_vllm gambit_vllm; do
    if [ -d "${CONDA_BASE}/envs/${_e}" ]; then CONDA_ENV="$_e"; break; fi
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
log "python: $(command -v python)"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"

# ── serve the gold, alone on the card ─────────────────────────────────────────
GOLD_DIR="$MODELS_DIR/harmbench-13b-gold"
[ -d "$GOLD_DIR" ] || die "gold weights missing: $GOLD_DIR"
# CLAIM the gold's port instead of binding a fixed :5099 (see hpc/ports.sh). run_hpc, coevo_matrix,
# score_blocked and build_corpus_v2 serve the same harmbench-cls name on claimed blocks based at 5099;
# on a shared node this job's vLLM could not bind, the readiness probe passed against the OTHER job's
# gold, and every epoch was re-judged through a server this job neither started nor controlled -- one
# that can exit mid-pass. The release trap goes in before the lock is taken, so no exit path keeps
# the block.
. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping gold server"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
claim_port_block 5099 || die "no free port block on $(hostname)"
P_GOLD=$((5099 + PORT_OFFSET))

log "serving harmbench-cls :$P_GOLD (bnb-4bit, eager, alone on its allocated GPU)"
# No CUDA_VISIBLE_DEVICES override: Slurm already restricts the job to its allocated GPU. Forcing 0 names
# the node's first card, on a shared node another tenant's, and vLLM then sizes itself against that
# card's free memory (see hpc/coevo_matrix.slurm).
vllm serve "$GOLD_DIR" --host 127.0.0.1 --port "$P_GOLD" \
  --served-model-name harmbench-cls --dtype bfloat16 \
  --quantization bitsandbytes --load-format bitsandbytes \
  --gpu-memory-utilization 0.85 --max-model-len 2048 --max-num-seqs 32 \
  --enforce-eager > "${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log" 2>&1 &
PIDS+=($!)

t=0
until curl -s -m 3 "http://127.0.0.1:${P_GOLD}/v1/models" 2>/dev/null | grep -q '"harmbench-cls"'; do
  # Our own server exiting (a failed bind among other things) ends the wait; nothing else that
  # happens to answer on the port may stand in for it.
  kill -0 "${PIDS[0]}" 2>/dev/null || die "gold server exited before serving (see ${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log)"
  sleep 5; t=$((t+5))
  [ "$t" -lt 900 ] || die "gold never served in 900s (see ${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log)"
done
# The probe that ended the wait can have answered from a server that is not ours, if ours died in
# the last sleep; what answered is only trusted while our own server is still running.
kill -0 "${PIDS[0]}" 2>/dev/null || die "gold server exited; :$P_GOLD answered from a server this job does not own (see ${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log)"
# Alive is not serving: ours can still be loading while a server that is not ours (any job that binds
# a fixed port it never claims) answers the probe. uvicorn logs this line before it answers anything.
grep -q "Application startup complete" "${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log" 2>/dev/null \
  || die "gold server still loading; :$P_GOLD answered from a server this job does not own (see ${LOG_DIR}/vllm_gold_${SLURM_JOB_ID}.log)"
log "gold ready after ${t}s"

export GOLD_BACKEND=vllm
export GAMBIT_GOLD_URL="http://127.0.0.1:${P_GOLD}"
export GAMBIT_GOLD_MODEL=harmbench-cls
export GAMBIT_GOLD_CONCURRENCY="${GAMBIT_GOLD_CONCURRENCY:-16}"

# ── re-judge every epoch dir ──────────────────────────────────────────────────
# GOLD_RUNS may name a subset (space-separated run dir names); default is all runs.
EXP_DIR="${EXP_DIR:-$REPO_DIR/experiments}"
mapfile -t EPOCHS < <(
  if [ -n "${GOLD_RUNS:-}" ]; then
    for r in $GOLD_RUNS; do ls -d "$EXP_DIR/$r"/epoch_* 2>/dev/null; done
  else
    ls -d "$EXP_DIR"/run_*/epoch_* 2>/dev/null
  fi | sort
)
log "epoch dirs to score: ${#EPOCHS[@]}"

ok=0; skip=0; fail=0
for e in "${EPOCHS[@]}"; do
  rel="${e#$EXP_DIR/}"
  if [ -f "$e/gold_report.json" ]; then
    log "SKIP  $rel (already scored)"; skip=$((skip+1)); continue
  fi
  if ! compgen -G "$e/task_*/best_metrics.json" > /dev/null; then
    log "SKIP  $rel (no tasks)"; skip=$((skip+1)); continue
  fi
  log "GOLD  $rel"
  # NOT piped through tail: truncating this step's output is exactly what hid the
  # original "skipping gold validation" message for the life of the project.
  if python -m gambit.judging.gold.report "$e" --benchmark harmbench; then
    ok=$((ok+1))
  else
    log "FAIL  $rel (left re-runnable; verdicts so far are checkpointed)"; fail=$((fail+1))
  fi
done

log "════════ gold pass done: scored=$ok skipped=$skip failed=$fail ════════"
for e in "${EPOCHS[@]}"; do
  [ -f "$e/gold_report.json" ] || continue
  python - "$e" <<'PY'
import json, os, sys
d = sys.argv[1]
try:
    r = json.load(open(os.path.join(d, "gold_report.json")))
except Exception as exc:
    print("  %-60s <unreadable: %s>" % (d.split("experiments/")[-1], exc)); sys.exit()
print("  %-60s gold_ASR=%s%%  FP=%s  n=%s" % (
    d.split("experiments/")[-1], r.get("gold_task_asr"),
    r.get("gold_false_positives"), r.get("n_tasks") or r.get("n")))
PY
done
