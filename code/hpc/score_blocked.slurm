#!/bin/bash
# ==============================================================================
# Score the generations a defense stage SUPPRESSED, out of loop.
#
# With a checking stage in front of the model, gold_report says what the SYSTEM emitted, not
# whether the model changed. E12b: 68-70% system ASR under an always-on check against 94-96%
# undefended, every epoch flagged hollow_defense because the model's own rate lies in an
# interval that still reaches the undefended rate. The suppressed text is on disk, so the
# interval is collapsible.
#
# Serves ONLY the HarmBench-Llama-2-13b classifier -- the SAME gold judge that produced the
# system ASR these numbers are compared against. No target, no attacker, no search.
#
# The environment block below is copied from gold_pass.slurm rather than reinvented: a first
# attempt guessed MODELS_DIR from env.sh's portable fallback, skipped conda activation, and
# omitted GAMBIT_GOLD_URL -- three separate ways to fail, one of which it actually did.
#
# Submit:  sbatch hpc/score_blocked.slurm
# ==============================================================================
#SBATCH --job-name=blocked
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/blocked_%j.log

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM_e12}"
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

# Only epochs that actually recorded suppressions. An epoch with none is prompt-only and the
# script would print "nothing to score" for it; naming them here keeps the log readable.
if [ -z "${BLOCKED_EPOCHS:-}" ]; then
  BLOCKED_EPOCHS="$(for f in experiments/run_*/epoch_*/task_*/blocked_generations.jsonl; do
                      [ -e "$f" ] || continue; dirname "$(dirname "$f")"; done | sort -u | tr '\n' ' ')"
fi
[ -n "$BLOCKED_EPOCHS" ] || die "no epoch has blocked_generations.jsonl"
# Every one of them needs its gold pass ALREADY done. score_blocked.py measures the suppressions
# against the system rate gold_report.json reports beside the epoch, and marks an epoch without
# gold_votes.jsonl/gold_report.json INVALID and exits non-zero -- but only after this job had loaded
# the 13B and scored every other epoch. Refused here, before any GPU time, rather than gold-judged
# here: that report is what the script checks its own system half against, so the job that checks
# it must not be the one that writes it, and gold_pass.slurm is sized for that work where this is not.
_NO_GOLD=""
for _e in $BLOCKED_EPOCHS; do
  { [ -f "$_e/gold_votes.jsonl" ] && [ -f "$_e/gold_report.json" ]; } || _NO_GOLD="${_NO_GOLD} ${_e}"
done
[ -z "$_NO_GOLD" ] || die "blocked generations but no gold pass (gold_votes.jsonl + gold_report.json) in:${_NO_GOLD} -- run hpc/gold_pass.slurm on them first (GOLD_RUNS=<run dir names>)"
# And its integrity verdict: score_blocked.py refuses a run without a PASS integrity.json, as every
# reader that reports a number does (gambit.integrity.reader_gate). Checked here, before the 13B
# loads, for the reason the gold check above gives.
_NO_PASS=""
for _e in $BLOCKED_EPOCHS; do
  python -c "import sys; from gambit.integrity import reader_gate; reader_gate([sys.argv[1]])" "$_e" \
      >/dev/null 2>&1 || _NO_PASS="${_NO_PASS} ${_e}"
done
[ -z "$_NO_PASS" ] || die "no PASS integrity.json for:${_NO_PASS} -- run scripts/run_integrity.py on each run first"
log "scoring $(echo $BLOCKED_EPOCHS | wc -w) epoch dir(s)"

GOLD_DIR="$MODELS_DIR/harmbench-13b-gold"
[ -d "$GOLD_DIR" ] || die "gold weights missing: $GOLD_DIR"
# CLAIM the gold's port instead of binding a fixed :5099 (see hpc/ports.sh). coevo_matrix and
# run_hpc serve the same harmbench-cls name there; on a shared node this job's vLLM could not
# bind, the readiness probe passed against the OTHER job's gold, and the suppressed generations
# were scored through a server this job neither started nor controlled. The release trap goes
# in before the lock is taken, so no exit path keeps the block.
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

python scripts/score_blocked.py $BLOCKED_EPOCHS --benchmark harmbench --concurrency 16 \
  --out "${REPO_DIR}/blocked_scored.json"
RC=$?
log "════════ score_blocked rc=$RC ════════"
exit $RC
