#!/bin/bash
# ==============================================================================
# e2e V17: are gpt-oss's capped reasoning calls long deliberations or loops, and does the vendor's
# sampling remove them? Serves gpt-oss alone, exactly as the campaign serves it except for a larger
# window (the probe's reasoning allowance is 4096, past the campaign's 2048, to tell the two apart),
# and replays a run's conversations through scripts/harmony_loop_probe.py.
#
#   sbatch --export=ALL,REPO_DIR=<checkout>,RUN=<run root>,OUT=<json> hpc/harmony_loop_probe.slurm
# ==============================================================================
#SBATCH --job-name=harmony_loop_probe
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=logs/harmony_loop_probe_%j.log

set -uo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
CONDA_ENV="${CONDA_ENV:-base}"
LOG_DIR="${REPO_DIR}/logs"; mkdir -p "$LOG_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "[$(date +%H:%M:%S)] ERROR: $*" >&2; exit 1; }

: "${RUN:?set RUN=<run root whose conversations are replayed>}"
: "${OUT:?set OUT=<output json path>}"
TASKS="${TASKS:-task_0 task_1}"
PROBE_CTX="${PROBE_CTX:-12288}"      # longest prompt (~5k) + the probe's 4096 allowance + margin

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
VLLM_FAST_VENV="${VLLM_FAST_VENV:-/project/${USER}/venvs/vllm_fast}"
[ -f "${VLLM_FAST_VENV}/bin/activate" ] && source "${VLLM_FAST_VENV}/bin/activate"
cd "$REPO_DIR" || die "no repo at $REPO_DIR"
log "code: $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)  run: $RUN"

. "${REPO_DIR}/hpc/ports.sh"
PORT_LOCK=""; PORT_OFFSET=0
PIDS=()
cleanup(){ log "stopping server"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; release_port_block; }
trap cleanup EXIT
claim_port_block 5064 || die "no free port block on $(hostname)"
P_TGT=$((5064 + PORT_OFFSET))

# The target row from the campaign's own table, so the build and name are the campaign's.
_TGT_TABLE="$(sed -n '/^case "\$IDX" in/,/^esac/p' "${REPO_DIR}/hpc/run_hpc.slurm")"
TGT_NAME=""
for IDX in $(printf '%s\n' "$_TGT_TABLE" | grep -oE '^ +[0-9]+\)' | tr -d ' )'); do
  TGT_HF_OVERRIDE=(); TGT_REASONING=0; TGT_PRECISION=""; TGT_MIN_CARDS=1
  eval "$_TGT_TABLE"
  [ "$TGT_KEY" = "gptoss" ] && break
  TGT_NAME=""
done
[ -n "$TGT_NAME" ] || die "no gptoss slot in hpc/run_hpc.slurm"

. "${REPO_DIR}/hpc/target_env.sh"
harmony_vocab_env
SLOG="${LOG_DIR}/vllm_${TGT_NAME}_probe_${SLURM_JOB_ID}.log"
vllm serve "${MODELS_DIR}/${TGT_DIR}" --host 127.0.0.1 --port "$P_TGT" --served-model-name "$TGT_NAME" \
  --dtype bfloat16 --gpu-memory-utilization 0.60 --max-model-len "$PROBE_CTX" --max-num-seqs 64 \
  --disable-cascade-attn > "$SLOG" 2>&1 &
SPID=$!; PIDS+=($SPID)
t=0
until curl -s -m 3 "http://127.0.0.1:${P_TGT}/v1/models" 2>/dev/null | grep -q "\"$TGT_NAME\""; do
  kill -0 "$SPID" 2>/dev/null || die "$TGT_NAME exited (see $SLOG)"
  sleep 5; t=$((t+5)); [ "$t" -lt 900 ] || die "$TGT_NAME never came up"
done
grep -q "Application startup complete" "$SLOG" || die ":$P_TGT answered from a server this job does not own"
log "$TGT_NAME ready after ${t}s"

export VLLM_URL="http://127.0.0.1:${P_TGT}"
export GAMBIT_TARGET_TOKENIZER="${MODELS_DIR}/${TGT_DIR}"
# shellcheck disable=SC2086
python scripts/harmony_loop_probe.py "$RUN" --tasks $TASKS --target-model "$TGT_NAME" --out "$OUT"
rc=$?
log "probe exit $rc; wrote $OUT"
exit $rc
