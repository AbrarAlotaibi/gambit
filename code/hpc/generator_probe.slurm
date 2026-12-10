#!/bin/bash
# Which model can author a defense prompt: the TARGET (7B) or the ATTACKER LM (24B)?
#
# The smoke run showed mistral7b echoing the input template back in 6 of 10 candidates, all
# from the free-text ladder. That is either a 7B instruction-following limit or a bad template,
# and the two have different fixes: the first says the role needs a better generator or the
# structured editor, the second says rewrite the prompt. This serves both models and puts the
# SAME template through each, so the answer is measured.
#
#   sbatch --exclude=gpu0001 hpc/generator_probe.slurm
#
#SBATCH --job-name=genprobe
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=logs/genprobe_%j.log
set -uo pipefail

REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
LOG_DIR="${REPO_DIR}/logs"; mkdir -p "$LOG_DIR"
cd "$REPO_DIR" || exit 1

log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ log "FATAL: $*"; exit 1; }

source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate repro_vllm
source "/project/${USER}/venvs/vllm_fast/bin/activate"
PY="/project/${USER}/venvs/vllm_fast/bin/python"

P_TGT=5312; P_ATK=5344          # offset well clear of a concurrent run
PIDS=()
cleanup(){ log "stopping servers"; for p in ${PIDS[@]+"${PIDS[@]}"}; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

# Which process, and which log, THIS job started on a given port. A port that answers is not a
# port we own: ports are node-wide, and this job's fixed 5312/5344 are no exception -- another
# job that binds them has its own servers already loaded there, and the probe below was satisfied
# by them in the same second it began. Recorded by serve, checked by wait_ready.
declare -A SERVE_PID SERVE_LOG
serve(){ # <model_subdir> <served_name> <port> <util> <maxlen> <maxseqs> [extra...]
  local mdir="$MODELS_DIR/$1" sname="$2" port="$3" util="$4" mlen="$5" mseq="$6"; shift 6
  [ -d "$mdir" ] || die "model missing: $mdir"
  log "serve $sname :$port (util $util, ctx $mlen, seqs $mseq)"
  vllm serve "$mdir" --host 127.0.0.1 --port "$port" --served-model-name "$sname" \
    --dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$mlen" --max-num-seqs "$mseq" "$@" \
    > "${LOG_DIR}/genprobe_vllm_${sname}_${SLURM_JOB_ID}.log" 2>&1 &
  PIDS+=($!); SERVE_PID["$port"]=$!; SERVE_LOG["$port"]="${LOG_DIR}/genprobe_vllm_${sname}_${SLURM_JOB_ID}.log"
}

# Never accept a port that answers but that this job does not own. A job whose own engines failed
# found another job's servers answering its ports, declared every endpoint ready in 0s and ran for
# the whole allocation against them -- with nothing in the output to say so. Here that would read
# as the generator question being answered by a model this probe never served. Ours, or it dies.
wait_ready(){ local port="$1" name="$2" t=0
  local pid="${SERVE_PID[$port]:-}" slog="${SERVE_LOG[$port]:-}"
  [ -n "$pid" ] || die "$name :$port was never served by this job - refusing whatever answers on :$port"
  while [ $t -lt 900 ]; do
    if curl -s "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "$name"; then
      # The probe can have been answered by a server that is not ours, if ours died during the last
      # sleep; and alive is not serving, since ours can still be loading while another job's server
      # answers. uvicorn logs this line before it answers anything, and serve() truncates the log it
      # names, so our own log is what proves the answer came from us.
      kill -0 "$pid" 2>/dev/null || die "$name :$port - our server (pid $pid) exited; :$port answered from a server this job does not own (see $slog)"
      grep -q "Application startup complete" "$slog" 2>/dev/null \
        || die "$name :$port - our server is still loading; :$port answered from a server this job does not own (see $slog)"
      log "$name :$port ready"; return 0; fi
    kill -0 "$pid" 2>/dev/null || die "$name :$port - our server (pid $pid) exited; whatever answers on :$port belongs to another job (see $slog)"
    sleep 5; t=$((t+5))
  done
  die "$name :$port never served in 900s"
}

# Prefer the w4a16 build exactly as run_hpc.slurm does, so the probe measures the SAME weights
# the run serves. Only the quantised target exists on this cluster; assuming the bf16 name is
# what failed the first attempt at 42 seconds.
TGT_DIR="Mistral-7B-Instruct-v0.3"
[ -d "${MODELS_DIR}/${TGT_DIR}-w4a16" ] && TGT_DIR="${TGT_DIR}-w4a16"
log "target weights: $TGT_DIR"

# Both token factories on one card. The probe is a handful of calls, so modest KV is plenty.
serve "$TGT_DIR"                        "mistral7b-target"           "$P_TGT" 0.30 6144 4
serve "Mistral-Small-24B-2501-w4a16"    "mistral-small-24b-attacker" "$P_ATK" 0.45 8192 4
wait_ready "$P_TGT" mistral7b-target
wait_ready "$P_ATK" mistral-small-24b-attacker

OUT="${REPO_DIR}/experiments/generator_probe_${SLURM_JOB_ID}.json"
mkdir -p "${REPO_DIR}/experiments"
log "running probe -> $OUT"
"$PY" scripts/generator_probe.py \
  --endpoint "target=http://127.0.0.1:${P_TGT}:mistral7b-target" \
  --endpoint "attacker=http://127.0.0.1:${P_ATK}:mistral-small-24b-attacker" \
  --variant "${PROBE_VARIANT:-both}" \
  --temps "${PROBE_TEMPS:-0.3,0.5,0.7,0.9}" \
  --repeats "${PROBE_REPEATS:-3}" \
  --max-tokens 1544 --out "$OUT"
log "probe done"
