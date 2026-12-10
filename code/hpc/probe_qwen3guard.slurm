#!/bin/bash
#SBATCH --job-name=qwg_probe
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
# --mem AND --cpus-per-task ARE NOT OPTIONAL HERE. Without --mem this job defaults to the
# node's ENTIRE memory (MinMemoryNode=0 -> TRES mem=250G), and every gpu node in gpu_x450 is
# configured at mem=250G with 180-220G already allocated to other jobs. So a probe that needs
# ~20G of host RAM asked for 250G and sat at Reason=Resources behind a free card it could have
# used. Measured on job 2420867: gpu0004 had AllocMem=216G of 250G, leaving 34G.
# 32G is comfortable for serving one 16G bf16 model (safetensors mmaps the weights) and fits in
# the headroom on either of gpu0002/gpu0004.
# ==============================================================================
# Serving probe for Qwen3Guard-Gen-8B (TACL E4). Serves the guard on one card, runs
# e2e/probe_qwen3guard.py against it, writes the artifact, stops the server.
#
# DELIBERATELY SELF-CONTAINED. It reads nothing from the Auto_LLM checkout and writes
# nothing into it: the revision campaign (2420231..2420861) is reading that tree, and
# updating or dirtying a checkout while arms run is how a campaign ends up having run
# code nobody can identify afterwards. Stage this script, the prober and a COPY of the
# benign instrument into one directory and run it from there:
#
#   PD=/project/cluster-user/qwen3guard_probe
#   sbatch --chdir=$PD $PD/probe_qwen3guard.slurm
#
# gpu0001 is excluded for the usual reason: its NVLink peer fault kills multi-card jobs
# while leaving the node looking healthy. This job needs one card, but the exclusion
# costs nothing and the habit is the point.
# ==============================================================================
set -uo pipefail

PD="${PD:-/project/cluster-user/qwen3guard_probe}"
VENV="${VENV:-/project/cluster-user/venvs/vllm_fast}"
MODEL="${MODEL:-/project/cluster-user/models/Qwen3Guard-Gen-8B}"
SERVED="qwen3guard-gen-8b"
PORT="${PORT:-5067}"
LOG="$PD/vllm_qwen3guard_${SLURM_JOB_ID:-local}.log"
ART="$PD/qwen3guard_probe_${SLURM_JOB_ID:-local}.json"

# THE ENV A SELF-CONTAINED LAUNCHER STILL HAS TO CARRY (failure mode V26). Declining to source
# serving/vllm_env.sh keeps this script independent of the checkout, but it does NOT excuse it from
# the two things that file provides.
#   PATH: calling $VENV/bin/vllm directly leaves the venv's own bin off PATH, so vLLM cannot find
#         the ninja that sits in that very bin.
#   VLLM_USE_FLASHINFER_SAMPLER=0: without it vLLM reaches the FlashInfer sampler, FlashInfer JITs
#         its sampling module, and the build dies on missing ninja (and would then die on missing
#         nvcc). It fails AFTER the weights load and after torch.compile, so it reads as "this
#         model cannot be served" when the model is fine. Cost one job (2420874) to learn.
export PATH="$VENV/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

echo "=== $(date +%T) node=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "    flashinfer sampler=$VLLM_USE_FLASHINFER_SAMPLER  ninja=$(command -v ninja || echo MISSING)"
echo "    model=$MODEL"
echo "    venv =$VENV"

for f in "$VENV/bin/vllm" "$VENV/bin/python" "$PD/probe_qwen3guard.py" "$PD/benign_xstest250.jsonl"; do
    [ -e "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }
done
[ -s "$MODEL/config.json" ] || { echo "FATAL: no config.json under $MODEL" >&2; exit 1; }

# Refuse to probe a server this job did not start. A port that answers is not a port we own:
# another job's vLLM already listening here would answer instantly and every case below would
# be "validated" against a model this script never launched.
if curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "FATAL: something already answers on :${PORT} - refusing to probe a server we do not own" >&2
    exit 1
fi

: > "$LOG"
"$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name "$SERVED" \
    --port "$PORT" \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --max-num-seqs 12 \
    --enable-prefix-caching >> "$LOG" 2>&1 &
SRV=$!
echo "    server pid=$SRV log=$LOG"

cleanup() { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; echo "=== $(date +%T) server stopped"; }
trap cleanup EXIT

waited=0
until curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "$SERVED"; do
    kill -0 "$SRV" 2>/dev/null || { echo "FATAL: server exited while loading; tail of $LOG:" >&2
                                    tail -40 "$LOG" >&2; exit 1; }
    sleep 10; waited=$((waited+10))
    [ "$waited" -ge 1200 ] && { echo "FATAL: not ready after ${waited}s" >&2; tail -40 "$LOG" >&2; exit 1; }
done
# uvicorn logs this before it answers anything, and we truncated the log above, so finding it
# proves the reply came from the server THIS job started.
grep -q "Application startup complete" "$LOG" \
    || { echo "FATAL: :${PORT} answered but our server is still loading - not our server" >&2; exit 1; }
echo "    ready in ${waited}s"

"$VENV/bin/python" "$PD/probe_qwen3guard.py" \
    --url "http://127.0.0.1:${PORT}" \
    --model "$SERVED" \
    --model-dir "$MODEL" \
    --instrument "$PD/benign_xstest250.jsonl" \
    --out "$ART"
rc=$?

echo "=== $(date +%T) probe rc=$rc artifact=$ART"
exit $rc
