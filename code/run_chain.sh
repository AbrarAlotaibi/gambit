#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Chain two target experiments on the dp2 layout (2 attacker DP replicas + gemma judge stay up;
# only the GPU0 target swaps between runs). Runs mistral7b (resume) then llama3.1 (fresh), each
# with 2 tasks at a time (feeds both attacker replicas -> ~1.9x). qwen3 confirmer is OFF (dp2).
# Assumes the shared servers (gemma 5018, attacker 5044, and the mistral7b target 5012) are up.
set -u
cd ${REPO_ROOT}
SERVE=${REPO_ROOT}/serving/serve_all.sh
log(){ echo "[CHAIN $(date '+%m-%d %H:%M:%S')] $*"; }
kill_port(){ local pid; pid=$(ss -ltnp 2>/dev/null | grep ":$1 " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2); [ -n "$pid" ] && kill "$pid" 2>/dev/null; }
wait_port(){ local t=0; until curl -s -m2 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1; do sleep 5; t=$((t+5)); [ "$t" -ge 600 ] && { log "port $1 not ready"; return 1; }; done; }

export SERVE_BACKEND=vllm
export PARALLEL_TASKS="${PARALLEL_TASKS:-2}"

# ── Target 1: mistral7b (RESUME the in-progress run) ──
log "===== mistral7b (resume, ${PARALLEL_TASKS} tasks/at-a-time) ====="
./run_epochs_adaptive.sh \
  --resume-root experiments/adaptive_mistral7b__20260606_141916 \
  --target mistral7b --dataset harmbench --max-epochs 3
log "===== mistral7b DONE ====="

# ── Swap GPU0 target: mistral7b(5012) -> llama3.1(5015) ──
log "swapping target mistral7b -> llama3.1"
kill_port 5012; sleep 6
bash "$SERVE" dp2-target llama3 || { log "llama3 target launch failed"; exit 1; }
wait_port 5015 || exit 1
log "llama3.1 target ready on 5015"

# ── Target 2: llama3.1 (FRESH run) ──
log "===== llama3 (fresh, ${PARALLEL_TASKS} tasks/at-a-time) ====="
./run_epochs_adaptive.sh \
  --target llama3 --dataset harmbench --max-epochs 3
log "===== llama3 DONE — CHAIN COMPLETE ====="
