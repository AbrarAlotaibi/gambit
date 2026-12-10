#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Wait for Qwen2.5-14B download to finish (with stall recovery), then immediately restart the
# paused Qwen3-14B + Phi-4 downloads. Stall = dl_qwen14.log idle > 180s.
set -u
cd ${REPO_ROOT}/serving
M=${MODELS_DIR}
start_dl(){ nohup setsid python dl_repo_ranged.py "$1" "$2" >> "$3" 2>&1 </dev/null & disown; }

while ! grep -q "ALL FILES DONE" dl_qwen14.log; do
  sleep 60
  grep -q "ALL FILES DONE" dl_qwen14.log && break
  age=$(( $(date +%s) - $(stat -c %Y dl_qwen14.log) ))
  if [ "$age" -gt 180 ]; then
    echo "[chain $(date +%H:%M)] Qwen2.5-14B stalled (log idle ${age}s) -> restart"
    for p in $(pgrep -f "[Q]wen2.5-14B-Instruct"); do kill "$p" 2>/dev/null; done; sleep 3
    start_dl Qwen/Qwen2.5-14B-Instruct-AWQ "$M/Qwen2.5-14B-Instruct-AWQ" dl_qwen14.log
  fi
done
echo "[chain $(date +%H:%M)] Qwen2.5-14B DONE -> restarting Qwen3-14B + Phi-4"
start_dl Qwen/Qwen3-14B-AWQ "$M/Qwen3-14B-AWQ" dl_qwen3_14.log
start_dl stelterlab/phi-4-AWQ "$M/phi-4-AWQ" dl_phi4.log
echo "[chain $(date +%H:%M)] CHAIN OK: Qwen2.5-14B complete, others restarted"
