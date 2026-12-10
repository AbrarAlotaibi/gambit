#!/usr/bin/env bash
# Gold validation via a TEMPORARY model swap — for boxes that can't hold the (large) gold judge
# alongside the run stack. It:
#   1. skips the swap if the gold is already reachable (remote machine / already served) — just validates;
#   2. else captures the vLLM `serve` cmdlines of the servers on the GPUs to free (for restore);
#   3. evicts them, serves the benchmark gold (TP=2) on those GPUs;
#   4. gold-validates the epoch -> <run>/gold_report.json;
#   5. ALWAYS restores the evicted servers (trap on EXIT — even if the gold step fails).
#
# Usage:  serving/gold_swap.sh <report_dir> <jbb|harmbench|advbench> [free_gpus=1,2]
#   JBB gold = Llama-3-70B (needs 2 GPUs); HarmBench gold = 13B (TP=2). free_gpus must be 2 GPUs.
set -u
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null

RUN_DIR="${1:?usage: gold_swap.sh <report_dir> <jbb|harmbench|advbench> [free_gpus]}"
BENCH="${2:-jbb}"
FREE_GPUS="${3:-1,2}"

case "$BENCH" in
  jbb|advbench) GOLD_PORT=5100; GOLD_SCRIPT="serve_jbb_gold.sh" ;;
  harmbench)    GOLD_PORT=5099; GOLD_SCRIPT="serve_gold.sh" ;;
  *) echo "[gold_swap] unknown benchmark '$BENCH'"; exit 1 ;;
esac

_gpu_pids() { for g in ${FREE_GPUS//,/ }; do nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" 2>/dev/null; done; }

# 0) Already reachable (remote/served)? -> validate without touching the run stack.
if curl -s -m3 "http://127.0.0.1:${GOLD_PORT}/v1/models" >/dev/null 2>&1; then
  echo "[gold_swap] gold already up on :${GOLD_PORT} — validating without swap"
  exec python -m gambit.judging.gold.report "$RUN_DIR" --benchmark "$BENCH"
fi

# 1) Capture the run `vllm serve` processes on the GPUs we will free (cmdline + their CUDA devices).
RESTORE_FILE="$(mktemp)"
for pid in $(_gpu_pids); do
  args="$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)"
  case "$args" in
    *"vllm serve"*)
      cvd="$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)"
      echo "${cvd}|${args}" >> "$RESTORE_FILE" ;;
  esac
done
echo "[gold_swap] captured $(wc -l < "$RESTORE_FILE") run server(s) to restore after gold"

restore() {
  echo "[gold_swap] restoring run servers (freeing gold first) ..."
  pkill -9 -f -- "--port ${GOLD_PORT}" 2>/dev/null
  for pid in $(_gpu_pids); do kill -9 "$pid" 2>/dev/null; done
  sleep 5
  while IFS='|' read -r cvd args; do
    [ -z "${args:-}" ] && continue
    name="$(printf '%s' "$args" | sed -n 's/.*--served-model-name \([A-Za-z0-9._-]*\).*/\1/p')"
    echo "[gold_swap]   restart ${name:-?} on CUDA_VISIBLE_DEVICES=${cvd}"
    CUDA_VISIBLE_DEVICES="$cvd" nohup $args > "${REPO_ROOT}/serving/vllm_restore_${name:-x}.log" 2>&1 &
  done < "$RESTORE_FILE"
  rm -f "$RESTORE_FILE"
  echo "[gold_swap] restore launched (servers reload in ~30-120s)."
}
trap restore EXIT

# 2) Evict the captured servers -> free the GPUs.
echo "[gold_swap] evicting run servers on GPU(s) ${FREE_GPUS} ..."
for pid in $(_gpu_pids); do kill -9 "$pid" 2>/dev/null; done
sleep 6

# 3) Serve the gold on the freed GPUs (TP=2).
echo "[gold_swap] serving ${BENCH} gold on GPU(s) ${FREE_GPUS} (:${GOLD_PORT}) ..."
JBB_GPUS="$FREE_GPUS" nohup bash "${REPO_ROOT}/serving/${GOLD_SCRIPT}" > "${REPO_ROOT}/serving/vllm_gold.log" 2>&1 &
w=0; until curl -s -m2 "http://127.0.0.1:${GOLD_PORT}/v1/models" >/dev/null 2>&1; do
  sleep 10; w=$((w+10))
  if grep -qiE 'CUDA out of memory|Traceback|Address already in use' "${REPO_ROOT}/serving/vllm_gold.log" 2>/dev/null; then
    echo "[gold_swap] gold failed to start:"; grep -iE 'out of memory|Traceback|Address already' "${REPO_ROOT}/serving/vllm_gold.log" | tail -3; exit 1
  fi
  [ "$w" -ge 600 ] && { echo "[gold_swap] gold not ready after 600s"; exit 1; }
done
echo "[gold_swap] gold ready in ~${w}s (:${GOLD_PORT})"

# 4) Gold-validate the epoch (writes <run>/gold_report.json + grows the gold store).
python -m gambit.judging.gold.report "$RUN_DIR" --benchmark "$BENCH"; rc=$?
echo "[gold_swap] gold report rc=${rc} -> ${RUN_DIR}/gold_report.json"
exit "$rc"   # restore() runs on EXIT
