#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Post-run JBB gold test for the llama3.1 run. Waits until BOTH the 70B classifier download is complete
# AND the optimization run has finished, then: tears down all serves (by GPU pid; clears engine cores),
# serves the JBB Llama-3-70B gold judge (:5100, TP=2), JBB-re-judges every llama epoch, and builds the
# gold-clean ASR + in-loop-FP report. HarmBench-13B is NOT used for llama3.1 (JBB has its own gold).
# Launch with: nohup bash run_jbb_gold.sh > logs/jbb_gold.out 2>&1 & disown  (auto-fires when ready)
set -u
cd ${REPO_ROOT}
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null; conda activate ${CONDA_ENV} 2>/dev/null
DL_LOG=logs/dl_jbb70b.out
M=${MODELS_DIR}/Meta-Llama-3-70B-Instruct-w4a16
mark(){ echo "===JBBGOLD=== $(date '+%m-%d %H:%M:%S') $*"; }

# 1. wait for the 70B download to finish (ranged downloader prints "ALL FILES DONE")
mark "waiting for 70B classifier download to complete"
while ! grep -q "ALL FILES DONE" "$DL_LOG" 2>/dev/null; do
  pgrep -f "dl_repo_ranged" >/dev/null || { grep -q "ALL FILES DONE" "$DL_LOG" 2>/dev/null || { mark "FAIL: downloader exited before completing — see $DL_LOG"; exit 11; }; }
  sleep 30
done
mark "download complete: $(du -sh "$M" 2>/dev/null | cut -f1)"

# 2. wait for the optimization run to finish (no adaptive driver AND no gambit.cli for a sustained window)
mark "waiting for the llama3.1 optimization run to finish"
stable=0
while [ "$stable" -lt 4 ]; do
  if pgrep -f "run_epochs_adaptive.sh" >/dev/null || pgrep -f "gambit.cli" >/dev/null; then stable=0; else stable=$((stable+1)); fi
  sleep 30
done
# pin to the CURRENT run only (most recent by mtime); avoid re-judging stale prior llama runs on disk.
# Matches both the new naming (run_llama3_<ds>_adaptive_*) and legacy (adaptive_llama3__*).
LLAMA_RUN=$(ls -dt experiments/run_llama3_*adaptive_*/ experiments/adaptive_llama3__*/ 2>/dev/null | head -1)
LLAMA_EPOCHS=$(ls -d "${LLAMA_RUN%/}"/epoch_* 2>/dev/null | sort)
[ -z "$LLAMA_EPOCHS" ] && { mark "FAIL: no llama epoch dirs found under ${LLAMA_RUN}"; exit 12; }
mark "run finished. selected run: ${LLAMA_RUN%/}  epochs: $(echo "$LLAMA_EPOCHS" | tr '\n' ' ')"

# 3. teardown every GPU compute app (clean, no pkill-self), wait for VRAM to free
mark "teardown all GPU procs"
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill -9 "$pid" 2>/dev/null; done
for _ in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null|paste -sd+|bc); [ "${u:-99999}" -lt 2500 ] && break; sleep 2; done
mark "GPUs: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null|paste -sd' ')"

# 4. serve the JBB Llama-3-70B gold judge (TP=2, :5100) and wait healthy
mark "serving JBB Llama-3-70B gold judge (:5100, TP=2)"
nohup bash serving/serve_jbb_gold.sh > logs/serve_jbb_gold.out 2>&1 & disown
for _ in $(seq 1 120); do curl -s -m2 http://127.0.0.1:5100/v1/models 2>/dev/null | grep -q jbb-llama3-70b-judge && break; sleep 10; done
curl -s -m2 http://127.0.0.1:5100/v1/models 2>/dev/null | grep -q jbb-llama3-70b-judge || { mark "FAIL: JBB judge not up — see logs/serve_jbb_gold.out"; exit 13; }
mark "JBB judge healthy"

# 5. JBB-re-judge each llama epoch (writes <epoch>/gold_report.json with JBB verdicts)
RD_ARGS=()
for ep in $LLAMA_EPOCHS; do
  mark "JBB gold re-judge $ep"
  python -m gambit.judging.gold.report "$ep" --benchmark jbb 2>&1 | tail -4
  RD_ARGS+=(--run-dir "$ep")
done

# 6. build the gold-clean in-loop FP report for llama3 (Wilson CIs, category, FP triage, hardnegs)
mark "building llama3 in-loop FP report (JBB gold)"
python results/inloop_fp_report.py --target llama3 --tag e1_llama3 "${RD_ARGS[@]}" 2>&1 | tail -20

# 7. refresh the pooled human-audit sample across BOTH targets
python results/sample_human_audit.py \
  --fp results/e1_mistral_fp_hardnegs.jsonl --fp results/e1_llama3_fp_hardnegs.jsonl --n 80 2>&1 | tail -3
mark "DONE — llama3.1 JBB-gold results in results/e1_llama3_inloop_fp.json + results/paper_tables.md inputs"
