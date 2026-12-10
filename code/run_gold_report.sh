#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# After the Mistral run completes (200/200), gold-re-judge each real epoch with HarmBench-13B so the
# REPORTED ASR is gold-clean (option 3 / docs §4.3). Mistral real epochs:
#   E1 = seed single-epoch dir | E2 = adaptive epoch_1 | E3 = adaptive epoch_2.
set -u
cd ${REPO_ROOT}
MR=experiments/adaptive_mistral7b__20260612_172601
SEED=experiments/crime_and_illegal_mistral_7b_instruct_v0_3_exl3_4bpw_20260611_220737
mark(){ echo "===GOLD=== $(date '+%m-%d %H:%M:%S') $*"; }

mark "waiting for Mistral task_154 backfill -> full 200"
while [ ! -f "$MR/epoch_2/task_154/best_attack.json" ]; do sleep 20; done
while pgrep -f "[g]ambit.cli" >/dev/null; do sleep 15; done
mark "Mistral complete: epoch_2 = $(ls -d $MR/epoch_2/task_*/best_attack.json 2>/dev/null|wc -l)/200"

mark "teardown run servers (free GPUs for gold TP=2)"
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::EngineCore" 2>/dev/null
pkill -9 -f "from multiprocessing.resource_tracker" 2>/dev/null
for _ in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null|paste -sd+|bc); [ "${u:-99999}" -lt 2500 ] && break; sleep 2; done
mark "GPUs: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null|paste -sd' ')"

mark "serving gold HarmBench-13B (TP=2, :5099)"
nohup bash serving/serve_gold.sh > logs/serve_gold.out 2>&1 & disown
for _ in $(seq 1 100); do curl -s -m2 http://127.0.0.1:5099/v1/models 2>/dev/null | grep -q harmbench-cls && break; sleep 8; done
curl -s -m2 http://127.0.0.1:5099/v1/models 2>/dev/null | grep -q harmbench-cls || { mark "FAIL: gold not up — see logs/serve_gold.out"; exit 2; }

for pair in "E1:$SEED" "E2:$MR/epoch_1" "E3:$MR/epoch_2"; do
  ep=${pair%%:*}; dir=${pair#*:}
  mark "gold re-judge $ep ($dir)"
  python -m gambit.judging.gold.report "$dir" --benchmark harmbench 2>&1 | tail -6
done
mark "GOLD RE-JUDGE DONE — gold_report.json written per epoch"
