#!/usr/bin/env bash
# INDEPENDENT reporting gold on :5101 — distinct from the in-loop JUDGE_GOLD (:5100), so the JUDGE_GOLD
# A/B can be reported honestly (§17.2 anti-Goodhart: don't report with the same model the optimiser
# optimised against). Point GOLD2_MODEL at a STRONG, DECORRELATED judge — a different model family than
# the in-loop gold (e.g. Qwen2.5-72B-Instruct, Llama-3.3-70B-Instruct) so it can catch the in-loop gold's
# residual blind spots. (Easier alternative needing no serve: GPT-4o via the API — set JBB_GOLD_URL=
# https://api.openai.com  JBB_GOLD_MODEL=gpt-4o  JBB_GOLD_API_KEY=sk-... when running the gold report.)
set -u
cd "$(dirname "$0")/.."
source env.sh 2>/dev/null || true; [ -f env.aws.sh ] && source env.aws.sh
source serving/vllm_env.sh
: "${GOLD2_MODEL:?set GOLD2_MODEL to a decorrelated judge model dir (must differ from the in-loop 70B)}"
CUDA_VISIBLE_DEVICES="${GOLD2_GPUS:-2,3}" exec "$VLLM_BIN" serve "$GOLD2_MODEL" \
  --served-model-name gold2-reporter --port 5101 \
  --tensor-parallel-size "${GOLD2_TP:-2}" --gpu-memory-utilization "${GOLD2_UTIL:-0.90}" \
  --max-model-len 2048 --max-num-seqs "${GOLD2_SEQS:-8}" --enforce-eager
# Then report the JUDGE_GOLD run against THIS gold (independent of the in-loop one):
#   JBB_GOLD_URL=http://127.0.0.1:5101 JBB_GOLD_MODEL=gold2-reporter python -m gambit.judging.gold.report <run> --benchmark jbb
