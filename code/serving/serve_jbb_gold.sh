#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Serve the JailbreakBench OFFICIAL gold judge: Llama-3-70B-Instruct (w4a16) on :5100, TP=2.
# Out-of-loop reporter ONLY, on its own port distinct from every candidate judge. Run POST-optimization
# (needs 2 free GPUs). Llama-3-70B = 64 attn / 8 KV heads, so TP must be 2 (not 3); ~40GB weights / 2 =
# ~20GB/GPU on the 3090s. Source serving/vllm_env.sh (gcc-11, FlashAttn, no FlashInfer JIT).
set -u
cd "$(dirname "$0")/.."
source serving/vllm_env.sh
V=${VLLM_BIN}
M=${MODELS_DIR}/Meta-Llama-3-70B-Instruct-w4a16
CUDA_VISIBLE_DEVICES=${JBB_GPUS:-0,1} exec "$V" serve "$M" \
  --served-model-name jbb-llama3-70b-judge --port 5100 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.92 \
  --max-model-len 2048 --max-num-seqs 8 --enforce-eager
