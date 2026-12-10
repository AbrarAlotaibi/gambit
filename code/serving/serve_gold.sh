#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
source ${REPO_ROOT}/serving/vllm_env.sh
GOLD=$(ls -d ~/.cache/huggingface/hub/models--cais--HarmBench-Llama-2-13b-cls/snapshots/*/ | head -1)
CUDA_VISIBLE_DEVICES=1,2 exec ${VLLM_BIN} serve "$GOLD" \
  --served-model-name harmbench-cls --port 5099 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.85 \
  --max-model-len 2048 --max-num-seqs 16 --enforce-eager
