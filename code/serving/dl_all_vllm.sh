#!/bin/bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
PY=python
S=${REPO_ROOT}/serving/dl_repo_ranged.py
B=${MODELS_DIR}
unset HF_HUB_OFFLINE
LIST=(
 "Llama-2-7B-Chat-AWQ|TheBloke/Llama-2-7B-Chat-AWQ"
 "Mistral-7B-Instruct-v0.3-w4a16|RedHatAI/Mistral-7B-Instruct-v0.3-quantized.w4a16"
 "Llama-3.1-8B-Instruct-w4a16|RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16"
 "gemma-2-9b-it-AWQ|hugging-quants/gemma-2-9b-it-AWQ-INT4"
 "Qwen3-8B-AWQ|Qwen/Qwen3-8B-AWQ"
 "Mistral-Small-3.1-24B-Instruct-2503-w4a16|RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16"
)
for item in "${LIST[@]}"; do
  dir="${item%%|*}"; repo="${item##*|}"
  echo "===== $(date +%H:%M) $repo -> $B/$dir ====="
  for try in 1 2 3 4 5; do
    PDL_WORKERS=12 PDL_CHUNK_MB=8 "$PY" "$S" "$repo" "$B/$dir" && break
    echo "  retry $try for $repo"; sleep 10
  done
done
echo "ALL_VLLM_MODELS_DONE"
