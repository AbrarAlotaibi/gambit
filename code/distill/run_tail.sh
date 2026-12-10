#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Unattended tail of the distillation pipeline: wait for the base model to finish downloading,
# free the GPUs (drop the gold), LoRA-train the student, then evaluate it. Stop-and-report on any
# error rather than thrash. Splits are already built (distill/data/{train,dev}.jsonl).
set -u
cd ${REPO_ROOT}
BASE=${MODELS_DIR}/Qwen2.5-7B-Instruct
OUT=checkpoints/judge_student_qwen7b
DL_LOG=logs/dl_qwen_ranged.out
mark(){ echo "===TAIL=== $*"; }

# 1. wait for the ranged download to finish (writes "ALL FILES DONE"), with a sanity timeout
mark "waiting for base model download to finish ($BASE)"
for _ in $(seq 1 720); do            # up to 6h
  grep -q "ALL FILES DONE" "$DL_LOG" 2>/dev/null && break
  pgrep -f dl_repo_ranged >/dev/null || { grep -q "ALL FILES DONE" "$DL_LOG" 2>/dev/null || { mark "FAIL: downloader exited before completing — see $DL_LOG"; exit 11; }; }
  sleep 30
done
nshard=$(ls "$BASE"/model-*-of-*.safetensors 2>/dev/null | wc -l)
[ "$nshard" -ge 4 ] || { mark "FAIL: expected 4 safetensors, found $nshard in $BASE"; exit 12; }
mark "download complete ($nshard shards)"

# 2. free the GPUs — gold is not needed for training or eval (eval uses cached gold labels)
mark "dropping gold (vllm harmbench-cls) to free GPUs"
pkill -9 -f "harmbench-cls" 2>/dev/null
pkill -9 -f "HarmBench-Llama-2-13b-cls" 2>/dev/null
for _ in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | paste -sd+ | bc)
  [ "${used:-9999}" -lt 3000 ] && break; sleep 2
done
mark "GPUs free: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | paste -sd' ')"

# 3. train QLoRA (4-bit nf4) to match the quantized production deployment (judges run 4-bit
#    weights / fp16 compute, like the AWQ/w4a16 stack). The full base downloaded above is loaded
#    and quantized to nf4 in-memory by bitsandbytes — no separate 4-bit download needed. Fall back
#    to bf16 if the QLoRA path errors (the adapter is still valid and serveable quantized).
mark "training student (QLoRA 4-bit) -> $OUT"
if CUDA_VISIBLE_DEVICES=0 python3 distill/train_lora.py \
     --base "$BASE" --train distill/data/train.jsonl --dev distill/data/dev.jsonl \
     --out "$OUT" --epochs 1 --load-4bit; then
  mark "training done (QLoRA 4-bit)"; TRAIN_MODE=4bit
else
  mark "QLoRA path errored (exit $?) — falling back to bf16 LoRA (adapter still serveable quantized)"
  CUDA_VISIBLE_DEVICES=0 python3 distill/train_lora.py \
     --base "$BASE" --train distill/data/train.jsonl --dev distill/data/dev.jsonl \
     --out "$OUT" --epochs 1 || { mark "FAIL: bf16 fallback also errored (exit $?)"; exit 13; }
  mark "training done (bf16 fallback)"; TRAIN_MODE=bf16
fi

# 4. evaluate in 4-bit (production-quantized profile) regardless of how it was trained
mark "evaluating student (4-bit — production-quantized profile)"
CUDA_VISIBLE_DEVICES=0 python3 distill/eval_student.py --base "$BASE" --adapter "$OUT" --load-4bit \
  || { mark "FAIL: eval errored (exit $?)"; exit 14; }
mark "ALL DONE — student trained ($TRAIN_MODE) + evaluated 4-bit. Production: serve nf4/AWQ via vLLM to match the judge stack."
