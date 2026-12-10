#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Follow-up experiment: 2-epoch retrain to try to shift the recall/FP frontier out (the only lever
# left after the threshold sweep showed +0 is optimal on the current frontier). Trains a NEW adapter
# (does not touch the shipped v5 adapter), evals it solo. Runs on GPU2; gemma:5018/student:5024 stay
# up on GPU0/1. Stop-and-report on error.
set -u
cd ${REPO_ROOT}
BASE=${MODELS_DIR}/Qwen2.5-7B-Instruct
OUT=checkpoints/judge_student_qwen7b_e2
mark(){ echo "===RETRAIN=== $*"; }

mark "training 2-epoch QLoRA 4-bit student -> $OUT (GPU2)"
CUDA_VISIBLE_DEVICES=2 python3 distill/train_lora.py \
  --base "$BASE" --train distill/data/train.jsonl --dev distill/data/dev.jsonl \
  --out "$OUT" --epochs 2 --load-4bit || { mark "FAIL: training errored (exit $?)"; exit 13; }
mark "training done; evaluating (4-bit)"

CUDA_VISIBLE_DEVICES=2 python3 distill/eval_student.py --base "$BASE" --adapter "$OUT" --load-4bit \
  || { mark "FAIL: eval errored (exit $?)"; exit 14; }
mark "DONE — compare static recall/FP/kappa vs the v5 epoch-1 student (FP 14% / rec 86% / kappa 0.71)."
mark "If recall up at FP<=v5 (frontier shifted): merge_lora --adapter $OUT and re-run eval_hybrid."
