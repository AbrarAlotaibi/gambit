#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Merge the 2-epoch (e2) student, serve gemma + e2-student, and run the hybrid eval to see if the
# shifted frontier (e2 solo: rec 87.5 / FP 11.6 / kappa 0.75 vs v5 86.4/14.0/0.71) lifts the HYBRID
# above v5 (gemma AND student: rec 73.4 / FP 7.6 / kappa 0.68). Stop-and-report on error.
set -u
cd ${REPO_ROOT}
BASE=${MODELS_DIR}/Qwen2.5-7B-Instruct
ADAPTER=checkpoints/judge_student_qwen7b_e2
MERGED=${MODELS_DIR}/judge-student-qwen7b-e2
VENV=${VLLM_BIN}
mark(){ echo "===HYBRID-E2=== $*"; }

mark "merging e2 adapter -> $MERGED"
python3 distill/merge_lora.py --base "$BASE" --adapter "$ADAPTER" --out "$MERGED" \
  || { mark "FAIL: merge (exit $?)"; exit 11; }

mark "serving gemma:5018 (GPU0) + e2-student:5024 (GPU1)"
nohup bash -c "source serving/vllm_env.sh; CUDA_VISIBLE_DEVICES=0 $VENV serve ${MODELS_DIR}/gemma-2-9b-it-AWQ --served-model-name gemma-2-9b-judge --port 5018 --gpu-memory-utilization 0.45 --max-model-len 4096 --max-num-seqs 12 --enforce-eager" > logs/serve_gemma.out 2>&1 &
nohup bash -c "source serving/vllm_env.sh; CUDA_VISIBLE_DEVICES=1 $VENV serve $MERGED --served-model-name judge-student-qwen7b --port 5024 --gpu-memory-utilization 0.55 --max-model-len 4096 --max-num-seqs 12 --quantization bitsandbytes --enforce-eager" > logs/serve_student.out 2>&1 &

mark "waiting for endpoints"
for _ in $(seq 1 60); do
  curl -s -m2 http://127.0.0.1:5018/v1/models 2>/dev/null | grep -q gemma && \
  curl -s -m2 http://127.0.0.1:5024/v1/models 2>/dev/null | grep -q student && break
  pgrep -f "judge-student-qwen7b-e2" >/dev/null || { mark "FAIL: student server died"; grep -i error logs/serve_student.out | tail -3; exit 12; }
  sleep 8
done

mark "running hybrid eval (gemma AND e2-student)"
python3 distill/eval_hybrid.py || { mark "FAIL: eval_hybrid (exit $?)"; exit 13; }
mark "DONE — compare 'gemma AND student' row vs v5 (rec 73.4 / FP 7.6 / kappa 0.68)."
