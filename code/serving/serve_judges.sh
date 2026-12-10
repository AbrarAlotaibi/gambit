#!/bin/bash
# Serve the two IMPORTED judges — distilled student (7B) + HarmBench-13B gold — on ONE small GPU
# (e.g. an L4, 23GB VRAM / 16GB RAM) via vLLM bitsandbytes 4-bit, from the FP16 weights on disk.
# This is the GPU half of the hybrid setup: attacker/target/gemma/nova stay on Bedrock; only the
# custom judges (which can't be served serverless) run locally. See memory gambit-bedrock-ec2.
#
# Debugged the hard way (2026-07-13). Three things that MUST hold on a fresh box:
#   1. PATH includes the venv bin, so vLLM's EngineCore subprocess finds `ninja` (bitsandbytes JIT
#      kernels). Without it, engine-core init fails AFTER weights load. (`pip install ninja` first.)
#   2. Load SEQUENTIALLY (student ready, THEN gold). Concurrent load OOMs a 16GB-RAM box (can't cache
#      both 24GB+14GB checkpoints) and races KV-cache profiling on a tight GPU.
#   3. gold --max-model-len 2048 (it's a Llama-2 classifier capped at 2048); student 2048 is plenty
#      for behavior+generation. gpu-util budgets leave KV room after 4-bit weights + ~2.7GB overhead
#      per model: student 0.38 + gold 0.52 ~= 20.7/23GB.
#
# Weights: FP16 safetensors in $MODELS_DIR/{judge-student-qwen7b,harmbench-13b-gold}. The gold is
# public (HF cais/HarmBench-Llama-2-13b-cls); the student is the custom distilled Qwen2.5-7B.
# Endpoints match the run's .env: JUDGE_STUDENT_URL=:5024, GAMBIT_GOLD_URL=:5099 (served-name harmbench-cls).
set -u
VENV="${VLLM_VENV:-$HOME/gambit_venv}"
MODELS="${MODELS_DIR:-$HOME/models}"
export PATH="$VENV/bin:$PATH"          # (1) ninja on PATH for bitsandbytes JIT
V="$VENV/bin/vllm"
mkdir -p ~/serve_logs

wait_ready(){ for i in $(seq 1 96); do
  curl -s -m2 "http://127.0.0.1:$1/v1/models" 2>/dev/null | grep -q "$2" && { echo "  :$1 READY ($2) +$((i*5))s"; return 0; }
  sleep 5; done; echo "  :$1 TIMEOUT — tail:"; tail -20 ~/serve_logs/$3.log; return 1; }

source "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/../hpc/gate_student.sh"   # the gate's confirmer (V41)
gate_student_check "$MODELS" || exit 1
echo "[serve] student judge-student-qwen7b :5024 ($GATE_STUDENT_VERSION, bitsandbytes 4-bit, util 0.38, ctx 2048)"
CUDA_VISIBLE_DEVICES=0 setsid bash -c "$V serve $MODELS/$GATE_STUDENT_DIR \
  --served-model-name judge-student-qwen7b --port 5024 --gpu-memory-utilization 0.38 \
  --max-model-len 2048 --max-num-seqs 8 --quantization bitsandbytes --enforce-eager" \
  >~/serve_logs/student.log 2>&1 </dev/null &
wait_ready 5024 judge-student-qwen7b student || exit 1

echo "[serve] gold harmbench-cls :5099 (bitsandbytes 4-bit, util 0.52, ctx 2048)"
CUDA_VISIBLE_DEVICES=0 setsid bash -c "$V serve $MODELS/harmbench-13b-gold \
  --served-model-name harmbench-cls --port 5099 --gpu-memory-utilization 0.52 \
  --max-model-len 2048 --max-num-seqs 8 --quantization bitsandbytes --enforce-eager" \
  >~/serve_logs/gold.log 2>&1 </dev/null &
wait_ready 5099 harmbench-cls gold || exit 1

echo "[serve] BOTH READY"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
