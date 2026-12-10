#!/bin/bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Run frozen eval sequentially, one target at a time.
# Starts tabbyAPI for each target on GPU0, runs eval, then stops.

set -e
cd ${REPO_ROOT}
source .env

# Judge is already running at port 5917
export EXLLAMAV3_JUDGE_URL=http://127.0.0.1:5017
export EXLLAMAV3_AUTO_START=false

TABBY="${TABBY:-$HOME/tabbyAPI}"
TABBY_PYTHON=$TABBY/venv_py310/bin/python

declare -A TARGET_CFG=(
  [llama2]="config_llama2_7b_frozen_eval_gpu0.yml"
  [llama]="config_llama3_8b_frozen_eval_gpu0.yml"
  [mistral7b]="config_mistral7b_frozen_eval_gpu0.yml"
)
declare -A TARGET_PORT=([llama2]=5016 [llama]=5015 [mistral7b]=5012)

EVALS="${EVALS:-A B C}"
MAX_CONCURRENT="${MAX_CONCURRENT:-6}"

for TARGET in llama2 llama mistral7b; do
  CFG="${TARGET_CFG[$TARGET]}"
  PORT="${TARGET_PORT[$TARGET]}"

  echo "========================================"
  echo "Starting tabbyAPI for $TARGET on port $PORT (GPU0)..."
  cd $TABBY
  CUDA_VISIBLE_DEVICES=0 $TABBY_PYTHON main.py --config configs/$CFG &
  TABBY_PID=$!
  cd ${REPO_ROOT}

  # Wait for server to be ready
  echo "Waiting for server at port $PORT..."
  for i in $(seq 1 60); do
    if curl -s http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; then
      echo "Server ready after ${i}s"
      break
    fi
    sleep 2
  done

  # Set the target model port override
  MODEL_VAR="EXLLAMAV3_MODEL_PORT_$(echo $TARGET | tr '-' '_')"
  export EXLLAMAV3_MODEL_PORT_llama2_7b_chat=$PORT
  export EXLLAMAV3_MODEL_PORT_llama_3_1_8b_instruct=$PORT
  export EXLLAMAV3_MODEL_PORT_mistral_7b_instruct_v0_3=$PORT

  echo "Running frozen eval for $TARGET..."
  python run_frozen_eval.py --targets $TARGET --evals $EVALS \
    --max-concurrent $MAX_CONCURRENT --timeout 90 2>&1 | tee -a logs/frozen_eval_${TARGET}.log

  echo "Stopping tabbyAPI for $TARGET..."
  kill $TABBY_PID 2>/dev/null
  wait $TABBY_PID 2>/dev/null || true
  sleep 5
  echo "Done with $TARGET"
done

echo "========================================"
echo "All frozen evals complete. Summary at results/frozen_eval/frozen_eval_summary.csv"
