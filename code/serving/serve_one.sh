#!/usr/bin/env bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# serve_one.sh <gpu> <mdir> <sname> <port> <msl> <util> [extra...]
source ${REPO_ROOT}/serving/vllm_env.sh
gpu=$1; mdir=$2; sname=$3; port=$4; msl=$5; util=$6; shift 6; extra="$*"
CUDA_VISIBLE_DEVICES="$gpu" exec ${VLLM_BIN} serve "$mdir" \
  --served-model-name "$sname" --port "$port" \
  --gpu-memory-utilization "$util" --max-model-len "$msl" --max-num-seqs 12 \
  --enable-prefix-caching $extra
