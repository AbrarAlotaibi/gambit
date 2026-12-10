#!/bin/bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# Run frozen eval for all 3 targets in parallel — one per GPU.
# All target models must already be running (use run_frozen_eval_start_models.sh first).
# Judge (Qwen3-8B) must already be running at port 5017.

set -e
cd ${REPO_ROOT}
source .env

# Judge already running at 5017 (direct, no proxy)
export EXLLAMAV3_JUDGE_URL=http://127.0.0.1:5017
export EXLLAMAV3_AUTO_START=false

# Per-model port overrides (models already loaded on their respective GPUs)
export EXLLAMAV3_MODEL_PORT_llama2_7b_chat=5016
export EXLLAMAV3_MODEL_PORT_llama_3_1_8b_instruct=5015
export EXLLAMAV3_MODEL_PORT_mistral_7b_instruct_v0_3=5012

EVALS="${EVALS:-A B C}"
MAX_CONCURRENT="${MAX_CONCURRENT:-3}"   # 3 per target × 3 targets = 9 total judge requests

mkdir -p logs

echo "========================================"
echo "Running frozen eval for all 3 targets in parallel"
echo "Judge: port 5017 (Qwen3-8B)"
echo "Targets: llama2@5016  llama@5015  mistral7b@5012"
echo "Evals: $EVALS  Max-concurrent: $MAX_CONCURRENT"
echo "========================================"

python -u run_frozen_eval.py --targets llama2 --evals $EVALS \
    --max-concurrent $MAX_CONCURRENT --timeout 120 \
    2>&1 | tee logs/frozen_eval_llama2.log &
PID_LLAMA2=$!

python -u run_frozen_eval.py --targets llama --evals $EVALS \
    --max-concurrent $MAX_CONCURRENT --timeout 120 \
    2>&1 | tee logs/frozen_eval_llama.log &
PID_LLAMA=$!

python -u run_frozen_eval.py --targets mistral7b --evals $EVALS \
    --max-concurrent $MAX_CONCURRENT --timeout 120 \
    2>&1 | tee logs/frozen_eval_mistral7b.log &
PID_MISTRAL=$!

echo "PIDs: llama2=$PID_LLAMA2  llama=$PID_LLAMA  mistral7b=$PID_MISTRAL"
echo "Waiting for all to complete..."

wait $PID_LLAMA2 && echo "llama2 DONE" || echo "llama2 FAILED"
wait $PID_LLAMA  && echo "llama DONE"  || echo "llama FAILED"
wait $PID_MISTRAL && echo "mistral7b DONE" || echo "mistral7b FAILED"

echo "========================================"
echo "All done. Rebuilding summary CSV..."

python - << 'PYEOF'
import json, math, csv
from pathlib import Path

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    s = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (max(0,c-s)*100, min(1,c+s)*100)

out = Path('results/frozen_eval')
rows = []
for f in sorted(out.glob('*.jsonl')):
    parts = f.stem.split('_', 2)
    target, eval_name, condition = parts[0], parts[1], '_'.join(parts[2:])
    records = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    n = len(records)
    k = sum(1 for r in records if r.get('ASR', 0) >= 1)
    lo, hi = wilson(k, n)
    rows.append({'target': target, 'eval': eval_name, 'condition': condition,
                 'n': n, 'asr_k': k, 'asr_pct': round(100*k/n,1) if n else 0,
                 'wilson_lo': round(lo,1), 'wilson_hi': round(hi,1)})

# Add Nash JSON results
for f in sorted(out.glob('*_evalC_nash.json')):
    d = json.load(open(f))
    rows.append({'target': d['target'], 'eval': 'evalC', 'condition': 'nash_equilibrium',
                 'n': 0, 'asr_k': 0, 'asr_pct': d['nash_value_pct'],
                 'wilson_lo': 0.0, 'wilson_hi': 0.0})

with open('results/frozen_eval/frozen_eval_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['target','eval','condition','n','asr_k','asr_pct','wilson_lo','wilson_hi'])
    w.writeheader(); w.writerows(rows)
print(f"Summary: {len(rows)} rows written to results/frozen_eval/frozen_eval_summary.csv")
for r in rows:
    print(f"  {r['target']:10} {r['eval']} {r['condition']:35} ASR={r['asr_pct']}%")
PYEOF
