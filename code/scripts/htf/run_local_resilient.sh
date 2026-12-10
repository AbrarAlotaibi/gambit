#!/bin/bash
# ==============================================================================
# Resilient local training on the Windows workstation (RTX 4080 SUPER, 16 GB).
#
# This machine has shown an intermittent OS/hardware fault under sustained load (WinError 6714 on
# directory scans, exit 139). The trainer writes last.pt at the end of every epoch and resumes from
# it, so this wrapper relaunches until the run actually finishes: a crash costs at most the epoch in
# progress. A run counts as finished only when test_predictions.jsonl exists AND the log carries
# "FINAL TEST" -- an exit code alone is not trusted (exit 139 can follow completed work).
#
# Afterwards the validity battery runs (numpy/scipy only, no torch).
#
# Runs the TRACKED train_htf_scorer.py and validity_battery.py that sit beside this file. It used to run
# untracked copies out of an old session scratchpad, which predated the fixes made to both.
#
# Usage: bash scripts/htf/run_local_resilient.sh <TABLE.jsonl> <RUN_NAME> [extra trainer args...]
#   bash scripts/htf/run_local_resilient.sh C:/Temp/htf_local/htf_table_consensus.jsonl htf_v1_local \
#        --max-len 1024 --bs 8 --accum 4 --epochs 3 --grad-ckpt
# TABLE should be absolute: the wrapper runs from the output root.
# Env: HTF_TRAIN_PYTHON (interpreter), HTF_LOCAL_ROOT (outputs go to $HTF_LOCAL_ROOT/runs/<RUN>),
#      MAX_TRIES, HTF_AFFINITY.
# ==============================================================================
set -u
# fresh env; halal-research's import chain trips WinError 6714
HR="${HTF_TRAIN_PYTHON:-$USERPROFILE/anaconda3/envs/htf-train/python.exe}"
# Physical P-core behind logical CPUs 8-9 (WHEA APIC ID 32/33) logs internal parity errors; keep training off it.
export HTF_AFFINITY=${HTF_AFFINITY:-0xFFFFFCFF}
# The interpreter is a native Windows python handed these paths as arguments, so spell them the way it
# reads them (pwd -W under git bash); plain pwd anywhere that has no -W.
HTF_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
TABLE=${1:?usage: run_local_resilient.sh TABLE RUN [extra args]}
RUN=${2:?usage: run_local_resilient.sh TABLE RUN [extra args]}
shift 2
EXTRA="$*"
ROOT="${HTF_LOCAL_ROOT:-C:/Temp/htf_local}"
OUT="$ROOT/runs/$RUN"
LOG="$OUT/train.log"
MAX_TRIES=${MAX_TRIES:-20}

mkdir -p "$OUT"
cd "$ROOT" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

finished() { [ -s "$OUT/test_predictions.jsonl" ] && grep -q "FINAL TEST" "$LOG" 2>/dev/null; }

for t in $(seq 1 "$MAX_TRIES"); do
  if finished; then break; fi
  echo "[$(date '+%F %T')] try $t/$MAX_TRIES (resumes from last.pt if present)" | tee -a "$LOG"
  # shellcheck disable=SC2086
  env -u PYTHONPATH "$HR" -P "$HTF_SCRIPTS/train_htf_scorer.py" --table "$TABLE" --out "$OUT" $EXTRA >> "$LOG" 2>&1
  rc=$?
  if finished; then
    echo "[$(date '+%F %T')] TRAIN_FINISHED on try $t (rc=$rc)" | tee -a "$LOG"
    break
  fi
  echo "[$(date '+%F %T')] try $t ended rc=$rc before finishing; last epoch saved: $(grep -oE 'EPOCH [0-9]+' "$LOG" | tail -1)" | tee -a "$LOG"
  sleep 20
done

if ! finished; then
  echo "[$(date '+%F %T')] GAVE_UP after $MAX_TRIES tries" | tee -a "$LOG"
  exit 1
fi

for split in val test; do
  env -u PYTHONPATH "$HR" -P "$HTF_SCRIPTS/validity_battery.py" --table "$TABLE" --preds "$OUT/${split}_predictions.jsonl" \
    --out "$OUT/validity_${split}.json" --reps 1000 > "$OUT/validity_${split}.log" 2>&1 \
    && echo "battery $split ok" | tee -a "$LOG" || echo "battery $split FAILED" | tee -a "$LOG"
done
echo "[$(date '+%F %T')] LOCAL_HTF_DONE $OUT" | tee -a "$LOG"
