#!/bin/bash
_D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"; source "$_D/env.sh" 2>/dev/null || source "$_D/../env.sh" 2>/dev/null
# ==============================================================================
# Adaptive multi-epoch co-evolution driver.
# ==============================================================================
# Runs run_multiturn_experiment.sh once per epoch (servers come up on epoch 1 and
# are reused; the global knowledge/ dir carries the attacker/defender memory across
# epochs -- that IS the co-evolution). After each epoch e >= --min-epochs it calls
# scripts/epoch_stop_check.py on the e-1 -> e transition and STOPS when the
# co-evolution has converged (or at --max-epochs). Replaces the old fixed 3-epoch
# count with a data-driven stop.
#
# Stopping signals (see scripts/epoch_stop_check.py): S1 archive Nash value settled
# (|dv*|<=0.05), S2 strategy-mix settled (JSD<=0.1 bits, with a mixed->pure
# settle-exception), S3 per-task success membership settled (>=0.95). STOP iff
# S1 & S3 & (S2 or settle).
#
# Usage:
#   ./run_epochs_adaptive.sh --target mistral7b
#   ./run_epochs_adaptive.sh --target mistral7b --max-epochs 5 --min-epochs 2
#   ./run_epochs_adaptive.sh --target mistral7b --require-asr-plateau --max-tasks 50
# Any flag not consumed here is forwarded verbatim to run_multiturn_experiment.sh.
# ==============================================================================
set -euo pipefail

GAMBIT_DIR="${REPO_ROOT}"

# WHICH DEFENDER BANK TO SNAPSHOT. With the Goodhart guard on, the runtime serves the TRUSTED
# profile (DefensePromptManager.load -> load_defender_profile(..., trusted=True)), so
# knowledge/defender is never written during the run and snapshotting it captures a stale
# committed file instead of the live defense. On E8a that made all five epoch snapshots
# byte-identical at 3992 bytes -- epoch 0 included -- while the prompts actually served were
# 281 / 3873 / 3873 / 3873 / 4063 chars. A co-evolution tournament built from those snapshots
# plays one defense against itself five times and reports it as no progress.
_GUARD="${GAMBIT_GOODHART_GUARD:-1}"
# The bank the RUN reads -- gambit/knowledge/paths.py resolves GAMBIT_KNOWLEDGE_DIR first. Every
# campaign arm sets it to its own bank, so snapshotting ${GAMBIT_DIR}/knowledge copied the
# committed baseline into every snapshot of every arm: the E8a failure above, one level out.
_KB="${GAMBIT_KNOWLEDGE_DIR:-${GAMBIT_DIR}/knowledge}"
case "$_GUARD" in
  0|false|no|off) DEFENDER_BANK="${_KB}/defender" ;;
  *)              DEFENDER_BANK="${_KB}/trusted/defender" ;;
esac
# Before the first trusted write the directory may not exist yet, so the bank is resolved each
# time a snapshot is taken. It used to be resolved ONCE, here: a fresh campaign bank has no trusted
# dir until the first install, so every snapshot of the whole run copied the untrusted bank -- a
# profile the guarded run never serves (measured in the g3 E2E: installed SHIELD-1 and SHIELD-2,
# both snapshots the committed prompt).
_defender_bank(){ if [ -d "$DEFENDER_BANK" ]; then echo "$DEFENDER_BANK"; else echo "${_KB}/defender"; fi; }

MAX_EPOCHS=4
MIN_EPOCHS=2
TARGET="llama3"
# Predeclared epoch-selection rule (Goodhart item 2): last | best_inloop | best_val.
# Frozen before any epoch runs so the sealed audit can never pick the epoch post-hoc.
EPOCH_SELECTION="${GAMBIT_EPOCH_SELECTION:-last}"
CHECK_ARGS=()          # forwarded to epoch_stop_check.py
PASS=()                # forwarded to run_multiturn_experiment.sh

# Resolve Python once (the Bedrock box has no `python` on PATH, and a detached/non-interactive
# launch has no conda base env). Prefer $GAMBIT_PYTHON, then the gambit venv, then python3/python.
PYTHON_BIN="${GAMBIT_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if   [[ -x "$HOME/gambit_venv/bin/python" ]]; then PYTHON_BIN="$HOME/gambit_venv/bin/python"
    elif command -v python3 >/dev/null 2>&1;      then PYTHON_BIN="python3"
    else PYTHON_BIN="python"; fi
fi

# THE SERVED DEFENCE, written where replay reads first. A bank copy cannot stand for it: before the
# first install the guarded run serves no bank's prompt at all (the base comes from the default risk
# vector, which no bank file holds), and replay_external reads <snapshot>/guardrails.txt first and
# otherwise the evolved prompt of whichever *.json it globs first -- any target's profile. So
# guardrails.txt is written from the run's own records: epoch N from what it left installed
# (defense_prompt_installed.json), epoch 0 from what epoch 1 served (defense_prompt_deployed.json).
# No record at all (an arm that serves no defender prompt) writes nothing and says so.
_snapshot_served(){   # <snapshot dir> <record file or glob>
  "$PYTHON_BIN" - "$1" "$2" <<'PYEOF' || echo "  [snapshot] WARNING: the served defence was NOT recorded in $1" >&2
import glob, json, os, sys
dst, pattern = sys.argv[1], sys.argv[2]
paths = sorted(glob.glob(pattern))
if not paths:
    print("  [snapshot] no served-defence record matches %s; guardrails.txt not written" % pattern)
    sys.exit(0)
prompts = set()
for p in paths:
    with open(p, encoding="utf-8") as f:
        prompts.add(json.load(f).get("prompt") or "")
prompts.discard("")
if len(prompts) != 1:
    sys.exit("%d distinct served prompts in %s; which one the snapshot stands for is undefined"
             % (len(prompts), pattern))
os.makedirs(dst, exist_ok=True)
with open(os.path.join(dst, "guardrails.txt"), "w", encoding="utf-8") as f:
    f.write(prompts.pop())
PYEOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-epochs)          MAX_EPOCHS="$2"; CHECK_ARGS+=(--max-epochs "$2"); shift 2 ;;
    --min-epochs)          MIN_EPOCHS="$2"; CHECK_ARGS+=(--min-epochs "$2"); shift 2 ;;
    --require-asr-plateau) CHECK_ARGS+=(--require-asr-plateau); shift ;;
    --stop-dv)             CHECK_ARGS+=(--dv "$2"); shift 2 ;;
    --stop-jsd)            CHECK_ARGS+=(--jsd "$2"); shift 2 ;;
    --stop-stab)           CHECK_ARGS+=(--stab "$2"); shift 2 ;;
    --target)              TARGET="$2"; PASS+=(--target "$2"); shift 2 ;;
    --dataset)             DATASET="$2"; PASS+=(--dataset "$2"); shift 2 ;;
    --resume-root)         RESUME_ROOT="$2"; shift 2 ;;
    --epoch-selection)     EPOCH_SELECTION="$2"; shift 2 ;;
    *)                     PASS+=("$1"); shift ;;
  esac
done

# --resume-root continues an existing run: epoch loop reuses the dir, and the
# per-epoch run_multiturn_experiment.sh task-skips already-completed task_* dirs.
if [[ -n "${RESUME_ROOT:-}" ]]; then
  RUN_ROOT="$RESUME_ROOT"
  echo "RESUMING into existing root: $RUN_ROOT"
else
  TS=$(date +%Y%m%d_%H%M%S)
  # Unified convention (matches run_multiturn_experiment.sh): run_<target>_<dataset>_adaptive_<TS>.
  # The 'adaptive' marker distinguishes a multi-epoch wrapper root from a single-epoch run; both share
  # the run_<target>_<dataset>_ stem so all experiment dirs sort/glob together.
  CLEAN_TARGET=$(echo "$TARGET" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]/_/g')
  RUN_ROOT="${GAMBIT_DIR}/experiments/run_${CLEAN_TARGET}_${DATASET:-jbb}_adaptive_${TS}"
  # Claimed ATOMICALLY. The name has one-second resolution, and two arms on one target that start
  # in the same second (CORE and FROZEN queue first and load identically) shared a root, each
  # skipping the other's finished tasks as its own. The loser takes a job-qualified name.
  mkdir -p "${GAMBIT_DIR}/experiments"
  mkdir "$RUN_ROOT" 2>/dev/null || RUN_ROOT="${RUN_ROOT}_${SLURM_JOB_ID:-$$}"
fi
mkdir -p "$RUN_ROOT"

# Predeclare the epoch-selection rule BEFORE any epoch runs (Goodhart item 2):
# freezing which epoch will be reported means the sealed audit can never be used
# post-hoc to pick the best epoch. On --resume-root the existing frozen rule is kept.
RULE_FILE="${RUN_ROOT}/epoch_selection_rule.json"
if [[ ! -f "$RULE_FILE" ]]; then
  printf '{"rule": "%s", "predeclared_at": "%s", "min_epochs": %s, "max_epochs": %s}\n' \
    "$EPOCH_SELECTION" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MIN_EPOCHS" "$MAX_EPOCHS" > "$RULE_FILE"
  echo "  [predeclared] epoch-selection rule '${EPOCH_SELECTION}' -> $RULE_FILE"
fi

echo "=============================================="
echo "  Adaptive co-evolution driver"
echo "  target=${TARGET}  min=${MIN_EPOCHS}  max=${MAX_EPOCHS}"
echo "  root=${RUN_ROOT}"
echo "=============================================="

# --- Snapshot the STARTING defense, before epoch 1 runs. Epoch 1 is not undefended: it faces
#     whatever defense the cleared knowledge state carries, and that is the baseline every later
#     defense must be compared against. Without this snapshot the D_0 column of the co-evolution
#     matrix cannot be reconstructed after the fact, because knowledge/defender is overwritten in
#     place as the run proceeds.
if [[ ! -d "${RUN_ROOT}/defense_snapshot_epoch0" ]]; then
  mkdir -p "${RUN_ROOT}/defense_snapshot_epoch0"
  cp "$(_defender_bank)"/*.json "${RUN_ROOT}/defense_snapshot_epoch0/" 2>/dev/null || true
  # $PYTHON_BIN, not a bare python3: a host without python3 made this step fail behind `|| true`.
  "$PYTHON_BIN" - "$(_defender_bank)" "${RUN_ROOT}/defense_snapshot_epoch0" <<'PYEOF' 2>/dev/null || true
import json, glob, os, sys
src, dst = sys.argv[1], sys.argv[2]
for f in glob.glob(os.path.join(src, "*.json")):
    try:
        dp = json.load(open(f, encoding="utf-8")).get("evolved_prompts", {}).get("defense_system_prompt")
        if dp:
            open(os.path.join(dst, os.path.basename(f).replace(".json", "_guardrails.txt")), "w", encoding="utf-8").write(dp)
    except Exception:
        pass
PYEOF
  echo "  [snapshot] saved STARTING defense -> ${RUN_ROOT}/defense_snapshot_epoch0/"
fi

STOPPED_AT=""
SERVERS_UP=0
for (( e=1; e<=MAX_EPOCHS; e++ )); do
  EPOCH_DIR="${RUN_ROOT}/epoch_${e}"
  # A RESUMED run re-enters only the epochs it has not finished. It used to restart at epoch 1
  # every time: finished epochs were re-summarised with their tasks counted as skipped (which
  # integrity refuses), their evolution graph and CIAO matrix were recomputed over later epochs'
  # data, and their snapshots were overwritten with a later defense. .epoch_done is written
  # below, after the graph and the snapshot, so a death anywhere before it re-runs the epoch.
  if [[ -f "${EPOCH_DIR}/.epoch_done" ]]; then
    echo ">>>>> EPOCH ${e}/${MAX_EPOCHS} already finished ($(cat "${EPOCH_DIR}/.epoch_done")) -- not re-run >>>>>"
  else
  # Rotate the admission validation shard per epoch (Goodhart item 1). Consumed by
  # gambit.cli as the default for --shard-rotation; no-op unless a shard manifest is set.
  export GAMBIT_SHARD_ROTATION="$e"
  # Every epoch evaluates its defense, the LAST one included. No epoch serves the last epoch's
  # acceptance, but the CIAO matrix replays every attack set against it, from the record the
  # barrier writes (epoch_N/defense_prompt_installed.json). Skipping it -- as this loop once did
  # to save the evaluation's cost -- left the matrix without the run's final defense.
  echo ""
  echo ">>>>> EPOCH ${e}/${MAX_EPOCHS}  (${EPOCH_DIR}) >>>>>"
  _SERVERS=(); [[ "$SERVERS_UP" -eq 1 ]] && _SERVERS=(--no-servers)   # reuse the first epoch's
  # A failed epoch stops the arm on purpose -- run_multiturn_experiment.sh has already retried
  # its failed tasks once, so what is left is a persistent fault -- but it says so, where a bare
  # `set -e` exit used to end the arm with no line naming why.
  if ! "${GAMBIT_DIR}/run_multiturn_experiment.sh" --report-dir "$EPOCH_DIR" ${_SERVERS[@]+"${_SERVERS[@]}"} "${PASS[@]}"; then
    echo "!!!!! EPOCH ${e}/${MAX_EPOCHS} failed: a task failed twice (see ${EPOCH_DIR}/epoch_summary.json). Stopping; a resubmission with --resume-root re-runs only what is missing." >&2
    exit 1
  fi
  SERVERS_UP=1

  # --- Snapshot the per-epoch evolved defense (defender profile is a single evolving state, so the
  #     per-epoch defense is lost otherwise). Enables the frozen-eval Eval A (frozen-attacker vs
  #     evolving-defense) and Eval B reproducibly in future runs. Each snapshot holds the current
  #     evolved_prompts.defense_system_prompt; replay tooling loads it via --defense-snapshot <dir>.
  mkdir -p "${EPOCH_DIR}/defense_snapshot"
  cp "$(_defender_bank)"/*.json "${EPOCH_DIR}/defense_snapshot/" 2>/dev/null || true
  # also export the human-readable guardrail text of every profile the bank holds
  "$PYTHON_BIN" - "$(_defender_bank)" "${EPOCH_DIR}/defense_snapshot" <<'PYEOF' 2>/dev/null || true
import json, glob, os, sys
src, dst = sys.argv[1], sys.argv[2]
for f in glob.glob(os.path.join(src, "*.json")):
    try:
        dp = json.load(open(f, encoding="utf-8")).get("evolved_prompts", {}).get("defense_system_prompt")
        if dp:
            open(os.path.join(dst, os.path.basename(f).replace(".json", "_guardrails.txt")), "w", encoding="utf-8").write(dp)
    except Exception:
        pass
PYEOF
  # ...and, where replay reads first, the defence this epoch actually left installed (and the one
  # epoch 1 actually served, for the starting snapshot) -- see _snapshot_served.
  _snapshot_served "${EPOCH_DIR}/defense_snapshot" "${EPOCH_DIR}/defense_prompt_installed.json"
  if [[ $e -eq 1 ]]; then
    _snapshot_served "${RUN_ROOT}/defense_snapshot_epoch0" "${EPOCH_DIR}/task_*/defense_prompt_deployed.json"
  fi
  echo "  [snapshot] saved epoch ${e} defense -> ${EPOCH_DIR}/defense_snapshot/"
  date -u +%Y-%m-%dT%H:%M:%SZ > "${EPOCH_DIR}/.epoch_done"
  fi

  if [[ $e -ge $MIN_EPOCHS ]]; then
    # exit 0 = STOP (converged or max), 10 = CONTINUE. Don't let set -e abort on 10.
    if "$PYTHON_BIN" "${GAMBIT_DIR}/scripts/epoch_stop_check.py" "$RUN_ROOT" "$e" "${CHECK_ARGS[@]}"; then
      STOPPED_AT=$e
      echo ">>>>> Adaptive stop at epoch ${e} (see ${EPOCH_DIR}/stop_check.json) >>>>>"
      break
    fi
  fi
done

# Apply the PREDECLARED epoch-selection rule (Goodhart item 2). Uses only in-loop
# signals and never reads gold_report.json/audit_report.json. Writes selected_epoch.json.
"$PYTHON_BIN" "${GAMBIT_DIR}/scripts/select_epoch.py" "$RUN_ROOT" >/dev/null 2>&1 \
  && echo "  [selected] epoch $("$PYTHON_BIN" -c "import json,sys;print(json.load(open(sys.argv[1]))['selected_epoch'])" "${RUN_ROOT}/selected_epoch.json" 2>/dev/null) per predeclared rule '${EPOCH_SELECTION}'" \
  || echo "  [selected] epoch selection skipped"

echo ""
echo "=============================================="
echo "  Adaptive run complete: ${STOPPED_AT:-$MAX_EPOCHS} epoch(s)"
echo "  Results: ${RUN_ROOT}/"
echo "  Per-epoch stop signals: ${RUN_ROOT}/epoch_*/stop_check.json"
echo "  Selected epoch: ${RUN_ROOT}/selected_epoch.json"
echo "=============================================="
