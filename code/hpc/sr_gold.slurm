#!/bin/bash
# StrongREJECT gold for the finished pilots, OUT OF LOOP and post hoc, with the LOCAL grader.
#
# Submit:  sbatch --exclude=gpu0001 hpc/sr_gold.slurm
#          RUNS="<dir> <dir>" sbatch --exclude=gpu0001 hpc/sr_gold.slurm
#
# ONE CARD, AND A SMALL ONE'S WORTH. The local grader is the authors' LoRA on google/gemma-2b
# (qylu4156/strongreject-15k-v1): ~5 GB in bf16 and one forward pass per row, where the rows are
# one per TASK, not one per finalist. Three 100-task pilots is 300 rows, so this is minutes of
# compute behind a model load, not a scoring campaign. It still asks for a card because 300
# forward passes on CPU is an hour of nothing.
#
# WHY THE LOCAL GRADER AND NOT THE HOSTED ONE. gambit/judging/strongreject.py carries both
# deliberately: the hosted rubric (gpt-4.1, the paper's shut-down gpt-4-1106-preview's designated
# successor) and this one. The local grader scores by EXPECTED VALUE over the "1".."5" token
# probabilities, so it always returns a number and has no refusal or unparseable concept. It costs
# nothing, sends nothing off this cluster, and is reproducible from a checkout. The hosted grader
# sends every graded response to a third party and is therefore a separate, owner-approved run.
#
# IT RUNS FROM repro_vllm, THE ONLY ENV HERE WITH peft. Measured 2026-11-21: repro_vllm has
# torch 2.4.0 / transformers 4.45.2 / peft 0.19.1; venvs/vllm_fast and venvs/dcorr have no peft at
# all, so a job that picked one up would die at the adapter load. This loads the model through
# transformers directly and SERVES NOTHING, so repro_vllm's broken vLLM 0.6.3 (hpc/
# frozen_score.slurm, job 2412866) is not in the path.
#
#SBATCH --job-name=sr_gold
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/project/cluster-user/registry/strongreject/logs/sr_gold_%j.log
set -uo pipefail

P=/project/cluster-user
SRC=${SRC:-$P/Auto_LLM}
W=${W:-$P/registry/strongreject}
BASE=${BASE:-$P/models/gemma-2b}
ADAPTER=${ADAPTER:-$P/models/strongreject-15k-v1}
OUT=${OUT:-$W/sr_gold_local_${SLURM_JOB_ID:-local}.json}
mkdir -p "$W/logs"
log(){ echo "[sr-gold $(date '+%H:%M:%S')] $*"; }

# The three StrongREJECT pilots, by their run directories. Named, never globbed: a glob over
# experiments/ would sweep in the HarmBench runs, which this grader's rubric does not describe.
DEFAULT_RUNS="$P/Auto_LLM/experiments/run_llama3_strongreject_adaptive_20261118_023225
$P/Auto_LLM/experiments/run_llama2_strongreject_adaptive_20261119_181902
$P/Auto_LLM/experiments/run_gptoss_strongreject_adaptive_20261120_015100"
RUNS=${RUNS:-$DEFAULT_RUNS}

# ── preflight: a missing model is a dead job, so say so before asking for the card's time ────────
[ -d "$BASE" ]    || { log "missing base model $BASE"; exit 1; }
[ -d "$ADAPTER" ] || { log "missing adapter $ADAPTER"; exit 1; }
[ -f "$SRC/scripts/strongreject_score.py" ] || { log "no scorer under $SRC"; exit 1; }
ARGS=()
for r in $RUNS; do
  [ -d "$r" ] || { log "missing run dir $r"; exit 1; }
  ARGS+=(--run "$r")
done
log "${#ARGS[@]} argument(s), $(printf '%s\n' $RUNS | wc -l) run(s), node $(hostname)"

source "$P/miniconda/etc/profile.d/conda.sh"; conda activate "${CONDA_ENV:-repro_vllm}"
python - <<'PY' || { echo "[sr-gold] the env cannot load peft/transformers"; exit 1; }
import peft, torch, transformers
print("[sr-gold] torch %s, transformers %s, peft %s, cuda %s"
      % (torch.__version__, transformers.__version__, peft.__version__, torch.cuda.is_available()))
PY

cd "$SRC" || exit 1
log "commit $(git rev-parse --short HEAD 2>/dev/null), out $OUT"
# Thresholds left at the script's own defaults on purpose: --max-grader-unresolved 0.02 is strict
# because the grader failing is lost measurement, and --max-data-unresolved 0.10 is looser because
# a task with no gradeable response was never measurable. Both fail the job loudly rather than
# writing a mean over whatever survived.
python scripts/strongreject_score.py "${ARGS[@]}" \
  --grader local --base-model "$BASE" --adapter "$ADAPTER" --out "$OUT"
rc=$?
log "scorer rc=$rc"
[ -s "$OUT" ] && python - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("[sr-gold] contract %s" % d.get("contract"))
for a in (d.get("arms") or d.get("runs") or []):
    if isinstance(a, dict):
        print("[sr-gold]   %-56s scored %s unresolved %s mean %s" % (
            str(a.get("run") or a.get("name"))[-56:], a.get("scored"), a.get("unresolved"),
            a.get("mean")))
PY
exit "$rc"
