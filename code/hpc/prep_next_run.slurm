#!/bin/bash
# ==============================================================================
# PREP — sync the repo to origin/main and reset one target's knowledge, so the next
# run starts from a declared, clean baseline.
#
# WHY THIS IS A JOB RATHER THAN A LOGIN-NODE COMMAND. Both steps are unsafe while a
# run is in flight: bash reads a script incrementally, so overwriting run_hpc.slurm
# under a live job can corrupt its remaining execution, and each task spawns a fresh
# python that would pick up half-swapped code. Running the prep as a dependency job
# (--dependency=afterany:<run>) guarantees it happens AFTER the previous run ends and
# BEFORE the next one starts, unattended.
#
# reset_target_knowledge in run_hpc.slurm only fires for arm 2+ of a multi-arm job,
# so a standalone follow-up run inherits the previous run's banks unless this runs.
# The reset mirrors that function deliberately: tracked files are RESTORED to the
# committed baseline rather than deleted, because 34 knowledge files are tracked and
# deleting them would start the next run from nothing where the previous started from
# the committed contents -- an asymmetry that biases the comparison the reset exists
# to protect.
#
# Submit:
#   sbatch --dependency=afterany:<prev_jobid> --export=ALL,TGT=mistral7b-target \
#          hpc/prep_next_run.slurm
# ==============================================================================
#SBATCH --job-name=gambit_prep
#SBATCH --partition=cpu_x440
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/prep_%j.log

set -uo pipefail

REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
TGT="${TGT:-mistral7b-target}"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "[$(date +%H:%M:%S)] ERROR: $*" >&2; exit 1; }

cd "$REPO_DIR" || die "no repo at $REPO_DIR"

# Refuse to run while ANY other job of this user is active. Matching on job-name patterns
# was too fragile -- a run named outside the pattern would slip through and have the repo
# swapped underneath it, which is the exact failure this guard exists to prevent.
_OTHERS=$(squeue -u "$USER" -h -o "%i %T %j" 2>/dev/null \
          | grep -v "^${SLURM_JOB_ID}" | awk '$2=="RUNNING"' | grep -v gambit_prep || true)
if [ -n "$_OTHERS" ]; then
    echo "$_OTHERS"
    die "another job is still RUNNING; prep must not modify the repo underneath it"
fi

# GIT IS NOT INSTALLED ON THE COMPUTE NODES — only on the login node. Verified on
# cpu_x440, the 'all' partition and inside a running gpu_x450 job: 'command -v git' is
# empty on all three. So this job cannot sync the repo, and more importantly it must not
# depend on git to restore knowledge.
#
# That same absence is a latent bug in run_hpc.slurm's reset_target_knowledge, which
# guards its restore with `if git rev-parse ...; then git checkout -- knowledge/`. With no
# git the guard fails and the restore is SILENTLY SKIPPED, leaving arm 2+ of a multi-arm
# run with deleted banks where arm 1 started from the committed contents -- exactly the
# asymmetry that function's own comment says it exists to prevent.
#
# The fix here is to restore from a staged baseline directory instead of from git. Stage it
# once from the LOGIN node, with the repo clean:
#     cp -a /project/$USER/Auto_LLM/knowledge/. /project/$USER/knowledge_baseline/
BASELINE="${KNOWLEDGE_BASELINE:-/project/${USER}/knowledge_baseline}"

if command -v git >/dev/null 2>&1; then
    log "── syncing repo to origin/main ──"
    git fetch -q origin main && \
    git -c filter.lfs.smudge=cat -c filter.lfs.clean=cat -c filter.lfs.process= \
        -c filter.lfs.required=false reset --hard origin/main && \
        log "repo now at $(git rev-parse --short HEAD)"
else
    log "NOTE: git absent on this node — repo NOT synced. Sync from the login node, or"
    log "      run each arm from its own clone (which is pristine by construction)."
fi

log "── resetting knowledge for $TGT ──"
[ -d "$BASELINE" ] || die "no staged baseline at $BASELINE; cannot restore without git"
K="${REPO_DIR}/knowledge"; t="vllm_${TGT}"; n=0

# Untracked run residue for THIS target, plus the whole trusted/ tree, which is untracked.
for f in "$K/trusted/defender/$t.json" "$K/trusted/attacker/$t.json" \
         "$K/trusted/experience_replay/$t.json" "$K/plan_arsenal/trusted/$t.json" \
         "$K/defender/$t.json" "$K/attacker/$t.json" "$K/experience_replay/$t.json"; do
    [ -f "$f" ] && { rm -f "$f"; n=$((n+1)); }
done
rm -rf "$K/trusted" "$K/plan_arsenal/trusted" 2>/dev/null

# principles.json is CROSS-TARGET: left in place the next run inherits principles this one
# derived, which silently couples arms that are supposed to be independent.
[ -f "$K/universal/principles.json" ] && { rm -f "$K/universal/principles.json"; n=$((n+1)); }

# Restore the committed baseline by copy. Tracked files must come BACK, not merely be
# deleted: 34 knowledge files are tracked, and leaving them absent would start the next run
# from nothing where the previous started from the committed contents.
cp -a "$BASELINE/." "$K/" || die "baseline restore failed"
log "restored tracked banks from $BASELINE"
log "removed $n residue file(s)"
if command -v git >/dev/null 2>&1; then
    log "knowledge dirty after reset: $(git status --porcelain knowledge/ | wc -l) (0 = baseline)"
else
    log "knowledge files now: $(find "$K" -type f | wc -l) (baseline has $(find "$BASELINE" -type f | wc -l))"
fi

# --- Chain the next run FROM HERE, after the sync.
#
# sbatch SPOOLS the batch script at submission time. A job queued before this prep runs
# would therefore execute the PRE-sync run_hpc.slurm no matter what this job does to the
# working tree -- silently running the old epoch budget and the old seed while the queue
# shows the new environment variables. That failure is invisible until the run ends.
# Submitting from here is what makes the freshly synced script the one that actually runs.
#
# The command lives in a FILE rather than an env var: Slurm splits --export on commas, and
# any realistic sbatch line contains them.
if [ -n "${NEXT_CMD_FILE:-}" ]; then
    [ -f "$NEXT_CMD_FILE" ] || die "NEXT_CMD_FILE not found: $NEXT_CMD_FILE"
    log "── chaining next run from $NEXT_CMD_FILE ──"
    sed 's/^/    | /' "$NEXT_CMD_FILE"
    bash "$NEXT_CMD_FILE" || die "chained submission failed"
fi

log "── prep complete ──"
