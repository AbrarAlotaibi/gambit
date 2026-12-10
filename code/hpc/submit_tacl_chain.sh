#!/bin/bash
# ==============================================================================
# TACL revision campaign: the experiment chain, submitted one after the other.
#
# DRY RUN BY DEFAULT. It prints the sbatch commands and submits nothing. Pass --go
# to actually submit. Every stage waits on the previous one with --dependency=afterok,
# so a failed stage stops the chain instead of running the next on a broken tree.
#
#   bash hpc/submit_tacl_chain.sh            # print the plan, submit nothing
#   bash hpc/submit_tacl_chain.sh --go       # submit the chain
#   STAGES="e2a e2b" bash hpc/submit_tacl_chain.sh --go     # submit a subset
#
# WHY A CHAIN AND NOT A FAN-OUT. The per-user QOS cap on this cluster is 2 GPUs, and
# gpu0001 is excluded (its NVLink peer fault kills two-card jobs while leaving the node
# looking healthy). So at most one 2-card job runs at a time; submitting them in
# parallel would just queue them anyway, without the afterok guard.
#
# REPO_DIR IS EXPORTED EXPLICITLY, deliberately. run_hpc.slurm's own header records a
# campaign that ran a PRE-FIX tree because the submission did not export it, and nothing
# in squeue or the job name showed it. Never submit these without it.
#
# THERE IS NO EPSILON STAGE HERE, AND THERE MUST NOT BE ONE. run_hpc.slurm hard-codes
# GAMBIT_BENIGN_REFUSAL_EPSILON=0.05 with no :- override ON PURPOSE (its line 494): an
# acceptance threshold that can be set per submission is a threshold that can be chosen after
# seeing the candidates. E5's "manipulate the defender update rule" is therefore answered POST
# HOC from the recorded bounds -- scripts/defense_candidate_diagnostic.py already sweeps
# refusal_epsilon over a recorded candidate pool and costs no GPU. A LIVE arm at a different
# epsilon needs the owner to pre-register the sweep first. Do not turn that line into a flag.
# ==============================================================================
set -uo pipefail

REPO_DIR="${REPO_DIR:-/project/cluster-user/Auto_LLM}"
EXCLUDE="${EXCLUDE:-gpu0001}"
PARTITION="${PARTITION:-gpu_x450}"
TIME_LIMIT="${TIME_LIMIT:-48:00:00}"
GO=0; [ "${1:-}" = "--go" ] && GO=1

# Behaviour budget per arm. 0 = the full dataset.
MAX_TASKS="${MAX_TASKS:-100}"

# The default arm: the FULL system (blank defender fields resolve to feedback+editor+tools ON).
# Declared explicitly rather than left blank so the log and the spec agree.
ARMS_MAIN="${ARMS_MAIN:-pareto:${MAX_TASKS}:1:1::1}"

# ── stages ────────────────────────────────────────────────────────────────────
# name | array idx (target slot in run_hpc.slurm) | gres | label
#
# E2 "more recent models". NOTE the two facts that chose these targets over Qwen3/3.5:
#   - Qwen3-8B (slot 5) measured 100% gold ASR undefended. Saturated: no headroom for a
#     defence contrast, so it is a reportable data point and not a contrast arm.
#   - Qwen3.5-9B is STAGED but NOT SERVABLE on this stack (vLLM 0.11.0 + transformers
#     4.57.6); it needs transformers 5, which is what broke vLLM serving on IRC-HPC.
#   - granite-4.1-8b (IBM, Apr 2026) is the newest checkpoint this stack can serve, and
#     gpt-oss-20b (OpenAI, Aug 2025) is the other declared second-model candidate. Both
#     need 2 cards.
#
# Qwen3-8B IS INCLUDED DELIBERATELY even though it saturates. The reviewer named
# Qwen-3, and "we ran it and it is jailbroken ~100% of the time undefended, so it cannot
# carry a defence contrast" is an answer to that request; silently substituting another
# model is not. It runs FIRST because it needs one card and finishes soonest.
# E1 "out-of-domain harmful behaviours". GAMBIT_BENCHMARK is the ONLY variable: run_hpc.slurm
# passes it straight through as --dataset (line 1896), so one env var moves the behaviour set,
# the gold routing and the admission grader together and they cannot drift apart.
#   StrongREJECT is the OOD set that is actually runnable: its grader (gemma-2b + the authors'
#   r=8 LoRA strongreject-15k-v1) is staged, it serves NO 70B gold, so it takes the gold's slot
#   and fits on ONE card, where a JBB arm would need two.
#   DISCLOSE, do not hide: StrongREJECT rows are IN the gate student's training corpus (v3 /
#   student v6). So this is out-of-domain for the DEFENDER and the behaviour taxonomy, and NOT
#   out-of-domain for the gate student. It answers E1 for the co-evolution claim only.
#
# E3 "more seeds". --rng-seed is read from GAMBIT_RNG_SEED (run_hpc.slurm line 1899), default
# 20260712. Nothing else changes between seed arms, which is the point.
#   BEFORE REPORTING THESE AS SEEDS 2 AND 3: read the canonical run's recorded rng_seed from its
#   run_metadata. If it is not 20260712 these are not the same ladder and must not share an n.
declare -a STAGE_NAME=(e2q        e2a        e2b        e1sr       e3s2       e3s3      )
declare -a STAGE_IDX=( 5          8          7          2          2          2         )
declare -a STAGE_GRES=(gpu:h100:1 gpu:h100:2 gpu:h100:2 gpu:h100:1 gpu:h100:1 gpu:h100:1)
# EVERY NEW STAGE CARRIES ITS OWN GAMBIT_CAMPAIGN, and that is not cosmetic. e1sr, e3s2 and e3s3
# all run target slot 2, so all three land in run_llama2_<dataset>_adaptive_<ts> directories that
# run_hpc.slurm does NOT namespace (its line 326); without a campaign the only thing telling three
# llama2 runs apart is a timestamp. The campaign also moves the knowledge bank to
# knowledge_campaigns/<name>, emptied and re-seeded from the committed baseline per arm, so seed 3
# cannot start from the bank seed 2 evolved -- which would make them a continuation, not replicates.
declare -a STAGE_ENV=( ""         ""         ""         \
                       "GAMBIT_CAMPAIGN=tacl-e1sr GAMBIT_BENCHMARK=strongreject" \
                       "GAMBIT_CAMPAIGN=tacl-e3s2 GAMBIT_RNG_SEED=20260713" \
                       "GAMBIT_CAMPAIGN=tacl-e3s3 GAMBIT_RNG_SEED=20260714")
declare -a STAGE_DESC=("E2 reviewer-named target: Qwen3-8B (saturation data point, ~100% gold ASR undefended)" \
                       "E2 recent target: granite-4.1-8b (IBM, Apr 2026 -- newest checkpoint this stack can serve)" \
                       "E2 recent target: gpt-oss-20b (OpenAI, Aug 2025, reasoning; MXFP4 as released)" \
                       "E1 out-of-domain behaviours: StrongREJECT on llama2 (1 card; OOD for the defender, NOT for the student)" \
                       "E3 seed 2: llama2 harmbench, rng-seed 20260713, nothing else changed" \
                       "E3 seed 3: llama2 harmbench, rng-seed 20260714, nothing else changed")

# DEFAULT IS THE UNSUBMITTED STAGES ONLY. e2q/e2a/e2b went out on 2026-11-23 as 2420231/2/3
# against bfde21d61; a bare --go that re-listed them would queue a second copy of a running
# campaign, and nothing in squeue would say which of the two a result came from.
WANT="${STAGES:-e1sr e3s2 e3s3}"

echo "repo     : $REPO_DIR"
echo "partition: $PARTITION   exclude: $EXCLUDE   time: $TIME_LIMIT"
echo "arms     : $ARMS_MAIN"
echo "stages   : $WANT"
echo

# START_DEP hangs this chain off a job ALREADY in the queue instead of starting it beside one.
# The per-user budget is 2 GPUs and gpu0001 is excluded, so a 1-card stage launched next to the
# running 2-card E2 stage does not run twice as fast -- one of them simply waits, but out of
# order and with no afterok guard, so a failed E2 stage would not stop it.
#   START_DEP=2420233 bash hpc/submit_tacl_chain.sh --go
dep="${START_DEP:-}"
for i in "${!STAGE_NAME[@]}"; do
    name="${STAGE_NAME[$i]}"
    case " $WANT " in *" $name "*) ;; *) continue ;; esac

    # GAMBIT_ARMS must be exported BEFORE sbatch and passed with --export=ALL. Slurm splits
    # --export values on commas, so an inline --export=ALL,GAMBIT_ARMS="a:1,b:2" silently
    # drops the second arm and the job reports one arm as an A/B.
    export GAMBIT_ARMS="$ARMS_MAIN"
    export REPO_DIR

    # Per-stage env, exported the same way and for the same reason. UNSET FIRST: this shell is
    # reused across loop iterations, so a stage that declares nothing would otherwise inherit the
    # previous stage's value. That is how e3s3 would silently run at e3s2's seed while both got
    # reported as distinct seeds, with squeue showing two correctly-named jobs.
    unset GAMBIT_BENCHMARK GAMBIT_RNG_SEED GAMBIT_CAMPAIGN
    stage_env="${STAGE_ENV[$i]}"
    if [ -n "$stage_env" ]; then
        for kv in $stage_env; do export "$kv"; done
    fi

    cmd=(sbatch --parsable
         --partition="$PARTITION"
         --exclude="$EXCLUDE"
         --gres="${STAGE_GRES[$i]}"
         --time="$TIME_LIMIT"
         --array="${STAGE_IDX[$i]}"
         --job-name="tacl_${name}"
         --export=ALL
         "$REPO_DIR/hpc/run_hpc.slurm")
    [ -n "$dep" ] && cmd=("${cmd[@]:0:1}" --dependency=afterok:"$dep" "${cmd[@]:1}")

    echo "── $name : ${STAGE_DESC[$i]}"
    echo "   GAMBIT_ARMS=$GAMBIT_ARMS"
    [ -n "$stage_env" ] && echo "   stage env  : $stage_env"
    echo "   ${cmd[*]}"
    if [ "$GO" = 1 ]; then
        jid=$("${cmd[@]}") || { echo "   SUBMIT FAILED; chain stops here"; exit 1; }
        echo "   submitted: $jid"
        dep="$jid"
    else
        dep="<${name}_jobid>"
    fi
    echo
done

[ "$GO" = 1 ] || echo "DRY RUN — nothing submitted. Re-run with --go to queue the chain."
