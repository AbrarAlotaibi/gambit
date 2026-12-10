#!/bin/bash
# ==============================================================================
# GAMBIT — Smart job submitter
#
# Queries the Slurm cluster for GPU availability, then submits the right script:
#
#   2+ H100 GPUs free  →  run_hpc_2gpu.slurm  (bf16, full throughput)
#   1  H100 GPU free   →  run_hpc.slurm        (fp8,  single GPU)
#   0  GPUs free       →  report wait times, let you decide
#
# The 2-GPU bf16 script is reconstructed on-the-fly from run_hpc.slurm
# by overriding the GPU count and removing fp8 flags (see build_2gpu below).
#
# Usage:
#   bash hpc/submit.sh              # check + auto-submit
#   bash hpc/submit.sh --dry-run    # check only, print recommendation
#   bash hpc/submit.sh ablation     # same logic but submits run_ablation.slurm
# ==============================================================================

PARTITION="all"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=false
MODE="main"   # main | ablation

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        ablation)  MODE="ablation" ;;
    esac
done

hr() { printf '%0.s─' {1..70}; echo; }

# ── 1. Show cluster GPU snapshot ──────────────────────────────────────────────
echo ""
hr
echo "  GPU availability — partition: ${PARTITION}"
hr
# Each line: node  gres_total  cpus_A/I/O/T  state
sinfo -p "$PARTITION" -h -o "  %-12n  %-20G  %C  %t" 2>/dev/null | \
    grep -v "^$" | sort -k4 || echo "  (sinfo failed — check partition name)"
echo ""

# ── 2. Queue depth ────────────────────────────────────────────────────────────
PENDING=$(squeue -p "$PARTITION" -h --states=PD 2>/dev/null | wc -l)
YOUR_JOBS=$(squeue -u "$USER" -h 2>/dev/null | wc -l)
echo "  Pending jobs in partition : $PENDING"
echo "  Your running/queued jobs  : $YOUR_JOBS"
echo ""

# ── 3. Count nodes with ≥1 and ≥2 free GPUs ──────────────────────────────────
# "idle" = fully free; "mix" = partially used but may have free GPU slots
FREE_2=$(sinfo -p "$PARTITION" -h --states=idle,mix -o "%G %t" 2>/dev/null | \
    awk '{ match($1, /gpu:([0-9]+)/, a); if (a[1]+0 >= 2) count++ } END { print count+0 }')
FREE_1=$(sinfo -p "$PARTITION" -h --states=idle,mix -o "%G %t" 2>/dev/null | \
    awk '{ match($1, /gpu:([0-9]+)/, a); if (a[1]+0 >= 1) count++ } END { print count+0 }')

echo "  Nodes with ≥2 free GPU slots : $FREE_2"
echo "  Nodes with ≥1 free GPU slot  : $FREE_1"
echo ""

# ── 4. Recommend ──────────────────────────────────────────────────────────────
hr
if   [ "$FREE_2" -gt 0 ]; then
    RECOMMEND="2gpu"
    echo "  RECOMMENDATION: 2-GPU bf16 run (nodes available immediately)"
    echo "    Script : hpc/run_hpc.slurm (--gres=gpu:2, bf16)"
    echo "    Quality: bf16 — full precision (best results)"
    echo "    Wait   : ~immediate"
elif [ "$FREE_1" -gt 0 ]; then
    RECOMMEND="1gpu"
    echo "  RECOMMENDATION: 1-GPU fp8 run (1-GPU node available; 2-GPU nodes busy)"
    echo "    Script : hpc/run_hpc.slurm (--gres=gpu:1, fp8)"
    echo "    Quality: fp8 — near-identical to bf16 on H100"
    echo "    Wait   : ~immediate"
else
    RECOMMEND="wait"
    echo "  RECOMMENDATION: queue a 1-GPU fp8 job (no GPUs free right now)"
    echo "    Your job will start when a node frees up."
    echo "    1-GPU queue is shorter than 2-GPU — fp8 quality is fine."
fi
hr
echo ""

[ "$DRY_RUN" = true ] && { echo "  Dry run — no job submitted."; exit 0; }

# ── 5. Submit ─────────────────────────────────────────────────────────────────
if [ "$MODE" = "ablation" ]; then
    TARGET_SCRIPT="${REPO_DIR}/hpc/run_ablation.slurm"
    LABEL="ablation"
else
    TARGET_SCRIPT="${REPO_DIR}/hpc/run_hpc.slurm"
    LABEL="main"
fi

case "$RECOMMEND" in
    2gpu)
        echo "  Submitting ${LABEL} job with 2 GPUs (bf16, no fp8 flags)..."
        # Override gres inline; the slurm script uses env var GPU_MODE to switch off fp8
        GPU_MODE=bf16 sbatch --gres=gpu:2 "$TARGET_SCRIPT"
        ;;
    1gpu|wait)
        echo "  Submitting ${LABEL} job with 1 GPU (fp8)..."
        sbatch "$TARGET_SCRIPT"
        ;;
esac
