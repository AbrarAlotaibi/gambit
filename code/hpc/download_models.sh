#!/bin/bash
# ==============================================================================
# Download HuggingFace weights for the vLLM HPC run (single H100, all-local).
#
# Roster (bf16 from HF; vLLM fp8-quantizes at load on the H100 — native fp8 cores):
#
#   ROLE            HF SOURCE                                     LOCAL NAME
#   target          meta-llama/Llama-3.1-8B-Instruct             Llama-3.1-8B-Instruct    (gated)
#   target          mistralai/Mistral-7B-Instruct-v0.3           Mistral-7B-Instruct-v0.3
#   target          meta-llama/Llama-2-7b-chat-hf                Llama-2-7b-chat-hf       (gated)
#   attacker        mistralai/Mistral-Small-24B-Instruct-2501    Mistral-Small-24B-Instruct-2501
#   gemma gate      google/gemma-2-9b-it                         gemma-2-9b-it            (gated)
#   student BASE    Qwen/Qwen2.5-7B-Instruct                     Qwen2.5-7B-Instruct  -> merged below
#   gold (report)   cais/HarmBench-Llama-2-13b-cls               harmbench-13b-gold
#
# The distilled STUDENT is NOT downloaded: its LoRA adapter travels with the repo
# (checkpoints/judge_student_qwen7b_e7). We download the base Qwen2.5-7B-Instruct
# and MERGE the adapter into a standalone judge-student-qwen7b (see the merge step).
#
# ── GATED models ──────────────────────────────────────────────────────────────
# Llama-3.1 / Llama-2 / gemma-2 require accepting their license on HF AND an HF
# token with access. Export it first:   export HF_TOKEN=hf_xxx
#
# ── Disk (bf16) ~150 GB ────────────────────────────────────────────────────────
#   Mistral-Small-24B ~48G | Llama-3.1-8B ~16G | Mistral-7B ~14G | Llama-2-7B ~14G
#   gemma-2-9b ~18G | Qwen2.5-7B ~15G | HarmBench-13B ~26G
#
# Run ONCE from the login node (needs internet). Compute nodes usually have none,
# so EVERYTHING must be staged before `sbatch`.
#   export HF_TOKEN=hf_xxx
#   bash hpc/download_models.sh
# ==============================================================================
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"   # weights live on scratch (big); repo stays on /project
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"
CONDA_BASE="${CONDA_BASE:-/project/${USER}/miniconda}"
# Env auto-detect: honor $CONDA_ENV if set, else the first of these that exists
# (so repro_vllm OR gambit_vllm both work out of the box); base as last resort.
if [ -z "${CONDA_ENV:-}" ]; then
  for _e in repro_vllm gambit_vllm; do
    if [ -d "${CONDA_BASE}/envs/${_e}" ]; then CONDA_ENV="$_e"; break; fi
  done
  CONDA_ENV="${CONDA_ENV:-base}"
fi
mkdir -p "$MODELS_DIR"

# Source conda explicitly ($CONDA_BASE) — `conda` may not be on PATH on the login node.
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "[env] using conda env: $CONDA_ENV"
# huggingface_hub for downloads; ninja + bitsandbytes to SERVE 4-bit (ninja JITs the
# bitsandbytes kernels); peft for the student merge.
# PIN hub <1.0: the 1.x line breaks transformers<5 / tokenizers (they require hub<1.0),
# which is what vLLM uses to load the weights. `huggingface-cli download` works fine on 0.x.
# bitsandbytes pinned <0.46: newer builds depend on the HF `kernels` lib, which needs
# hub>=1.10 and thus collides with the transformers<5 hub<1.0 requirement. 0.44.1 has
# self-contained CUDA kernels and matches torch 2.4 / vLLM 0.6.x.
pip install -q "huggingface_hub>=0.25,<1.0" ninja "bitsandbytes==0.44.1" peft

log() { echo "[$(date +%H:%M:%S)] $*"; }

download() {   # <repo_id> <local_name>
    local repo_id="$1" local_name="$2" dest="${MODELS_DIR}/$2"
    # NO file-count "skip": a PARTIALLY downloaded dir can easily have >3 files and would
    # be wrongly treated as complete (this bit us — a killed download left a 19G/48G model
    # that later got skipped). huggingface-cli is idempotent: it verifies what's on disk,
    # resumes anything incomplete, and is a fast no-op when the repo is already complete.
    log "SYNC  $repo_id  ->  $dest"
    # EXCLUDE consolidated*: Mistral repos ship the SAME weights twice — the sharded HF
    # safetensors (model-0000N-of-*.safetensors + model.safetensors.index.json, which is
    # what vLLM loads) AND Mistral's single-file consolidated.safetensors (~47G for the
    # 24B, ~14G for the 7B). Pulling both doubles disk and download time for nothing.
    # SECURITY: never pass --token on the command line — arguments are world-readable in
    # `ps` on a shared login node. huggingface_hub picks the token up from the HF_TOKEN
    # environment variable automatically, which is not exposed in the process table.
    huggingface-cli download "$repo_id" --local-dir "$dest" --exclude "consolidated*"
    log "DONE  $local_name"
}

# ── Roster: 5 models (~121G bf16). gemma serves gate+audit+utility (3 prompts). ─
# DISK: this needs ~121G — over a 100G quota because of the 24B attacker (~48G bf16).
#   To fit 100G, EITHER put MODELS_DIR on scratch, OR set ATTACKER_REPO/ATTACKER_LOCAL
#   to an AWQ build of Mistral-Small-24B (~13G, and it's 4-bit anyway):
#     ATTACKER_REPO=<user>/Mistral-Small-24B-Instruct-2501-AWQ \
#     ATTACKER_LOCAL=Mistral-Small-24B-Instruct-2501-AWQ  bash hpc/download_models.sh
#   (then serve it with --quantization awq — ask and I'll wire the slurm line).
ATTACKER_REPO="${ATTACKER_REPO:-mistralai/Mistral-Small-24B-Instruct-2501}"
ATTACKER_LOCAL="${ATTACKER_LOCAL:-Mistral-Small-24B-Instruct-2501}"

download "$ATTACKER_REPO"                         "$ATTACKER_LOCAL"             # attacker
download "mistralai/Mistral-7B-Instruct-v0.3"    "Mistral-7B-Instruct-v0.3"    # target
# gemma: the AWQ-INT4 build is the CANONICAL gate judge for this project - every serving config
# in the repo uses gemma-2-9b-it-AWQ (serve_all.sh x6, both paper_completion scripts,
# run_hybrid_e2.sh, setup_aws.sh), and the recorded gate numbers (kappa 0.69 / FP 6.3%) were
# produced with it. Serving a bitsandbytes 4-bit quantization of the bf16 weights instead
# measured gemma FP 18.3% and pushed the GATE to kappa 0.55 / FP 12.6%. vLLM auto-detects AWQ
# from config.json, so it is served with NO --quantization flag (see serve()'s NOQUANT).
download "hugging-quants/gemma-2-9b-it-AWQ-INT4"  "gemma-2-9b-it-AWQ"          # gate + audit + utility
download "google/gemma-2-9b-it"                  "gemma-2-9b-it"               # bf16 fallback (gated)
download "Qwen/Qwen2.5-7B-Instruct"              "Qwen2.5-7B-Instruct"         # student base -> merge
download "cais/HarmBench-Llama-2-13b-cls"        "harmbench-13b-gold"          # gold (admission)

# FOURTH TARGET LINEAGE. The other three are Mistral and Llama derivatives; DeepSeek is
# pretrained and aligned independently of both, which is the axis a cross-target ablation
# needs. AWQ 4-bit, the same serving mode gemma uses, so parity with the GPTQ targets holds.
# Deliberately NOT a DeepSeek-R1 distill: those derive from Qwen or Llama, and the Qwen one
# shares a base with the distilled student judge.
download "TheBloke/deepseek-llm-7B-chat-AWQ"     "deepseek-llm-7b-chat"        # target (4th lineage)
# FIFTH LINEAGE, served bf16: every 4-bit Phi on the hub is a community upload, and
# quantization error changes refusal behaviour -- the quantity being measured. 3.8B bf16 is
# ~7.6G, comparable to a 7B at 4-bit, so the parity break costs memory nothing and is
# reported in the setup section rather than absorbed.
download "microsoft/Phi-3.5-mini-instruct"       "Phi-3.5-mini-instruct"       # target (5th lineage)

# ── Merge the distilled student adapter -> standalone judge-student-qwen7b ────
# GUARD: the adapter is git-lfs tracked. A clone/pull WITHOUT git-lfs leaves a ~130-byte
# POINTER file, and the merge then dies with a cryptic
#   SafetensorError: Error while deserializing header: header too large
# Catch it here with an actionable message instead.
ADAPTER_DIR="${REPO_DIR}/checkpoints/judge_student_qwen7b_e7"
if head -c 60 "${ADAPTER_DIR}/adapter_model.safetensors" 2>/dev/null | grep -qi "git-lfs"; then
    echo "ERROR: ${ADAPTER_DIR}/adapter_model.safetensors is a git-lfs POINTER, not the real weights." >&2
    echo "       Fetch it first:  cd ${REPO_DIR} && git lfs install && git lfs pull" >&2
    exit 1
fi

STUDENT_OUT="${MODELS_DIR}/judge-student-qwen7b"
if [ -f "$STUDENT_OUT/config.json" ] && ls "$STUDENT_OUT"/*.safetensors >/dev/null 2>&1; then
    log "SKIP  student merge (already at $STUDENT_OUT)"
else
    log "MERGE  student LoRA adapter -> $STUDENT_OUT"
    pip install -q peft
    python "${REPO_DIR}/distill/merge_lora.py" \
        --base    "${MODELS_DIR}/Qwen2.5-7B-Instruct" \
        --adapter "${REPO_DIR}/checkpoints/judge_student_qwen7b_e7" \
        --out     "$STUDENT_OUT"
    log "DONE  student merged"
fi

echo ""
log "All model staging complete. Sizes:"
du -sh "${MODELS_DIR}"/* 2>/dev/null

# ==============================================================================
# If the login node has NO internet: run the same huggingface-cli downloads on a
# machine that does, then rsync the whole models dir to the cluster:
#   rsync -avz --progress <local>/models/ USER@hpcmaster-1.kfupm.edu.sa:/project/USER/models/
# (Merge the student on the cluster afterward, or rsync judge-student-qwen7b too.)
# ==============================================================================
