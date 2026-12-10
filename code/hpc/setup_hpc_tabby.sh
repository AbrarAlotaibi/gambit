#!/bin/bash
# ==============================================================================
# One-time HPC setup — TabbyAPI + ExLlamaV2 backend (Option B fallback)
#
# Use this instead of setup_hpc.sh when running exl3-quantized models.
# Key advantage over vLLM: models are ~20 GB total (4bpw exl3) vs 80 GB bf16,
# so model transfer is 4× faster and KV cache has ~60 GB of headroom.
#
# CUDA compilation is minimised: ExLlamaV3 provides pre-built PyPI wheels
# for Python 3.11 + CUDA 12.x + sm_90 (H100). If pip finds the wheel,
# no nvcc compilation happens at all.
#
# Usage (from login node, after cloning repo):
#   bash hpc/setup_hpc_tabby.sh
# ==============================================================================
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="gambit_tabby"
TABBYAPI_DIR="/project/${USER}/tabbyAPI"
# Miniconda lives at /project/$USER on KFUPM HPC (matches tcs-gan hpc/setup_env.sh).
CONDA_BASE="/project/${USER}/miniconda"

echo "[setup] Repo:      $REPO_DIR"
echo "[setup] Conda env: $ENV_NAME"
echo "[setup] TabbyAPI:  $TABBYAPI_DIR"
echo "[setup] Conda base: $CONDA_BASE"

# ── 1. Load conda ─────────────────────────────────────────────────────────────
if [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
elif command -v conda &>/dev/null; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    echo "[setup] conda not found. Expected at ${CONDA_BASE}."
    echo "        Run hpc/setup_env.sh from tcs-gan first."
    exit 1
fi

# ── 2. Load CUDA 12.4 module ──────────────────────────────────────────────────
# KFUPM H100 driver supports up to CUDA 12.9; cu124 is the confirmed working version
# (same as tcs-gan hpc/setup_env.sh). Needed if ExLlamaV3 falls back to compilation.
if command -v module &>/dev/null; then
    module load cuda/12.4 2>/dev/null && echo "[setup] Loaded CUDA 12.4" || \
        echo "[setup] WARNING: cuda/12.4 module not found — ExLlamaV3 wheel should still work"
fi

# ── 3. Create conda env ───────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME}"; then
    echo "[setup] Env '$ENV_NAME' already exists, skipping creation."
else
    echo "[setup] Creating conda env '$ENV_NAME' (Python 3.11)..."
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"
pip install --upgrade pip

# ── 4. Install ExLlamaV3 ──────────────────────────────────────────────────────
# ExLlamaV3 is turboderp's newer library (handles exl3-format models).
# If a pre-built wheel exists for this Python/CUDA combination, pip uses it
# (no nvcc needed). Otherwise it compiles from source — the CUDA module load
# above ensures nvcc is in PATH for that fallback.
echo "[setup] Installing ExLlamaV3..."
pip install exllamav3

# Verify it loaded correctly (quick sanity check — no GPU needed on login node)
python -c "import exllamav3; print('[setup] ExLlamaV3 OK')" 2>/dev/null || \
    echo "[setup] WARNING: exllamav3 import failed — check CUDA module or install manually"

# ── 5. Clone TabbyAPI ─────────────────────────────────────────────────────────
if [ -d "$TABBYAPI_DIR" ]; then
    echo "[setup] TabbyAPI already at $TABBYAPI_DIR — pulling latest..."
    git -C "$TABBYAPI_DIR" pull --ff-only
else
    echo "[setup] Cloning TabbyAPI..."
    git clone https://github.com/theroyallab/tabbyAPI.git "$TABBYAPI_DIR"
fi

cd "$TABBYAPI_DIR"
# Install TabbyAPI deps; exllamav3 is already installed so pip skips it.
pip install -r requirements.txt

# ── 6. Framework dependencies ─────────────────────────────────────────────────
cd "$REPO_DIR"
pip install \
    httpx \
    aiohttp \
    langgraph \
    langchain \
    langchain-openai \
    langsmith \
    rich \
    pyyaml \
    rapidfuzz \
    tiktoken \
    openai \
    datasets \
    numpy \
    pydantic \
    requests

pip install -e "$REPO_DIR"

echo ""
echo "[setup] Done."
echo ""
echo "  Next steps:"
echo "  1. Transfer your exl3 models to /projects/\$USER/models/ :"
echo "       rsync -avP ~/path/to/model/ hpc-login:/projects/\$USER/models/ModelName/"
echo "  2. Update ATTACKER_MODEL_NAME / JUDGE_MODEL_NAME / STRATEGIST_MODEL_NAME"
echo "     in hpc/run_hpc_tabby.slurm to match those directory names."
echo "  3. sbatch hpc/run_hpc_tabby.slurm"
