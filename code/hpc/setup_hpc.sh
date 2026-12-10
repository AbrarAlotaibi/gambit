#!/bin/bash
# ==============================================================================
# One-time HPC environment setup
# Run this ONCE from the login node after cloning the repo.
#
# Usage:
#   bash hpc/setup_hpc.sh
# ==============================================================================
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="gambit_vllm"
PYTHON_VERSION="3.11"
# Miniconda is installed to /project/$USER on KFUPM HPC (avoids 10 GB /home limit).
# This matches the pattern in your tcs-gan repo's hpc/setup_env.sh.
CONDA_BASE="/project/${USER}/miniconda"

echo "[setup] Repo: $REPO_DIR"
echo "[setup] Conda env: $ENV_NAME"
echo "[setup] Conda base: $CONDA_BASE"

# ── 1. Load conda ─────────────────────────────────────────────────────────────
# Use the Miniconda already installed at /project/$USER/miniconda (from tcs-gan setup).
# If it's not there yet, fall back to whatever conda is in PATH.
if [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
elif command -v conda &>/dev/null; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    echo "[setup] conda not found. Expected at ${CONDA_BASE}."
    echo "        Run hpc/setup_env.sh from tcs-gan first, or install Miniconda:"
    echo "          bash hpc/_lib_regen.sh  (from tcs-gan repo)"
    exit 1
fi

# ── 2. Create env ─────────────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME}"; then
    echo "[setup] Env '$ENV_NAME' already exists, skipping creation."
else
    echo "[setup] Creating conda env '$ENV_NAME' with Python ${PYTHON_VERSION}..."
    conda create -y -n "$ENV_NAME" python="${PYTHON_VERSION}"
fi

# ── 3. Install dependencies ───────────────────────────────────────────────────
echo "[setup] Installing packages..."
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# CUDA 12.4 confirmed on KFUPM H100 cluster (driver supports up to 12.9).
# vLLM pins its own torch version internally, so no separate torch install needed.
pip install --upgrade pip

# vLLM — installs torch cu124, transformers, etc. automatically
pip install vllm

# Framework dependencies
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

# Install the gambit package itself in editable mode
pip install -e "$REPO_DIR"

echo ""
echo "[setup] Done. Activate with:"
echo "        conda activate $ENV_NAME"
echo ""
echo "[setup] Next step: edit hpc/run_hpc.slurm to set your model paths,"
echo "        then submit with: sbatch hpc/run_hpc.slurm"
