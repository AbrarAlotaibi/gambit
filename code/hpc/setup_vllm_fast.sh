#!/bin/bash
# ==============================================================================
# Build a SEPARATE python venv with a current vLLM, for throughput.
#
# repro_vllm pins vLLM 0.6.3.post1 (torch 2.4/cu121). It was NEVER the stack GAMBIT's results
# came from - the original development server ran a CURRENT vLLM. 0.6.3 was simply the env
# that happened to exist on this cluster, so building this venv RESTORES the original serving
# stack rather than departing from it. That old release cost this port most of a night and is
# measurably slow on an H100:
#   - builds a guided-decoding logits processor on EVERY request, so the outlines backend
#     needs the unobtainable pyairports and lm-format-enforcer dies on Mistral tokenizers
#   - warn_if_different_devices() crashes at import on shared multi-GPU nodes (patched out)
#   - no bitsandbytes mapping for Qwen2 (patched in)
#   - no V1 engine, no chunked prefill, older Marlin kernels for w4a16
# All four are fixed upstream.
#
# A VENV, not `conda create`: repo.anaconda.com is unreachable from these login nodes
#     ConnectTimeoutError(... 'Connection to repo.anaconda.com timed out')
# while PyPI is fine (every pip install and HF download here has worked). venv needs only an
# existing interpreter plus PyPI, so it sidesteps the blocked channels entirely.
#
# It lives alongside repro_vllm only as an escape hatch: repro_vllm is NOT a fidelity baseline
# (nothing was ever produced with it), it is just a way to fall back if the new stack misbehaves.
#
#   bash hpc/setup_vllm_fast.sh          # build (login node - needs PyPI)
#   sbatch --export=ALL,MAX_TASKS=2 hpc/run_hpc.slurm      # auto-detected
#   sbatch --export=ALL,CONDA_ENV=repro_vllm,MAX_TASKS=2 hpc/run_hpc.slurm   # force the old one
# ==============================================================================
set -euo pipefail

VENV_DIR="${VENV_DIR:-/project/${USER}/venvs/vllm_fast}"
BASE_PY="${BASE_PY:-/project/${USER}/miniconda/envs/repro_vllm/bin/python}"
REPO_DIR="${REPO_DIR:-/project/${USER}/Auto_LLM}"

# The network path is PROBED, not assumed. This script used to force proxy.kfupm.edu.sa whenever no
# proxy was set, because the login profile once exported it and a detached shell did not inherit it.
# On 2026-11-24 that proxy failed every request (curl 000) while direct access answered 200, so the
# forced proxy made this script fail its own PyPI check before installing anything. Direct first,
# then the proxy (an inherited one, or the KFUPM default); say which. Same probe as setup_vllm_026.sh.
log(){ echo "[$(date +%H:%M:%S)] $*"; }
reach(){ curl -s -m 20 -o /dev/null -w "%{http_code}" "$1" 2>/dev/null || true; }
INHERITED_PROXY="${https_proxy:-${http_proxy:-}}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
if [ "$(reach https://pypi.org/simple/)" = "200" ]; then
    log "network: direct"
else
    export http_proxy="${INHERITED_PROXY:-http://proxy.kfupm.edu.sa:80}"
    export https_proxy="$http_proxy" no_proxy="${no_proxy:-localhost,127.0.0.1}"
    # Fail in seconds with the real reason rather than after minutes of pip retries.
    [ "$(reach https://pypi.org/simple/)" = "200" ] || {
        echo "cannot reach PyPI directly or through '$http_proxy'. Check with:  env | grep -i proxy" >&2; exit 1; }
    log "network: proxy $http_proxy"
fi
log "PyPI reachable"

[ -x "$BASE_PY" ] || { echo "no interpreter at $BASE_PY (set BASE_PY=)"; exit 1; }
log "base interpreter: $BASE_PY ($($BASE_PY -V 2>&1))"

if [ -d "$VENV_DIR" ]; then
    log "venv exists at $VENV_DIR - reusing (rm -rf it to rebuild)"
else
    log "creating venv at $VENV_DIR"
    mkdir -p "$(dirname "$VENV_DIR")"
    "$BASE_PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
log "venv python: $(command -v python) ($(python -V 2>&1))"

python -m pip install --upgrade pip setuptools wheel

# CUDA/driver constraint - the whole reason this file pins a version.
# This cluster's driver is 575.51.03, which supports CUDA up to 12.9. The LATEST vLLM (0.25.x)
# ships wheels compiled for CUDA 13.0 (torch 2.11+cu130), and CUDA 13.0 requires driver >= 580,
# so its kernels cannot initialise here at all:
#     torch.cuda.is_available() -> False   /   CUDA error: unrecognized error code
# on EVERY node, healthy or not (this is what looked like a "faulty GPU" - it was not).
# So pin a vLLM whose wheels are built for CUDA 12.8 (cu128), the newest CUDA driver 575 runs.
# 0.11.0 is a V1-engine release with fast kernels, Qwen2 bnb support, and guided decoding OFF
# the request path - all the wins over 0.6.3, just built for a CUDA the driver can run.
# Overridable: newer driver -> raise both, e.g. VLLM_SPEC='vllm==0.25.1' CUDA_TAG=cu130.
VLLM_SPEC="${VLLM_SPEC:-vllm==0.11.0}"
CUDA_TAG="${CUDA_TAG:-cu128}"
log "installing ${VLLM_SPEC} for CUDA ${CUDA_TAG} (driver 575 caps at 12.9; pulls torch, ~10 min)"
python -m pip install "$VLLM_SPEC" --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

VLLM_VER="$(python -c 'import vllm; print(vllm.__version__)')"
TORCH_VER="$(python -c 'import torch; print(torch.__version__)')"
TORCH_CUDA="$(python -c 'import torch; print(torch.version.cuda)')"
log "vLLM ${VLLM_VER} on torch ${TORCH_VER} (built for CUDA ${TORCH_CUDA})"
# Refuse to ship a build the driver cannot run, rather than discover it at job time.
case "$TORCH_CUDA" in
    13.*|14.*) echo "FATAL: torch is built for CUDA ${TORCH_CUDA}, but the cluster driver (575) caps at 12.9." >&2
               echo "       Pin an older vLLM/CUDA:  VLLM_SPEC='vllm==0.10.1.1' CUDA_TAG=cu126 bash hpc/setup_vllm_fast.sh" >&2
               exit 1 ;;
esac

# App layer. langchain MUST stay <1.0: langchain-core 0.3.x reads top-level `langchain.debug`
# in globals.get_debug(), which 1.x removed, and LangGraph calls it on every ainvoke - so a
# mismatch kills every task the instant its graph starts.
log "installing GAMBIT app dependencies"
python -m pip install -r "${REPO_DIR}/requirements.txt"
# The whole langchain 0.3 line must stay consistent: langchain-core 0.3.x reads
# langchain.debug (removed in 1.x). langchain-openai LATEST pulls langchain-core 1.5 and breaks
# it, so pin langchain-openai to the 0.2 line that pairs with core 0.3. rapidfuzz + these are the
# "v2 deps" run_multiturn_experiment.sh preflight-installs at RUNTIME - which fails on compute
# nodes that cannot reach PyPI (no proxy). Installing them here makes that preflight a no-op.
# (langchain-openai is not imported by GAMBIT's vLLM path; it is only on the preflight list.)
python -m pip install "langchain>=0.3,<1.0" "langchain-core>=0.3,<0.4" "langchain-openai>=0.2,<0.3" rapidfuzz

# The student and gold have no w4a16/AWQ build, so they stay 4-bit via bitsandbytes. The
# 0.44.1 pin existed only to satisfy repro_vllm's huggingface_hub<1.0 constraint, which this
# env does not carry, so take the current release.
# transformers MUST stay <5. vLLM 0.11.0's get_cached_tokenizer reads
# tokenizer.all_special_tokens_extended, which transformers 5.x REMOVED, so every HF-tokenizer
# model (gold=Llama, student=Qwen, gemma) dies at serve time with
#     AttributeError: <Tokenizer> has no attribute all_special_tokens_extended
# The default install pulled transformers 5.14.1 (nothing pinned it down). 4.57.x keeps the
# attribute and is what vLLM 0.11.0 was built against. Pin it AFTER the app deps, which is where
# the 5.x upgrade sneaks in. Verified on CPU: gold/student/gemma load as Cached*TokenizerFast.
log "pinning transformers <5 (vLLM 0.11.0's tokenizer cache needs the 4.x interface)"
python -m pip install -q "transformers>=4.56,<5"

# NOTE: gemma-2 needs a softcapping-capable attention backend (its flash-attn build lacks it).
# run_hpc.slurm uses VLLM_ATTENTION_BACKEND=FLEX_ATTENTION for the gemma server - torch-native,
# no install. flashinfer was tried and rejected: it autotunes but crashes in warmup on gemma-2's
# head_dim=256 (bare AssertionError at flashinfer.py:972), so it is NOT installed here.

log "installing bitsandbytes + ninja"
python -m pip install bitsandbytes ninja

log "verifying"
python - <<'PYEOF'
import importlib, sys
for m in ("vllm", "torch", "bitsandbytes", "langgraph", "aiohttp", "transformers"):
    try:
        mod = importlib.import_module(m)
        print(f"  OK   {m:<14} {getattr(mod, '__version__', '?')}")
    except Exception as exc:
        sys.exit(f"  FAIL {m}: {type(exc).__name__}: {exc}")
from langchain_core.globals import get_debug; get_debug()
print("  OK   langchain/langchain-core compatible")
import torch; print(f"  cuda built: {torch.version.cuda}")
PYEOF

cat <<EOF

$(log "DONE")
  venv:  ${VENV_DIR}
  vLLM:  ${VLLM_VER}
  torch: ${TORCH_VER}

Smoke it on the SAME 2 behaviours the old env ran so the numbers compare:
  sbatch --export=ALL,MAX_TASKS=2 hpc/run_hpc.slurm

Compare 'Duration:' with the 0.6.3 timing (207 + 313 min for 2 behaviours) - that is a
performance reference only, not a correctness one. Fall back if the new stack misbehaves:
  sbatch --export=ALL,CONDA_ENV=repro_vllm,MAX_TASKS=2 hpc/run_hpc.slurm

The vLLM patches in run_hpc.slurm (NVML check, Qwen2 bnb mapping) are marker-guarded and
find nothing to patch on a fixed release, so they no-op here.
EOF
