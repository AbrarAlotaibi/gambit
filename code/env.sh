#!/usr/bin/env bash
# Central machine config. DEVICE-SPECIFIC paths + secrets live in a gitignored .env (loaded first,
# below); this committed file only provides portable fallbacks. REPO_ROOT auto-derives from here.
_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$_ENV_DIR}"

# ── Load device config + secrets from the gitignored .env (KEY=val; set -a auto-exports). Put your
#    machine's MODELS_DIR / VLLM_VENV / HF_HOME and all API keys here. Copy .env.example -> .env.
#    NEVER commit .env. Loaded BEFORE the fallbacks so .env wins.
#    EXCEPT over a GAMBIT_ experiment knob the caller already exported. hpc/run_hpc.slurm exports those
#    per arm and the runners it launches source this file, so a .env line would silently re-configure
#    the arm (an htf arm run as ladder, a pipeline arm's stages emptied). The caller's value is kept
#    and the clash printed -- on stdout, because every runner sources env.sh with 2>/dev/null. Not by
#    exiting: a sourced exit closes an interactive shell. Secrets (*_API_KEY) are not knobs.
_envsh_pinned=""
for _envsh_k in $(env | sed -n 's/^\(GAMBIT_[A-Za-z0-9_]*\)=.*/\1/p'); do
  case "$_envsh_k" in *_API_KEY) continue ;; esac
  eval "[ -n \"\${$_envsh_k+x}\" ]" || continue   # a GAMBIT_...= line inside some other value
  eval "_envsh_pin_$_envsh_k=\${$_envsh_k}"
  _envsh_pinned="$_envsh_pinned $_envsh_k"
done
set -a; [ -f "$REPO_ROOT/.env" ] && . "$REPO_ROOT/.env"; set +a
for _envsh_k in $_envsh_pinned; do
  eval "_envsh_was=\${_envsh_pin_$_envsh_k}; _envsh_now=\${$_envsh_k-}"
  if [ "$_envsh_now" != "$_envsh_was" ]; then
    printf "env.sh: WARNING: %s sets %s='%s' but the caller exported %s='%s'; keeping the caller's value\n" \
      "$REPO_ROOT/.env" "$_envsh_k" "$_envsh_now" "$_envsh_k" "$_envsh_was"
    eval "export $_envsh_k=\"\$_envsh_was\""
  fi
  unset "_envsh_pin_$_envsh_k"
done
unset _envsh_k _envsh_was _envsh_now _envsh_pinned

# ── Portable fallbacks — used only if .env (or your shell) didn't set them.
export MODELS_DIR="${MODELS_DIR:-$HOME/vllm_models}"   # where the served model dirs live (set in .env per device)
export VLLM_VENV="${VLLM_VENV:-$HOME/vllm_venv}"
export VLLM_BIN="${VLLM_BIN:-$VLLM_VENV/bin/vllm}"
export VLLM_MAX_CONCURRENT="${VLLM_MAX_CONCURRENT:-12}"  # client batch to vLLM servers (match max-num-seqs; was 8)
export CONDA_ENV="${CONDA_ENV:-safe-rlhf}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export GAMBIT_LOG_FORMAT="${GAMBIT_LOG_FORMAT:-json}"  # structured (JSON-lines) diagnostics for grep/jq
export DRIVER_SHIM="${DRIVER_SHIM:-/dev/null}"  # AWS: leave unset (DLAMI drivers); sourcing /dev/null is a no-op

# ── Legacy exllamav3 / TabbyAPI backend only (not needed for the vLLM backend). Set the real paths in .env.
export TABBY_DIR="${TABBY_DIR:-$HOME/tabbyAPI}"
export TABBY_PYTHON="${TABBY_PYTHON:-$TABBY_DIR/venv_py310/bin/python}"
