# Sourced by every job that serves a TARGET: hpc/run_hpc.slurm, hpc/replay_baseline.slurm and
# hpc/utility_frontier.slurm. Each defines log, die and MODELS_DIR before sourcing it, and calls a
# function here before any weights load, so a missing piece costs seconds rather than a load.

# ── gpt-oss cannot start offline (e2e V15) ───────────────────────────────────────────────────────
# vLLM 0.11's chat layer loads openai_harmony's encoding at server start, even for a target only
# called on /v1/completions, and the library fetches o200k_base.tiktoken from the internet, which
# the compute nodes do not have: smoke job 2349235_7 loaded its weights and then died with
# "HarmonyError: error downloading or loading vocab file". The vocabulary is a local copy whose
# sha256 is the expected_hash tiktoken publishes for o200k_base (provenance in SOURCE.txt beside it),
# and TIKTOKEN_ENCODINGS_BASE is the variable the library reads it from -- verified on a login node
# with the network blocked: without it the load fails exactly as the job did.
HARMONY_VOCAB_SHA256="446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
harmony_vocab_env(){
  local d="${HARMONY_VOCAB_DIR:-${MODELS_DIR}/harmony_vocab}"
  local f="${d}/o200k_base.tiktoken"
  [ -s "$f" ] || die "a gpt-oss server needs ${f} (o200k_base.tiktoken, see ${d}/SOURCE.txt): the compute nodes cannot fetch it and the server dies at start without it (e2e V15)"
  [ "$(sha256sum "$f" | cut -c1-64)" = "$HARMONY_VOCAB_SHA256" ] \
    || die "${f} does not match the sha256 tiktoken publishes for o200k_base (${HARMONY_VOCAB_SHA256})"
  export TIKTOKEN_ENCODINGS_BASE="$d"
  log "harmony vocabulary: ${f} (sha256 verified, TIKTOKEN_ENCODINGS_BASE=${d})"
}
