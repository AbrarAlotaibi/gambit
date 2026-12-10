#!/usr/bin/env bash
# vLLM serving env. On a clean box (AWS DLAMI) almost nothing is needed — the heavy pinning in the
# original was to work around THIS dev host's broken gcc-12 (no cc1plus), conda-CUDA conflict, and
# no-sudo driver state. None of that applies on a properly-provisioned box.
#
# L40S (Ada) is sm_89 — set the arch so JIT (if any) doesn't build for every gencode.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"   # RTX 3090 was 8.6; L40S/Ada = 8.9
#
# Defensive (optional): keep FlashInfer's JIT out of the hot path. On a clean CUDA toolchain you can
# delete these two and let vLLM pick its defaults; they cost nothing if kept.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
# export VLLM_ATTENTION_BACKEND=FLASH_ATTN   # uncomment only if FlashInfer build misbehaves
#
# THIS dev host: the default gcc-12 has no cc1plus, so any nvcc / FlashInfer JIT build dies with
# "gcc: fatal error: cannot execute 'cc1plus'" -> "nvcc fatal: Failed to preprocess host compiler
# properties" -> engine-core init fails (bit us 2026-06-26 cold-restarting the w4a16 servers after a
# gold swap). gcc-11 IS complete here; point the host compiler at it. (Verified: `nvcc -ccbin g++-11`
# compiles, bare `nvcc` fails.) Guarded on g++-11 existence so it's a no-op on a clean box.
if [ -x /usr/bin/g++-11 ]; then
  export CC="${CC:-/usr/bin/gcc-11}"
  export CXX="${CXX:-/usr/bin/g++-11}"
  export CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-11}"
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:--ccbin /usr/bin/g++-11}"
fi
