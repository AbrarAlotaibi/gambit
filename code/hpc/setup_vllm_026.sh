#!/bin/bash
# ==============================================================================
# Build a SECOND, separate vLLM venv (vLLM 0.26.0 / transformers 5.x) for the models vLLM 0.11.0
# cannot serve: Qwen3.5 (Qwen3_5ForConditionalGeneration) and Gemma 4 (Gemma4Unified...). It also
# carries peft + accelerate, so a Qwen3- or Qwen3.5-based student can be trained in it.
#
# IT DOES NOT REPLACE vllm_fast AND MUST NEVER SERVE AN EXISTING ROLE. Every GAMBIT role is its own
# HTTP server, so one arm can mix engines; but transformers 5 rebinds the Llama/Gemma/Qwen2
# tokenizers, so moving a role that already has measurements onto this venv is a silent instrument
# change (failure modes V11, V29). The GAMBIT process itself stays on vllm_fast.
#
# Every guard below answers a clause of failure mode V28 (e2e/failure_modes.py), written first:
#   - why 0.26.0: the newest vLLM inside the driver's window. Driver 575.51.03 caps CUDA at 12.9,
#     and vLLM 0.27.0+ pin torch builds that exist only for CUDA 13. 0.26.0 is the only 0.26 release.
#   - why NOT `pip install vllm==0.26.0`: neither its PyPI wheel nor PyPI's torch==2.11.0 is the CUDA
#     12.9 build. The +cu129 vLLM wheel is a GitHub release asset, torch 2.11.0+cu129 lives only on
#     download.pytorch.org. A CUDA-13 build here cannot initialise its kernels at all, which is the
#     symptom once misdiagnosed as a faulty GPU (see setup_vllm_fast.sh).
#   - why transformers==5.14.1: vLLM 0.26.0 requires >=5.5.3 with NO upper bound, so an unpinned
#     resolver takes the newest release of the day (5.24.1 on 2026-11-24). 5.14.1 (2026-07-16) is the
#     newest release before vLLM 0.26.0 shipped (2026-07-25), and is inside the window that serves
#     both qwen3_5 (floor 5.2.0) and gemma4_unified (floor 5.10.0).
#   - why the network probe: hpc/setup_vllm_fast.sh forces proxy.kfupm.edu.sa when none is set, and
#     on 2026-11-24 that proxy failed every request (curl 000) while direct access answered 200.
#
#   bash hpc/setup_vllm_026.sh             # build, on a login node (needs the internet; no GPU needed)
#   RESUME=1 bash hpc/setup_vllm_026.sh    # finish an interrupted build of THIS venv (see below)
#
# RESUME exists because the first build lost its GitHub download at 48%: the cluster pulls GitHub
# release assets at ~131 KB/s (PyTorch's index at ~1 MB/s), so the 519 MB wheel takes over an
# hour. A resume continues the partial download and re-runs the pip steps, which are idempotent. It
# is allowed only on a venv that has NO manifest, i.e. one that never verified; a verified venv is
# never reopened, and the shared vllm_fast is refused either way.
#
# It reads nothing from the Auto_LLM checkout, so it can run while arms are using that checkout.
# ==============================================================================
set -euo pipefail

VENV_DIR="${VENV_DIR:-/project/${USER}/venvs/vllm_026}"
SHARED_VENV="${SHARED_VENV:-/project/${USER}/venvs/vllm_fast}"
BASE_PY="${BASE_PY:-/project/${USER}/miniconda/envs/repro_vllm/bin/python}"
MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
WORK="${WORK:-/project/${USER}/venv_build}"

VLLM_VERSION="0.26.0"
VLLM_WHEEL_URL="https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
VLLM_WHEEL_FILE="vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
VLLM_WHEEL_SHA256="6ce4ca30616f0a35810391015622b197a7b8b267ed27f8716f0789db79ff578b"   # GitHub's published digest
TORCH_SPEC="torch==2.11.0+cu129"
TORCHVISION_SPEC="torchvision==0.26.0+cu129"
TORCH_INDEX="https://download.pytorch.org/whl/cu129"
TRANSFORMERS_SPEC="transformers==5.14.1"
PEFT_SPEC="peft==0.22.0"
ACCELERATE_SPEC="accelerate==1.16.0"
# torchcodec, explicitly and from the CUDA 12.9 index (V28): vLLM 0.26.0 requires torchcodec>=0.14 with
# no upper bound, and PyPI's newest (0.17.0) is a CUDA-13 build needing libnvrtc.so.13, which killed
# the engine at import on the GPU node (probe 2422701). 0.16.0+cu129 is the newest cu129 build on the
# index; torchcodec 0.14 to 0.17 all target torch 2.11.
TORCHCODEC_SPEC="torchcodec==0.16.0+cu129"
# REPRODUCE_FREEZE_OF=<a prior build's gambit_build_manifest.json>: constrain this build to that
# venv's recorded freeze (except torchcodec, pip and wheel), so a rebuild of a venv found broken
# changes only what was wrong; every remaining difference is recorded in the new manifest.
REPRODUCE_FREEZE_OF="${REPRODUCE_FREEZE_OF:-}"
# The staged models this venv exists to serve. Their architectures must be in the engine's registry.
MUST_SERVE=("Qwen3.5-9B-AWQ" "gemma-4-12B-it-qat-w4a16-ct")

log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 1; }

# ── refuse to touch the shared venv, or to build over anything ───────────────────────────────────
[ "$(readlink -f "$VENV_DIR" 2>/dev/null || echo "$VENV_DIR")" = "$(readlink -f "$SHARED_VENV")" ] \
    && die "VENV_DIR is the shared vllm_fast venv; this script never builds into it"
RESUMING=0
if [ -e "$VENV_DIR" ]; then
    [ "${RESUME:-0}" = "1" ] || die "$VENV_DIR already exists; this script never reuses or upgrades a venv (RESUME=1 finishes an UNVERIFIED build of it)"
    [ -e "$VENV_DIR/gambit_build_manifest.json" ] && die "$VENV_DIR has a build manifest, so it already verified; a verified venv is never reopened"
    [ -x "$VENV_DIR/bin/python" ] || die "$VENV_DIR has no python; it is not a venv this script can resume"
    RESUMING=1
fi
[ -x "$BASE_PY" ] || die "no interpreter at $BASE_PY (set BASE_PY=)"
mkdir -p "$WORK"
export TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR"
export PIP_NO_CACHE_DIR=1          # $HOME is small here; nothing is cached under it

# ── the network: direct first, then the proxy; say which ────────────────────────────────────────
reach(){ curl -s -m 20 -o /dev/null -w "%{http_code}" "$1" 2>/dev/null || true; }
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
NET_PATH=""
if [ "$(reach https://pypi.org/simple/)" = "200" ] && [ "$(reach "$TORCH_INDEX/")" = "200" ]; then
    NET_PATH="direct"
else
    export http_proxy="http://proxy.kfupm.edu.sa:80" https_proxy="http://proxy.kfupm.edu.sa:80"
    if [ "$(reach https://pypi.org/simple/)" = "200" ] && [ "$(reach "$TORCH_INDEX/")" = "200" ]; then
        NET_PATH="proxy $http_proxy"
    else
        die "neither direct access nor the proxy reaches PyPI and $TORCH_INDEX"
    fi
fi
log "network: $NET_PATH"

# ── fingerprint the shared venv BEFORE, so "untouched" is measured, not assumed ──────────────────
freeze_hash(){ "$1/bin/python" -m pip freeze --all 2>/dev/null | sort | sha256sum | cut -c1-16; }
SHARED_BEFORE="$(freeze_hash "$SHARED_VENV")"
log "vllm_fast freeze hash before: $SHARED_BEFORE"

# ── the venv ─────────────────────────────────────────────────────────────────────────────────────
if [ "$RESUMING" = "1" ]; then
    log "RESUMING an unverified build of $VENV_DIR (no manifest); pip steps below are idempotent"
else
    log "creating $VENV_DIR from $BASE_PY ($($BASE_PY -V 2>&1))"
    "$BASE_PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
# NOT setuptools: torch 2.11.0 requires setuptools<82, and on 2026-11-24 the resumed build's
# `--upgrade pip setuptools wheel` took it to 84.2.1 over an installed torch (pip printed the
# conflict and carried on). Whatever setuptools the venv starts with, the torch install settles it.
python -m pip install -q --upgrade pip wheel

# ── torch first, from the CUDA 12.9 index, by explicit local version ─────────────────────────────
CONSTRAINTS="$WORK/constraints_$(basename "$VENV_DIR").txt"
printf '%s\n%s\n%s\n%s\n' "$TORCH_SPEC" "$TORCHVISION_SPEC" "$TRANSFORMERS_SPEC" "$TORCHCODEC_SPEC" > "$CONSTRAINTS"
if [ -n "$REPRODUCE_FREEZE_OF" ]; then
    [ -s "$REPRODUCE_FREEZE_OF" ] || die "REPRODUCE_FREEZE_OF=$REPRODUCE_FREEZE_OF does not exist"
    python -I -B - "$REPRODUCE_FREEZE_OF" "$CONSTRAINTS" <<'PYEOF' || die "could not read the freeze to reproduce"
import json, re, sys
m = json.load(open(sys.argv[1]))
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
have = {norm(l.split("==", 1)[0]) for l in open(sys.argv[2]) if "==" in l}
skip = {"torchcodec", "pip", "wheel"} | have
lines = [l for l in m["freeze"] if "==" in l and norm(l.split("==", 1)[0]) not in skip]
open(sys.argv[2], "a").write("".join(l + "\n" for l in lines))
print("  constrained to %d versions from %s (freeze %s)" % (len(lines), sys.argv[1], m.get("freeze_sha16")))
PYEOF
fi
log "installing $TORCH_SPEC $TORCHVISION_SPEC $TORCHCODEC_SPEC from $TORCH_INDEX"
python -m pip install -q "$TORCH_SPEC" "$TORCHVISION_SPEC" "$TORCHCODEC_SPEC" -c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX"

# ── vLLM from its +cu129 release asset, checked against the published digest ─────────────────────
WHEEL="$WORK/$VLLM_WHEEL_FILE"
if [ ! -s "$WHEEL" ]; then
    # Resumable (-C -), retried, and each attempt bounded at an hour: GitHub assets arrive here at
    # ~131 KB/s, so the whole wheel needs ~66 min and a single 30-min cap cannot finish it.
    got=0
    for attempt in 1 2 3 4 5; do
        have=$(stat -c %s "$WHEEL.part" 2>/dev/null || echo 0)
        log "downloading the +cu129 vLLM wheel, attempt $attempt, resuming from $have bytes"
        if curl -sSL -C - -m 3600 -o "$WHEEL.part" "$VLLM_WHEEL_URL"; then got=1; break; fi
        sleep 15
    done
    [ "$got" = "1" ] || die "the vLLM wheel did not download after 5 attempts; $(stat -c %s "$WHEEL.part" 2>/dev/null || echo 0) bytes kept in $WHEEL.part for the next RESUME=1"
    mv "$WHEEL.part" "$WHEEL"
fi
[ -s "$WHEEL" ] || die "no vLLM wheel at $WHEEL"
GOT_SHA="$(sha256sum "$WHEEL" | cut -d' ' -f1)"
if [ "$GOT_SHA" != "$VLLM_WHEEL_SHA256" ]; then
    # Set aside, not deleted, so a resume downloads afresh instead of re-failing on the same file.
    mv "$WHEEL" "$WHEEL.bad-sha-$GOT_SHA"
    die "vLLM wheel sha256 $GOT_SHA != published $VLLM_WHEEL_SHA256 (moved to $WHEEL.bad-sha-$GOT_SHA)"
fi
log "vLLM wheel sha256 matches GitHub's published digest"
log "installing vLLM $VLLM_VERSION (+cu129) with $TRANSFORMERS_SPEC, torch held by constraints"
python -m pip install -q "$WHEEL" "$TRANSFORMERS_SPEC" -c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX"

# ── training libraries, forbidden from moving anything above ─────────────────────────────────────
printf '%s\n' "vllm==${VLLM_VERSION}+cu129" >> "$CONSTRAINTS"
log "installing $PEFT_SPEC $ACCELERATE_SPEC under constraints"
python -m pip install -q "$PEFT_SPEC" "$ACCELERATE_SPEC" -c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX"

# ── verify, and write the manifest ───────────────────────────────────────────────────────────────
log "verifying"
MANIFEST="$VENV_DIR/gambit_build_manifest.json"
# The verify status is CAPTURED, not left to set -e: the vllm_fast hash below must run either way.
VERIFY_RC=0
VLLM_WHEEL_URL="$VLLM_WHEEL_URL" VLLM_WHEEL_SHA256="$VLLM_WHEEL_SHA256" NET_PATH="$NET_PATH" \
MODELS_DIR="$MODELS_DIR" MUST_SERVE="${MUST_SERVE[*]}" MANIFEST="$MANIFEST" \
WANT_VLLM="$VLLM_VERSION" WANT_TRANSFORMERS="${TRANSFORMERS_SPEC#*==}" \
WANT_PEFT="${PEFT_SPEC#*==}" WANT_ACCELERATE="${ACCELERATE_SPEC#*==}" \
WANT_TORCHCODEC="${TORCHCODEC_SPEC#*==}" REPRODUCE_FREEZE_OF="$REPRODUCE_FREEZE_OF" \
python - <<'PYEOF' || VERIFY_RC=$?
import hashlib, importlib, json, os, platform, socket, subprocess, sys, time
bad = []
ver = {}
for m in ("vllm", "torch", "torchvision", "transformers", "peft", "accelerate"):
    try:
        ver[m] = importlib.import_module(m).__version__
        print("  OK   %-13s %s" % (m, ver[m]))
    except Exception as exc:                                    # noqa: BLE001
        bad.append("import %s: %s: %s" % (m, type(exc).__name__, exc))
import torch
cuda = torch.version.cuda or ""
print("  torch built for CUDA", cuda)
major, minor = (int(x) for x in (cuda.split(".") + ["0", "0"])[:2]) if cuda else (0, 0)
if not (major == 12 and minor <= 9):
    bad.append("torch is built for CUDA %r; the 575 driver runs 12.x up to 12.9 only" % cuda)
for m, want in (("vllm", os.environ["WANT_VLLM"]), ("transformers", os.environ["WANT_TRANSFORMERS"]),
                ("peft", os.environ["WANT_PEFT"]), ("accelerate", os.environ["WANT_ACCELERATE"])):
    if not ver.get(m, "").startswith(want):
        bad.append("%s is %r, wanted %s" % (m, ver.get(m), want))
# The dependency set must be consistent: pip PRINTS a conflict and carries on (setuptools 84.2.1 over
# torch's <82 on 2026-11-24), so only this check makes one fail the build.
pc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
print("  pip check rc=%d: %s" % (pc.returncode, (pc.stdout or pc.stderr).strip()[:300]))
if pc.returncode != 0:
    bad.append("pip check: %s" % (pc.stdout or pc.stderr).strip()[:500])
# No binary in the venv may link a CUDA-13 runtime library (V28). The first build passed here and died
# at import on the GPU node: torchcodec 0.17.0 links libcudart.so.13 / libnvrtc.so.13, which the LOGIN
# node resolves from its CUDA 13.4 toolkit (ld.so.conf.d/987_cuda-13.conf) and the GPU nodes cannot.
# So an import here proves nothing about this class; reading every library's NEEDED entries does.
import importlib.metadata as md, re as _re, sysconfig
try:
    ver["torchcodec"] = md.version("torchcodec")
except md.PackageNotFoundError:
    ver["torchcodec"] = None
if ver["torchcodec"] != os.environ["WANT_TORCHCODEC"]:
    bad.append("torchcodec is %r, wanted %s (the CUDA 12.9 build)" % (ver["torchcodec"], os.environ["WANT_TORCHCODEC"]))
# A package is an offender when it links CUDA-13 runtime libraries and has NO CUDA-12 build beside them.
# Multi-variant packages (bitsandbytes ships libbitsandbytes_cuda1XX.so for several CUDAs and loads the
# one torch runs) carry a CUDA-13 file harmlessly: the control on vllm_fast, which serves on these GPU
# nodes daily, flagged bitsandbytes under the first, per-file rule.
CUDA_RT = _re.compile(r"\b(lib(?:cudart|nvrtc|cublas|cublasLt|cufft|curand|cusparse|cusolver|nvJitLink|nvjpeg|npp\w*)\.so\.(\d+))")
per_pkg, scanned = {}, 0
site = sysconfig.get_paths()["purelib"]
for root, _, files in os.walk(site):
    for fn in files:
        if ".so" not in fn:
            continue
        p = os.path.join(root, fn)
        if os.path.islink(p):
            continue
        r = subprocess.run(["readelf", "-d", p], capture_output=True, text=True)
        scanned += 1
        pkg = os.path.relpath(p, site).split(os.sep)[0]
        for m in CUDA_RT.finditer(r.stdout):
            major = int(m.group(2))
            if major >= 12:
                per_pkg.setdefault(pkg, {"cuda12": 0, "cuda13plus": set()})
                if major == 12:
                    per_pkg[pkg]["cuda12"] += 1
                else:
                    per_pkg[pkg]["cuda13plus"].add(m.group(1))
cuda_links = {k: sorted(v["cuda13plus"]) for k, v in per_pkg.items() if v["cuda13plus"] and not v["cuda12"]}
multi_variant = sorted(k for k, v in per_pkg.items() if v["cuda13plus"] and v["cuda12"])
print("  shared libraries scanned for CUDA-13 links: %d; offenders %s; multi-variant (harmless) %s"
      % (scanned, sorted(cuda_links), multi_variant))
if not scanned:
    bad.append("no shared library could be scanned (is readelf installed?)")
if cuda_links:
    bad.append("packages built only for CUDA 13, which the 575 driver's GPU nodes cannot load: %s" % sorted(cuda_links))
# The engine's start-up import chain: catches what DOES fail on the login node (not the CUDA-13 class).
imp = subprocess.run([sys.executable, "-c", "import vllm.multimodal.video, vllm.entrypoints.openai.api_server"],
                     capture_output=True, text=True, timeout=900)
startup_import = "ok" if imp.returncode == 0 else (imp.stderr.strip().splitlines() or ["rc=%d" % imp.returncode])[-1][:300]
print("  engine start-up import chain:", startup_import)
if imp.returncode != 0:
    bad.append("the engine's start-up imports fail: %s" % startup_import)
# The architectures this venv exists for must be registered, read from the staged models themselves.
from vllm import ModelRegistry
archs = set(ModelRegistry.get_supported_archs())
served = {}
for name in os.environ["MUST_SERVE"].split():
    d = os.path.join(os.environ["MODELS_DIR"], name)
    try:
        cfg = json.load(open(os.path.join(d, "config.json")))
    except Exception as exc:                                    # noqa: BLE001
        bad.append("cannot read %s/config.json: %s" % (name, exc)); continue
    want = cfg.get("architectures") or []
    ok = bool(want) and all(a in archs for a in want)
    served[name] = {"architectures": want, "registered": ok}
    print("  %-4s %-34s %s" % ("OK" if ok else "FAIL", name, want))
    if not ok:
        bad.append("%s needs %s, not in vLLM %s's registry" % (name, want, ver.get("vllm")))
    # transformers must resolve the config, and a tokenizer OR a processor (no weights are loaded).
    # Gemma 4 registers a Processor and never a tokenizer, so AutoTokenizer alone would fail a
    # model the engine serves through its processor; only both failing is a problem.
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    try:
        AutoConfig.from_pretrained(d)
    except Exception as exc:                                    # noqa: BLE001
        bad.append("transformers cannot read %s's config: %s: %s" % (name, type(exc).__name__, str(exc)[:160]))
    errs = []
    for label, loader in (("tokenizer", AutoTokenizer), ("processor", AutoProcessor)):
        try:
            loader.from_pretrained(d)
            served[name]["text_frontend"] = label
            break
        except Exception as exc:                                # noqa: BLE001
            errs.append("%s: %s: %s" % (label, type(exc).__name__, str(exc)[:120]))
    else:
        served[name]["text_frontend"] = "; ".join(errs)
        bad.append("transformers resolves neither a tokenizer nor a processor for %s: %s" % (name, errs))
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
reproduces = None
if os.environ.get("REPRODUCE_FREEZE_OF"):
    prior = json.load(open(os.environ["REPRODUCE_FREEZE_OF"]))
    a, b = set(prior.get("freeze") or []), {l for l in freeze.split("\n") if l}
    reproduces = {"of": os.environ["REPRODUCE_FREEZE_OF"], "prior_freeze_sha16": prior.get("freeze_sha16"),
                  "only_in_prior": sorted(a - b), "only_here": sorted(b - a)}
    print("  differs from the reproduced freeze: removed %s, added %s" % (reproduces["only_in_prior"], reproduces["only_here"]))
manifest = {
    "contract": "gambit-venv-build-v1", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "host": socket.gethostname(), "python": platform.python_version(), "network": os.environ["NET_PATH"],
    "versions": ver, "torch_cuda": cuda, "engine_startup_import": startup_import, "reproduces": reproduces,
    "cuda13_only_packages": cuda_links, "cuda_multi_variant_packages": multi_variant, "shared_libraries_scanned": scanned,
    "vllm_wheel": {"url": os.environ["VLLM_WHEEL_URL"], "sha256": os.environ["VLLM_WHEEL_SHA256"]},
    "must_serve": served, "freeze_sha16": hashlib.sha256("\n".join(sorted(freeze.split("\n"))).encode()).hexdigest()[:16],
    "freeze": sorted(l for l in freeze.split("\n") if l), "problems": bad,
    "never_serve_existing_roles": "transformers 5 rebinds Llama/Gemma/Qwen2 tokenizers: failure modes V11, V29",
}
json.dump(manifest, open(os.environ["MANIFEST"], "w"), indent=2)
print("  manifest:", os.environ["MANIFEST"])
if bad:
    print("\n  PROBLEMS:"); [print("   -", b) for b in bad]
    sys.exit(1)
print("  BUILD_VERIFIED")
PYEOF

# ── the shared venv must be byte-for-byte as it was ──────────────────────────────────────────────
SHARED_AFTER="$(freeze_hash "$SHARED_VENV")"
log "vllm_fast freeze hash after:  $SHARED_AFTER"
[ "$SHARED_BEFORE" = "$SHARED_AFTER" ] || die "vllm_fast CHANGED during this build ($SHARED_BEFORE -> $SHARED_AFTER)"
log "vllm_fast untouched"
[ "$VERIFY_RC" -eq 0 ] || die "$VENV_DIR was built but FAILED verification (see PROBLEMS above and $MANIFEST); do not serve from it"
log "DONE: $VENV_DIR verified"
