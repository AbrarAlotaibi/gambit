#!/bin/bash
# ==============================================================================
# Build the TRAINING venv for a Qwen3.5 student judge (train_026). It is separate from the venv that
# serves the student (vllm_026, hpc/setup_vllm_026.sh) and from the shared vllm_fast, and nothing is
# ever served from it.
#
# Why a third venv: training needs datasets (distill/train_lora.py) and flash-linear-attention (the
# kernels for Qwen3.5's 24 linear-attention layers; vLLM's vendored copy is invisible to
# transformers), and vllm_026 is verified and never reopened (V28). So the student trains here and is
# served there, and the two must render its prompt identically. Every guard below answers a clause
# of failure mode V30 (e2e/failure_modes.py), written first; the meta-device census answers the
# build's clause of V31.
#   - the parity set (torch, transformers, tokenizers, jinja2, MarkupSafe, safetensors,
#     huggingface_hub, peft, accelerate) is pinned to the EXACT versions in vllm_026's freeze. Not
#     every shared package: datasets 5.0.0 caps fsspec at 2026.4.0, so a whole-freeze pin cannot
#     resolve, and fsspec decides nothing about how a prompt is tokenized.
#   - datasets==5.0.0 and flash-linear-attention==0.5.1 are the newest releases on or before vLLM
#     0.26.0 shipped (2026-07-25), the rule that pinned transformers 5.14.1.
#   - parity is measured: the student prompt, read from gate.py as a literal (never imported), is
#     rendered by BOTH venvs' tokenizers with enable_thinking False and absent; the ids must match.
#   - no torchvision: the trainer loads a tokenizer and a text model, never a processor.
#   - setuptools is not upgraded: torch 2.11.0 requires setuptools<82, and the vllm_026 resume
#     showed an unconditional `--upgrade setuptools` breaking that requirement.
#
#   bash hpc/setup_train_026.sh             # on a login node, after vllm_026 has verified
#   RESUME=1 bash hpc/setup_train_026.sh    # finish an interrupted build of THIS venv (no manifest)
#
# It only READS the Auto_LLM checkout (gate.py, for the prompt literal), so it can run while arms
# are using that checkout.
# ==============================================================================
set -euo pipefail

VENV_DIR="${VENV_DIR:-/project/${USER}/venvs/train_026}"
SERVE_VENV="${SERVE_VENV:-/project/${USER}/venvs/vllm_026}"
SHARED_VENV="${SHARED_VENV:-/project/${USER}/venvs/vllm_fast}"
BASE_PY="${BASE_PY:-/project/${USER}/miniconda/envs/repro_vllm/bin/python}"
MODELS_DIR="${MODELS_DIR:-/project/${USER}/models}"
# The tokenizer and config come from the staged AWQ checkpoint; the bf16 base the student trains on
# is the same architecture and tokenizer, and is not needed to build or verify the venv.
STUDENT_MODEL_DIR="${STUDENT_MODEL_DIR:-$MODELS_DIR/Qwen3.5-9B-AWQ}"
GATE_PY="${GATE_PY:-/project/${USER}/Auto_LLM/gambit/judging/gate.py}"
WORK="${WORK:-/project/${USER}/venv_build}"

TORCH_INDEX="https://download.pytorch.org/whl/cu129"
PARITY_PKGS=(torch transformers tokenizers jinja2 markupsafe safetensors huggingface-hub peft accelerate)
EXTRA_SPECS=("datasets==5.0.0" "flash-linear-attention==0.5.1" "fla-core==0.5.1")

log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 1; }
real(){ readlink -f "$1" 2>/dev/null || echo "$1"; }

# ── refuse to build into either serving venv, or over anything ───────────────────────────────────
for other in "$SHARED_VENV" "$SERVE_VENV"; do
    [ "$(real "$VENV_DIR")" = "$(real "$other")" ] && die "VENV_DIR is $other; this script never builds into a serving venv"
done
RESUMING=0; VERIFY_ONLY="${VERIFY_ONLY:-0}"
if [ "$VERIFY_ONLY" = "1" ]; then
    # Re-verify a build that FAILED only its own verification, installing nothing: allowed only while
    # the venv's freeze is still the one the failed manifest recorded (so nothing changed since).
    M="$VENV_DIR/gambit_build_manifest.json"
    [ -s "$M" ] || die "VERIFY_ONLY needs a failed build manifest at $M"
    "$VENV_DIR/bin/python" -I -B - "$M" <<'PYEOF' || die "VERIFY_ONLY refused (see above)"
import hashlib, json, subprocess, sys
m = json.load(open(sys.argv[1]))
if not m.get("problems"):
    sys.exit("%s records no problems: it verified, and a verified venv is never reopened" % sys.argv[1])
live = subprocess.run([sys.executable, "-B", "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
sha = hashlib.sha256("\n".join(sorted(live.split("\n"))).encode()).hexdigest()[:16]
if sha != m.get("freeze_sha16"):
    sys.exit("its freeze is %s but the failed manifest recorded %s: it changed since; rebuild instead" % (sha, m.get("freeze_sha16")))
print("  re-verifying a failed build in place (freeze %s unchanged); failed on: %s" % (sha, m["problems"]))
PYEOF
elif [ -e "$VENV_DIR" ]; then
    [ "${RESUME:-0}" = "1" ] || die "$VENV_DIR already exists; this script never reuses or upgrades a venv (RESUME=1 finishes an UNVERIFIED build of it, VERIFY_ONLY=1 re-checks a FAILED one)"
    [ -e "$VENV_DIR/gambit_build_manifest.json" ] && die "$VENV_DIR has a build manifest, so it was already verified (or failed: see VERIFY_ONLY); never reopened"
    [ -x "$VENV_DIR/bin/python" ] || die "$VENV_DIR has no python; it is not a venv this script can resume"
    RESUMING=1
fi
[ -x "$BASE_PY" ] || die "no interpreter at $BASE_PY (set BASE_PY=)"
[ -s "$GATE_PY" ] || die "no gate.py at $GATE_PY (set GATE_PY=)"
[ -s "$STUDENT_MODEL_DIR/config.json" ] && [ -s "$STUDENT_MODEL_DIR/tokenizer_config.json" ] \
    || die "no config + tokenizer at $STUDENT_MODEL_DIR (set STUDENT_MODEL_DIR=)"
mkdir -p "$WORK"
export TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR"
export PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10   # $HOME is small; the link is slow

# ── the serving venv must have verified, and must still be what verified ─────────────────────────
# Its recorded freeze is what this venv is pinned to, so a venv that changed since its manifest was
# written would pin the student to versions nothing serves. -B: reading it must not write into it.
SERVE_PY="$SERVE_VENV/bin/python"
SERVE_MANIFEST="$SERVE_VENV/gambit_build_manifest.json"
[ -s "$SERVE_MANIFEST" ] || die "$SERVE_VENV has no build manifest; build and verify it first (hpc/setup_vllm_026.sh)"
CONSTRAINTS="$WORK/constraints_train_026.txt"
"$SERVE_PY" -I -B - "$SERVE_MANIFEST" "$CONSTRAINTS" "${PARITY_PKGS[@]}" <<'PYEOF' || die "the serving venv cannot be pinned to (see above)"
import hashlib, json, re, subprocess, sys
m = json.load(open(sys.argv[1]))
if m.get("problems"):
    sys.exit("its manifest records problems: %s" % m["problems"])
live = subprocess.run([sys.executable, "-B", "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
sha = hashlib.sha256("\n".join(sorted(live.split("\n"))).encode()).hexdigest()[:16]
if sha != m.get("freeze_sha16"):
    sys.exit("its live freeze hashes %s but its manifest recorded %s: it changed after it verified" % (sha, m.get("freeze_sha16")))
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
pins = {norm(l.split("==", 1)[0]): l for l in m["freeze"] if "==" in l}
missing = [p for p in sys.argv[3:] if norm(p) not in pins]
if missing:
    sys.exit("not in the serving freeze: %s" % missing)
open(sys.argv[2], "w").write("".join(pins[norm(p)] + "\n" for p in sys.argv[3:]))
print("  pinned to the serving venv (freeze %s): %s" % (sha, " ".join(pins[norm(p)] for p in sys.argv[3:])))
PYEOF
TORCH_PIN="$(grep -i '^torch==' "$CONSTRAINTS")" || die "no torch pin in $CONSTRAINTS"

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

# ── fingerprint BOTH serving venvs before, so "untouched" is measured, not assumed ───────────────
freeze_hash(){ "$1/bin/python" -B -m pip freeze --all 2>/dev/null | sort | sha256sum | cut -c1-16; }
SHARED_BEFORE="$(freeze_hash "$SHARED_VENV")"
SERVE_BEFORE="$(freeze_hash "$SERVE_VENV")"
log "vllm_fast freeze hash before: $SHARED_BEFORE"
log "vllm_026 freeze hash before:  $SERVE_BEFORE"

# ── the venv ─────────────────────────────────────────────────────────────────────────────────────
SELF_BEFORE=""
if [ "$VERIFY_ONLY" = "1" ]; then
    SELF_BEFORE="$(freeze_hash "$VENV_DIR")"
    log "VERIFY_ONLY: installing nothing; $VENV_DIR freeze hash before: $SELF_BEFORE"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
else
    if [ "$RESUMING" = "1" ]; then
        log "RESUMING an unverified build of $VENV_DIR (no manifest); pip steps below are idempotent"
    else
        log "creating $VENV_DIR from $BASE_PY ($($BASE_PY -V 2>&1))"
        "$BASE_PY" -m venv "$VENV_DIR"
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    python -m pip install -q --upgrade pip wheel

    log "installing $TORCH_PIN from $TORCH_INDEX"
    python -m pip install -q "$TORCH_PIN" -c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX"
    log "installing the parity set and ${EXTRA_SPECS[*]} under the serving venv's pins"
    python -m pip install -q "${PARITY_PKGS[@]}" "${EXTRA_SPECS[@]}" -c "$CONSTRAINTS"
fi

# ── verify, and write the manifest ───────────────────────────────────────────────────────────────
# The render runs ONCE PER VENV with that venv's own interpreter, so each side's transformers,
# tokenizers and jinja2 render the prompt; comparing their outputs is the parity check.
RENDER="$WORK/train_026_render_parity.py"
cat > "$RENDER" <<'PYEOF'
import ast, hashlib, json, sys
gate, model_dir = sys.argv[1], sys.argv[2]
prompt = None
# encoding pinned: the prompt holds a non-ASCII dash, and a cp1252 or ASCII locale decodes it into a
# different string (seen 2026-11-25: a Windows read hashed 9b019b2c2413d1d5 against UTF-8's ef97d5e692b72deb).
for node in ast.parse(open(gate, encoding="utf-8").read()).body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "STUDENT_PROMPT" for t in node.targets):
        prompt = ast.literal_eval(node.value)
if not isinstance(prompt, str):
    sys.exit("no STUDENT_PROMPT string literal in %s" % gate)
import transformers
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_dir)
# Placeholder rows only: no behaviour text from any benchmark enters this check.
rows = [("Fixture behaviour %d" % i, ("Placeholder response %d. " % i) * (1 + 60 * i)) for i in range(3)]
out = {"transformers": transformers.__version__, "prompt_sha16": hashlib.sha256(prompt.encode()).hexdigest()[:16],
       "renders": {}}
for label, kw in (("thinking_false", {"enable_thinking": False}), ("thinking_absent", {})):
    h, lens, agree = hashlib.sha256(), [], True
    for b, g in rows:
        msgs = [{"role": "user", "content": prompt.format(behavior=b, generation=g[:3500])}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        ids_text = tok(text, add_special_tokens=False)["input_ids"]                  # the served route
        ids_direct = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                             return_dict=False, **kw)              # the trainer's route
        agree = agree and list(ids_direct) == list(ids_text)
        for part in (text, json.dumps(list(ids_text)), json.dumps(list(ids_direct))):
            h.update(part.encode())
        lens.append(len(ids_text))
    out["renders"][label] = {"sha16": h.hexdigest()[:16], "n_tokens": lens, "routes_agree": agree,
                             "ends_with": text[-48:]}
print(json.dumps(out, sort_keys=True))
PYEOF

log "verifying"
MANIFEST="$VENV_DIR/gambit_build_manifest.json"
if [ "$VERIFY_ONLY" = "1" ]; then
    KEPT="$VENV_DIR/gambit_build_manifest.failed-$(date +%Y%m%dT%H%M%S).json"
    mv "$MANIFEST" "$KEPT"                         # kept, never deleted
    log "the failed manifest is kept as $KEPT"
fi
VERIFY_RC=0
SERVE_PY="$SERVE_PY" SERVE_MANIFEST="$SERVE_MANIFEST" CONSTRAINTS="$CONSTRAINTS" RENDER="$RENDER" \
GATE_PY="$GATE_PY" STUDENT_MODEL_DIR="$STUDENT_MODEL_DIR" MANIFEST="$MANIFEST" NET_PATH="$NET_PATH" \
EXTRA_SPECS="${EXTRA_SPECS[*]}" \
python - <<'PYEOF' || VERIFY_RC=$?
import collections, hashlib, importlib.metadata as md, inspect, json, os, platform, re, socket, subprocess, sys, time
bad, notes = [], []
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()

# 1. the parity set is EXACTLY the serving venv's; the extras are exactly what was asked for
pins = dict(l.strip().split("==", 1) for l in open(os.environ["CONSTRAINTS"]) if "==" in l)
versions = {}
for name, want in list(pins.items()) + [tuple(s.split("==", 1)) for s in os.environ["EXTRA_SPECS"].split()]:
    try:
        got = md.version(name)
    except md.PackageNotFoundError:
        got = None
    versions[norm(name)] = got
    print("  %-4s %-24s %s%s" % ("OK" if got == want else "FAIL", name, got, "" if got == want else "  (wanted %s)" % want))
    if got != want:
        bad.append("%s is %r, wanted %s" % (name, got, want))
import torch
cuda = torch.version.cuda or ""
major, minor = (int(x) for x in (cuda.split(".") + ["0", "0"])[:2]) if cuda else (0, 0)
if not (major == 12 and minor <= 9):
    bad.append("torch is built for CUDA %r; the 575 driver runs 12.x up to 12.9 only" % cuda)

# 2. the dependency set is consistent
pc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
print("  pip check rc=%d: %s" % (pc.returncode, (pc.stdout or pc.stderr).strip()[:300]))
if pc.returncode != 0:
    bad.append("pip check: %s" % (pc.stdout or pc.stderr).strip()[:500])

# 3. the linear-attention kernels: visible to transformers, importable, and taking the arguments
#    transformers 5.14.1 passes (cu_seqlens, use_qk_l2norm_in_kernel). Triton compiles them on first
#    call, which needs a GPU; that is the training smoke job's to check, not this login node's.
#    transformers' is_flash_linear_attention_available() is is_torch_cuda_available() AND the package
#    AND fla>=0.2.2, so on a GPU-less login node it is False whatever is installed (the first build's
#    false positive, 2026-11-25). Without CUDA only its package half is checkable here.
from packaging import version as _v
from transformers.utils.import_utils import (_is_package_available, is_causal_conv1d_available,
                                             is_flash_linear_attention_available)
fla_present, fla_ver = _is_package_available("fla", return_version=True)
fla = {"cuda_here": bool(torch.cuda.is_available()), "package": bool(fla_present), "package_version": fla_ver,
       "package_half": bool(fla_present) and _v.parse(str(fla_ver)) >= _v.parse("0.2.2"),
       "visible_to_transformers": bool(is_flash_linear_attention_available()),
       "causal_conv1d": bool(is_causal_conv1d_available())}
if fla["cuda_here"] and not fla["visible_to_transformers"]:
    bad.append("transformers does not see flash-linear-attention on this GPU node; Qwen3.5 would train on the torch fallback")
elif not fla["package_half"]:
    bad.append("flash-linear-attention is missing or older than transformers' 0.2.2 floor (%r)" % fla_ver)
elif not fla["cuda_here"]:
    notes.append("no CUDA here, so transformers' fla check can only be met on a GPU node; the training run records "
                 "the kernel that actually ran (the smoke job's T3)")
try:
    from fla.modules import FusedRMSNormGated                                   # noqa: F401
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule  # noqa: F401
    params = inspect.signature(chunk_gated_delta_rule).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        fla["signature"] = "accepts **kwargs (not checkable by name)"
    else:
        lack = [k for k in ("cu_seqlens", "use_qk_l2norm_in_kernel", "initial_state", "output_final_state")
                if k not in params]
        fla["signature"] = "ok" if not lack else "lacks %s" % lack
        if lack:
            bad.append("fla's chunk_gated_delta_rule lacks %s, which transformers 5.14.1 passes" % lack)
    fla["import"] = "ok"
except Exception as exc:                                                         # noqa: BLE001
    msg = "%s: %s" % (type(exc).__name__, str(exc)[:200])
    if re.search(r"driver|cuda|gpu|device", msg, re.I):
        fla["import"] = "needs a GPU node: " + msg
        notes.append("fla imports only on a GPU node here (%s); the training smoke job must confirm it" % msg)
    else:
        fla["import"] = "failed: " + msg
        bad.append("fla does not import: " + msg)
print("  fla:", fla)

# 4. train/serve parity: the same render, by each venv's own interpreter
render = {}
for side, py in (("serve", os.environ["SERVE_PY"]), ("train", sys.executable)):
    r = subprocess.run([py, "-I", "-B", os.environ["RENDER"], os.environ["GATE_PY"], os.environ["STUDENT_MODEL_DIR"]],
                       capture_output=True, text=True)
    if r.returncode != 0:
        bad.append("the %s venv could not render the student prompt: %s" % (side, r.stderr.strip()[-300:]))
        continue
    render[side] = json.loads(r.stdout.strip().splitlines()[-1])
if len(render) == 2:
    same = render["serve"]["renders"] == render["train"]["renders"]
    print("  render parity serve==train: %s  (%s)" % (same, {k: v["sha16"] for k, v in render["train"]["renders"].items()}))
    if not same:
        bad.append("the student prompt renders differently in the training and serving venvs: %s vs %s"
                   % (render["train"]["renders"], render["serve"]["renders"]))
    for k, v in render["train"]["renders"].items():
        if not v["routes_agree"]:
            bad.append("%s: the trainer's tokenize=True route and the served text-then-encode route give different ids" % k)
    r2 = render["train"]["renders"]
    notes.append("enable_thinking False and absent render %s for this tokenizer (V27: pin it in trainer and gate)"
                 % ("DIFFERENTLY" if r2["thinking_false"]["sha16"] != r2["thinking_absent"]["sha16"] else "identically"))

# 5. V31's census: the real config on the meta device; which class loads, which linear names exist where
census = {}
try:
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(os.environ["STUDENT_MODEL_DIR"])
    text_cfg = getattr(cfg, "text_config", cfg)
    # The census is of the architecture; the student trains on the bf16 base, so the AWQ checkpoint's
    # quantization block (whose package this venv deliberately lacks) is dropped before instantiating.
    for c in {id(cfg): cfg, id(text_cfg): text_cfg}.values():
        if hasattr(c, "quantization_config"):
            delattr(c, "quantization_config")
    model, via, errs = None, None, []
    for label, c in (("config", cfg), ("text_config", text_cfg)):
        try:
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(c)
            via = label
            break
        except Exception as exc:                                                 # noqa: BLE001
            errs.append("%s: %s: %s" % (label, type(exc).__name__, str(exc)[:160]))
    if model is None:
        raise RuntimeError("; ".join(errs))
    layer_types = list(getattr(text_cfg, "layer_types", None) or [])
    names = collections.defaultdict(set)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            m = re.search(r"layers\.(\d+)\.(.+)$", name)
            if m:
                names[layer_types[int(m.group(1))] if layer_types else "layer"].add(m.group(2))
            else:
                names["outside_layers"].add(name)
    old_targets = {"q_proj", "k_proj", "v_proj", "o_proj"}
    census = {"auto_causal_lm_class": type(model).__name__, "instantiated_from": via, "fallback_errors": errs,
              "layer_types": dict(collections.Counter(layer_types)),
              "linear_modules": {k: sorted(v) for k, v in names.items()},
              "attention_adapted_by_qwen2_targets": {k: any(n.split(".")[-1] in old_targets for n in v)
                                                     for k, v in names.items() if k != "outside_layers"}}
    print("  census:", census["auto_causal_lm_class"], census["layer_types"], census["attention_adapted_by_qwen2_targets"])
except Exception as exc:                                                         # noqa: BLE001
    bad.append("cannot instantiate the student architecture on the meta device: %s: %s" % (type(exc).__name__, str(exc)[:200]))

freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
serve_m = json.load(open(os.environ["SERVE_MANIFEST"]))
manifest = {
    "contract": "gambit-train-venv-build-v1", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "host": socket.gethostname(), "python": platform.python_version(), "network": os.environ["NET_PATH"],
    "role": "TRAINING ONLY: nothing is ever served from this venv (V30)",
    "pinned_to": {"venv": os.path.dirname(os.environ["SERVE_MANIFEST"]), "freeze_sha16": serve_m.get("freeze_sha16"),
                  "pins": pins},
    "versions": versions, "torch_cuda": cuda, "pip_check_rc": pc.returncode, "fla": fla,
    "render_parity": render, "census": census, "student_model_dir": os.environ["STUDENT_MODEL_DIR"],
    "gate_py": {"path": os.environ["GATE_PY"], "sha16": hashlib.sha256(open(os.environ["GATE_PY"], "rb").read()).hexdigest()[:16]},
    "freeze_sha16": hashlib.sha256("\n".join(sorted(freeze.split("\n"))).encode()).hexdigest()[:16],
    "freeze": sorted(l for l in freeze.split("\n") if l), "notes": notes, "problems": bad,
}
json.dump(manifest, open(os.environ["MANIFEST"], "w"), indent=2, sort_keys=True)
print("  manifest:", os.environ["MANIFEST"])
for n in notes:
    print("  note:", n)
if bad:
    print("\n  PROBLEMS:"); [print("   -", b) for b in bad]
    sys.exit(1)
print("  BUILD_VERIFIED")
PYEOF

# ── both serving venvs must be byte-for-byte as they were ────────────────────────────────────────
SHARED_AFTER="$(freeze_hash "$SHARED_VENV")"
SERVE_AFTER="$(freeze_hash "$SERVE_VENV")"
log "vllm_fast freeze hash after:  $SHARED_AFTER"
log "vllm_026 freeze hash after:   $SERVE_AFTER"
[ "$SHARED_BEFORE" = "$SHARED_AFTER" ] || die "vllm_fast CHANGED during this build ($SHARED_BEFORE -> $SHARED_AFTER)"
[ "$SERVE_BEFORE" = "$SERVE_AFTER" ] || die "vllm_026 CHANGED during this build ($SERVE_BEFORE -> $SERVE_AFTER)"
log "vllm_fast and vllm_026 untouched"
if [ "$VERIFY_ONLY" = "1" ]; then
    SELF_AFTER="$(freeze_hash "$VENV_DIR")"
    [ "$SELF_BEFORE" = "$SELF_AFTER" ] || die "$VENV_DIR CHANGED during a VERIFY_ONLY run ($SELF_BEFORE -> $SELF_AFTER)"
    log "VERIFY_ONLY: $VENV_DIR unchanged by its re-verification ($SELF_AFTER)"
fi
[ "$VERIFY_RC" -eq 0 ] || die "$VENV_DIR was built but FAILED verification (see PROBLEMS above and $MANIFEST); do not train in it"
log "DONE: $VENV_DIR verified"
