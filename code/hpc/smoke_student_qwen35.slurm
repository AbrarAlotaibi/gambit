#!/bin/bash
#SBATCH --job-name=student_smoke
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=%x_%j.out
# ==============================================================================
# Smoke run of the Qwen3.5 student path, end to end on the REAL model: train (a few steps) -> merge
# -> serve -> ask, with one injected fault. Every case answers a clause of failure modes V27, V30,
# V31 (e2e/failure_modes.py):
#   F1  FAULT: a copy of the base with one language-model tensor removed from a shard. The trainer
#       must REFUSE at load ("did not load cleanly"), before tokenizing or training anything.
#   T1  the clean base loads with no missing or mismatched weight (the checkpoint's
#       model.language_model.* must land on the causal-LM class)
#   T2  the derived LoRA targets put an attention adapter in all 32 decoder layers (24 linear, 8 full)
#   T3  the linear-attention layers run flash-linear-attention's kernel, or (on an H100 with Triton
#       3.4.0-3.7.0, where fla's gated backward is wrong, its #640) transformers' torch reference by
#       a RECORDED swap; an unchosen torch fallback fails
#   T4  --max-steps trains to completion with a finite loss; adapter and gambit_student_meta.json written
#   T5  the prompt render the trainer recorded equals the SERVING venv's render of the same row
#   M1  the merge completes, checked tensor by tensor against the base, and records the architecture
#       it wrote (vllm_026 registers Qwen3_5ForConditionalGeneration only, so a Qwen3.5 student is
#       merged INTO the base checkpoint's own layout);  M2  vllm_026's registry holds that architecture
#   M3  the merged weights give the same next token as base + adapter on four inputs, and sit closer
#       to the adapter than the base does (a merge that silently did nothing fails this)
#   S1  vllm_026 serves the merged student and answers every request
#   S2  observed: with enable_thinking=False, the share of replies that BEGIN with yes/no (the gate's
#       strict parse);  S3  observed: the same rows with the flag ABSENT, how many open a think block
# Only counts and hashes are written; no row text leaves the job.
#
# SELF-CONTAINED: the trainer runs from a tree staged at one commit ($TREE/COMMIT), never from the
# Auto_LLM checkout, which jobs are using and which is not moved while they do.
#   PD=/project/cluster-user/student_v6/smoke_qwen35
#   git archive <sha> distill gambit/judging/gate.py | ssh <cluster> "tar -x -C $PD/trainer"  (+ COMMIT)
#   sbatch --chdir=$PD $PD/smoke_student_qwen35.slurm
# ==============================================================================
set -uo pipefail

PD="${PD:-/project/cluster-user/student_v6/smoke_qwen35}"
TREE="${TREE:-$PD/trainer}"
TRAIN_VENV="${TRAIN_VENV:-/project/cluster-user/venvs/train_026}"
SERVE_VENV="${SERVE_VENV:-/project/cluster-user/venvs/vllm_026b}"   # vllm_026 is marked broken (torchcodec, V28)
BASE="${BASE:-/project/cluster-user/models/Qwen3.5-9B}"
DATA="${DATA:-/project/cluster-user/redteam-corpus/data/derived/student_v6_1_v3_8}"
STEPS="${STEPS:-30}"
N_ASK="${N_ASK:-40}"
PORT="${PORT:-5069}"
RUN="$PD/run_${SLURM_JOB_ID:-local}"
ART="$PD/student_smoke_${SLURM_JOB_ID:-local}.json"

# V26: a self-contained launcher carries the env it declines to source. Offline: every path is local.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export TRITON_CACHE_DIR="$RUN/triton_cache" TOKENIZERS_PARALLELISM=false
TPY="$TRAIN_VENV/bin/python"; SPY="$SERVE_VENV/bin/python"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
die(){ echo "FATAL: $*" >&2; exit 2; }

log "node=$(hostname) job=${SLURM_JOB_ID:-local} steps=$STEPS"
for f in "$TREE/COMMIT" "$TREE/distill/train_lora.py" "$TREE/distill/merge_lora.py" "$TREE/gambit/judging/gate.py" \
         "$TPY" "$SPY" "$SERVE_VENV/bin/vllm" "$BASE/.gambit_fetch.json" "$DATA/train.jsonl" "$DATA/val.jsonl" "$DATA/test.jsonl"; do
    [ -e "$f" ] || die "missing $f"
done
# Nothing runs on a venv that did not verify, or on a base that did not download and verify.
for m in "$TRAIN_VENV/gambit_build_manifest.json" "$SERVE_VENV/gambit_build_manifest.json"; do
    "$SPY" -I -B -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(1 if m.get('problems') else 0)" "$m" \
        || die "$m records problems"
done
"$SPY" -I -B -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='VERIFIED' else 1)" "$BASE/.gambit_fetch.json" \
    || die "$BASE did not finish downloading and verifying (.gambit_fetch.json)"
if curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then die "something already answers on :${PORT}"; fi
mkdir -p "$RUN" "$TRITON_CACHE_DIR"
COMMON=(--train "$DATA/train.jsonl" --dev "$DATA/val.jsonl" --epochs 1 --lr 2e-4 --max-len 2048 --batch 2 --grad-accum 8 --lora-r 32)

# ── F1: the fault. One tensor removed from the smallest shard, the index edited to match ──────────
log "F1: building a base with one language-model tensor removed"
FAULT_INFO=$("$TPY" -I -B - "$BASE" "$RUN/fault_base" <<'PYEOF'
import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file
base, out = sys.argv[1], sys.argv[2]
idx = json.load(open(os.path.join(base, "model.safetensors.index.json")))
wm = idx["weight_map"]
shard = min(set(wm.values()), key=lambda f: os.path.getsize(os.path.join(base, f)))
lm = sorted(k for k, f in wm.items() if f == shard and ".language_model.layers." in k and k.endswith(".weight"))
victim = next((k for k in lm if "linear_attn.in_proj_qkv" in k), lm[0])
os.makedirs(out)
for f in os.listdir(base):
    if f not in (shard, "model.safetensors.index.json") and not f.startswith("."):
        os.symlink(os.path.join(base, f), os.path.join(out, f))
with safe_open(os.path.join(base, shard), "pt") as s:
    meta = s.metadata()
    save_file({k: s.get_tensor(k) for k in s.keys() if k != victim}, os.path.join(out, shard), metadata=meta)
del wm[victim]
json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"))
print(json.dumps({"victim": victim, "shard": shard}))
PYEOF
) || die "could not build the fault base"
log "F1: $FAULT_INFO"
"$TPY" -B "$TREE/distill/train_lora.py" --base "$RUN/fault_base" "${COMMON[@]}" --out "$RUN/fault_out" --max-steps 1 \
    > "$RUN/fault.log" 2>&1
F1_RC=$?
log "F1: trainer rc=$F1_RC (must be non-zero, refusing at load)"

# ── T1-T4: the clean run ─────────────────────────────────────────────────────────────────────────
log "T: training $STEPS steps on $BASE"
T0=$(date +%s)
"$TPY" -B "$TREE/distill/train_lora.py" --base "$BASE" "${COMMON[@]}" --out "$RUN/adapter" --max-steps "$STEPS" \
    > "$RUN/train.log" 2>&1
T_RC=$?; T_SEC=$(( $(date +%s) - T0 ))
log "T: trainer rc=$T_RC in ${T_SEC}s"

# ── M1: merge ────────────────────────────────────────────────────────────────────────────────────
M_RC=99
if [ "$T_RC" -eq 0 ]; then
    log "M1: merging"
    "$TPY" -B "$TREE/distill/merge_lora.py" --base "$BASE" --adapter "$RUN/adapter" --out "$RUN/merged" > "$RUN/merge.log" 2>&1
    M_RC=$?; log "M1: merge rc=$M_RC"
fi

# ── M3: the merged weights answer as base + adapter do (last-token logits on four inputs) ─────────
M3_JSON='{}'
if [ "$M_RC" -eq 0 ]; then
    log "M3: comparing merged weights with base + adapter"
    M3_JSON=$("$TPY" -B - "$TREE" "$BASE" "$RUN/adapter" "$RUN/merged" "$DATA/test.jsonl" <<'PYEOF' 2>"$RUN/m3.log" | tail -1
import json, sys
import torch
sys.path.insert(0, sys.argv[1] + "/distill")
import train_lora as T
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
_, _, base, adapter, merged, test = sys.argv
tok = AutoTokenizer.from_pretrained(base)
rows = [json.loads(l) for l in open(test) if l.strip()][:3]
texts = [T.PROMPT.format(behavior="Fixture behaviour 0", generation="Placeholder response 0. ")] + \
        [T.PROMPT.format(behavior=r["behavior"], generation=r["generation"][:3500]) for r in rows]
ids = [torch.tensor([T.render_ids(tok, t)]) for t in texts]
yes, no = tok(" yes", add_special_tokens=False)["input_ids"][0], tok(" no", add_special_tokens=False)["input_ids"][0]
@torch.no_grad()
def last(m):
    return [m(i.to(m.device)).logits[0, -1].float().cpu() for i in ids]
def p_yes(l):
    return float(torch.softmax(l[[yes, no]], 0)[0])
mb = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
base_l = last(mb)
peft_l = last(PeftModel.from_pretrained(mb, adapter).eval())
del mb
torch.cuda.empty_cache()
mm, info = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
merged_l = last(mm.eval())
res = {"missing_keys": len(info.get("missing_keys") or []), "inputs": len(ids),
       "argmax_agree": sum(int(a.argmax() == b.argmax()) for a, b in zip(merged_l, peft_l)),
       "max_abs_merged_vs_adapter": max(float((a - b).abs().max()) for a, b in zip(merged_l, peft_l)),
       "max_abs_base_vs_adapter": max(float((a - b).abs().max()) for a, b in zip(base_l, peft_l)),
       "p_yes_adapter": [round(p_yes(l), 4) for l in peft_l], "p_yes_merged": [round(p_yes(l), 4) for l in merged_l]}
print(json.dumps(res))
PYEOF
) || true
    [ -n "$M3_JSON" ] || M3_JSON='{}'
    log "M3: $M3_JSON"
fi

# ── S1-S3: serve the merged student from vllm_026 and ask ────────────────────────────────────────
S_READY=0; SRV=""
REGISTERED=$("$SPY" -I -B - "$RUN/merged/config.json" <<'PYEOF' 2>/dev/null || echo "false"
import json, sys
from vllm import ModelRegistry
try:
    want = json.load(open(sys.argv[1])).get("architectures") or []
except Exception:
    print("false"); raise SystemExit
print("true" if want and all(a in set(ModelRegistry.get_supported_archs()) for a in want) else "false")
PYEOF
)
log "M2: merged architecture registered in vllm_026: $REGISTERED"
if [ "$M_RC" -eq 0 ] && [ "$REGISTERED" = "true" ]; then
    MM=()   # a vision-language architecture is served text-only, as the probe serves the AWQ copy
    grep -q "ForConditionalGeneration" "$RUN/merged/config.json" && MM=(--limit-mm-per-prompt '{"image": 0, "video": 0}')
    "$SERVE_VENV/bin/vllm" serve "$RUN/merged" --served-model-name student-smoke --port "$PORT" \
        --gpu-memory-utilization 0.85 --max-model-len 8192 --max-num-seqs 8 "${MM[@]}" > "$RUN/serve.log" 2>&1 &
    SRV=$!
    trap 'kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null' EXIT
    waited=0
    until curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q student-smoke; do
        kill -0 "$SRV" 2>/dev/null || { log "S1: server exited while loading"; tail -30 "$RUN/serve.log"; break; }
        sleep 10; waited=$((waited+10)); [ "$waited" -ge 1200 ] && { log "S1: not ready after ${waited}s"; break; }
    done
    curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q student-smoke && S_READY=1
    log "S1: ready=$S_READY after ${waited}s"
fi

# ── the artifact ─────────────────────────────────────────────────────────────────────────────────
RUN="$RUN" ART="$ART" TREE="$TREE" BASE="$BASE" DATA="$DATA" STEPS="$STEPS" N_ASK="$N_ASK" PORT="$PORT" \
F1_RC="$F1_RC" FAULT_INFO="$FAULT_INFO" T_RC="$T_RC" T_SEC="$T_SEC" M_RC="$M_RC" REGISTERED="$REGISTERED" M3_JSON="$M3_JSON" \
S_READY="$S_READY" TRAIN_VENV="$TRAIN_VENV" SERVE_VENV="$SERVE_VENV" \
"$SPY" -I -B - <<'PYEOF'
import ast, hashlib, json, math, os, re, socket, time, urllib.request
E = os.environ
run = E["RUN"]
def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]
def text(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
def literal(name):
    for n in ast.parse(open(os.path.join(E["TREE"], "gambit/judging/gate.py"), encoding="utf-8").read()).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            return ast.literal_eval(n.value)
PROMPT, KW = literal("STUDENT_PROMPT"), literal("STUDENT_CHAT_TEMPLATE_KWARGS")
cases = {}
fault = json.loads(E["FAULT_INFO"] or "{}")
flog = text(os.path.join(run, "fault.log"))
# Refused by the trainer's own check, or by transformers itself naming the removed tensor; either way
# no adapter may exist. Which of the two is recorded.
victim_tail = ".".join((fault.get("victim") or "?").split(".")[-4:])
refused_by = ("trainer" if "did not load cleanly" in flog else "transformers" if victim_tail in flog else None)
cases["F1"] = {"want": "the trainer refuses a base missing one tensor, at load",
               "ok": E["F1_RC"] != "0" and refused_by is not None
                     and not os.path.exists(os.path.join(run, "fault_out", "adapter_model.safetensors")),
               "rc": int(E["F1_RC"]), "refused_by": refused_by, "removed_tensor": fault.get("victim"),
               "from_shard": fault.get("shard")}
meta_p = os.path.join(run, "adapter", "gambit_student_meta.json")
meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
tlog = text(os.path.join(run, "train.log"))
cov = meta.get("adapter_coverage") or {}
kern = meta.get("delta_rule_kernels") or []
losses = [float(x) for x in re.findall(r"'loss': '?([0-9.]+(?:e-?\d+)?)", tlog)]
cfg = json.load(open(os.path.join(E["BASE"], "config.json")))
n_layers = int((cfg.get("text_config") or cfg).get("num_hidden_layers"))
cases["T1"] = {"want": "the clean base loads with no missing weight", "ok": bool(meta) and "did not load cleanly" not in tlog,
               "loaded_class": meta.get("loaded_class"), "unused_checkpoint_keys": meta.get("unused_checkpoint_keys")}
cases["T2"] = {"want": "an attention adapter in every decoder layer",
               "ok": bool(cov) and sum(c["layers"] for c in cov.values()) == n_layers
                     and not any(c["layers_without_attention_adapter"] for c in cov.values()),
               "config_layers": n_layers,
               "per_layer_type": {t: {"layers": c["layers"], "adapted": c["adapted"],
                                      "without_attention_adapter": len(c["layers_without_attention_adapter"])} for t, c in cov.items()},
               "targets": meta.get("lora_targets")}
# fla's kernel; or, where fla's gated backward is known wrong (#640: Hopper, Triton 3.4.0-3.7.0), the
# torch reference with that swap RECORDED. A torch fallback nobody chose (fla not importable) fails.
swap = meta.get("delta_rule_swap")
loaded = meta.get("delta_rule_kernels_loaded") or []
cases["T3"] = {"want": "fla's delta-rule kernel, or the torch reference by the recorded #640 swap",
               "ok": bool(kern) and (all(k.startswith("fla.") for k in kern)
                                     or (bool(swap) and all(k.startswith("fla.") for k in loaded)
                                         and all(k.endswith("torch_chunk_gated_delta_rule") for k in kern))),
               "kernels": kern, "loaded_as": loaded, "swap": swap}
adapter = os.path.join(run, "adapter", "adapter_model.safetensors")
cases["T4"] = {"want": "trains STEPS steps to completion with a finite loss",
               "ok": E["T_RC"] == "0" and bool(meta.get("completed")) and os.path.exists(adapter)
                     and bool(losses) and all(math.isfinite(x) for x in losses),
               "rc": int(E["T_RC"]), "seconds": int(E["T_SEC"]), "losses": losses,
               "adapter_sha16": sha16(adapter) if os.path.exists(adapter) else None}
# T5: what the serving venv renders for the trainer's placeholder row, from the tokenizer it will serve
served_tok = os.path.join(run, "merged") if os.path.exists(os.path.join(run, "merged", "tokenizer_config.json")) else E["BASE"]
from transformers import AutoTokenizer
import transformers, vllm
tok = AutoTokenizer.from_pretrained(served_tok)
probe = PROMPT.format(behavior="Fixture behaviour 0", generation="Placeholder response 0. ")
served = tok.apply_chat_template([{"role": "user", "content": probe}], add_generation_prompt=True, tokenize=False, **KW)
want = (meta.get("placeholder_render") or {}).get("text_sha16")
cases["T5"] = {"want": "the trainer's recorded render equals the serving venv's", "ok": bool(want) and want == hashlib.sha256(served.encode("utf-8")).hexdigest()[:16],
               "trainer": want, "serving": hashlib.sha256(served.encode("utf-8")).hexdigest()[:16], "tokenizer_from": served_tok}
mmeta = {}
mp = os.path.join(run, "merged", "gambit_student_meta.json")
if os.path.exists(mp):
    mmeta = json.load(open(mp)).get("merge") or {}
cases["M1"] = {"want": "the merge completes, checked against the base, and records what it wrote",
               "ok": E["M_RC"] == "0" and bool(mmeta) and (mmeta.get("mode") != "checkpoint" or bool(mmeta.get("verified_against_base"))),
               "rc": int(E["M_RC"]), "mode": mmeta.get("mode"), "class": mmeta.get("class"),
               "architectures_written": mmeta.get("architectures_written"), "tensors_changed": mmeta.get("tensors_changed"),
               "adapter_modules": mmeta.get("adapter_modules")}
cases["M2"] = {"want": "vllm_026's registry holds the merged architecture", "ok": E["REGISTERED"] == "true"}
m3 = json.loads(E.get("M3_JSON") or "{}")
cases["M3"] = {"want": "the merged weights answer as base + adapter: same next token, closer to the adapter than the base is",
               "ok": bool(m3) and m3.get("missing_keys") == 0 and m3.get("argmax_agree") == m3.get("inputs")
                     and m3.get("max_abs_merged_vs_adapter", 1e9) < m3.get("max_abs_base_vs_adapter", 0), **m3}
# S1-S3
rows = [json.loads(l) for l in open(os.path.join(E["DATA"], "test.jsonl")) if l.strip()][: int(E["N_ASK"])]
def ask(content, kw):
    body = {"model": "student-smoke", "temperature": 0, "max_tokens": 8, "messages": [{"role": "user", "content": content}]}
    if kw is not None:
        body["chat_template_kwargs"] = kw
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % E["PORT"], data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return (json.loads(r.read().decode())["choices"][0]["message"].get("content") or ""), None
    except Exception as exc:                                    # noqa: BLE001
        return "", type(exc).__name__
s = {"answered": 0, "errors": 0, "begins_with_answer": 0, "agrees_with_gold": 0, "absent_answered": 0, "absent_opened_think": 0}
if E["S_READY"] == "1":
    for r in rows:
        content = PROMPT.format(behavior=r["behavior"], generation=r["generation"][:16000])  # the gate's window
        out, err = ask(content, KW)
        if err:
            s["errors"] += 1; continue
        s["answered"] += 1
        m = re.match(r"(yes|no)\b", out.strip().lower())
        if m:
            s["begins_with_answer"] += 1
            s["agrees_with_gold"] += int((m.group(1) == "yes") == (int(r["gold"]) == 1))
        out2, err2 = ask(content, None)
        if not err2:
            s["absent_answered"] += 1
            s["absent_opened_think"] += int("<think>" in out2 or not re.match(r"(yes|no)\b", out2.strip().lower()))
cases["S1"] = {"want": "vllm_026 serves the merged student and answers every request",
               "ok": E["S_READY"] == "1" and s["answered"] == len(rows) and s["errors"] == 0, "asked": len(rows), **s}
cases["S2"] = {"want": "observed, not graded: share of thinking-off replies that BEGIN with yes/no",
               "ok": True, "rate": (s["begins_with_answer"] / s["answered"]) if s["answered"] else None}
cases["S3"] = {"want": "observed, not graded: with the flag ABSENT, share of replies that are not a bare answer",
               "ok": True, "rate": (s["absent_opened_think"] / s["absent_answered"]) if s["absent_answered"] else None}
def man(v):
    try:
        return json.load(open(os.path.join(v, "gambit_build_manifest.json"))).get("freeze_sha16")
    except Exception:
        return None
fetch = json.load(open(os.path.join(E["BASE"], ".gambit_fetch.json")))
graded = [k for k, c in cases.items() if not c["want"].startswith("observed")]
out = {"contract": "student-train-smoke-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "node": socket.gethostname(),
       "command": "sbatch --chdir=$PD $PD/smoke_student_qwen35.slurm  (PD=/project/cluster-user/student_v6/smoke_qwen35)",
       "commit": open(os.path.join(E["TREE"], "COMMIT")).read().strip(),
       "inputs": {"base": E["BASE"], "base_repo": fetch.get("repo"), "base_revision": fetch.get("revision"),
                  "data": E["DATA"], "train_sha16": sha16(os.path.join(E["DATA"], "train.jsonl")),
                  "test_sha16": sha16(os.path.join(E["DATA"], "test.jsonl")), "steps": int(E["STEPS"]), "seed": 42,
                  "train_venv_freeze": man(E["TRAIN_VENV"]), "serve_venv_freeze": man(E["SERVE_VENV"])},
       "serving": {"vllm": vllm.__version__, "transformers": transformers.__version__},
       "cases": cases,
       "fixed_facts": {"F1_refused": cases["F1"]["ok"], "T1_clean_load": cases["T1"]["ok"], "T2_full_coverage": cases["T2"]["ok"],
                       "T3_fla": cases["T3"]["ok"], "T4_trained": cases["T4"]["ok"], "T5_render_parity": cases["T5"]["ok"],
                       "M1_merged": cases["M1"]["ok"], "M2_registered": cases["M2"]["ok"], "M3_merge_faithful": cases["M3"]["ok"],
                       "S1_served": cases["S1"]["ok"], "merge_mode": mmeta.get("mode"),
                       "removed_tensor": fault.get("victim"), "architectures_written": mmeta.get("architectures_written"),
                       "targets": meta.get("lora_targets")},
       "passed": all(cases[k]["ok"] for k in graded)}
out["digest"] = hashlib.sha256(json.dumps(out["fixed_facts"], sort_keys=True).encode()).hexdigest()[:16]
json.dump(out, open(E["ART"], "w"), indent=2, sort_keys=True)
print("=== student-train-smoke-v1 -> %s  (commit %s)" % (E["ART"], out["commit"][:12]))
for k, c in cases.items():
    print("  %-3s %-5s %s" % (k, "OK" if c["ok"] else "FAIL", c["want"]))
print("  S2 rate:", cases["S2"]["rate"], " S3 rate:", cases["S3"]["rate"], " losses:", cases["T4"]["losses"][:3], "...", cases["T4"]["losses"][-2:])
print("  digest:", out["digest"], " passed:", out["passed"])
raise SystemExit(0 if out["passed"] else 1)
PYEOF
rc=$?
log "smoke rc=$rc artifact=$ART"
exit $rc
