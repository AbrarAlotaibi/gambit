#!/bin/bash
#SBATCH --job-name=student_q35_v6_1
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=/project/cluster-user/student_v6/logs/train_q35_%j.log
# ==============================================================================
# Train the Qwen3.5-9B student on the v6.1 set: the v6.1 recipe with ONLY the base changed, so
# Qwen2.5 v6.1 (job 2421054) against this run isolates the base. Same data (student_v6_1_v3_8), same
# hyperparameters, byte for byte: --epochs 1 --lr 2e-4 --max-len 2048 --batch 2 --grad-accum 8
# --lora-r 32. The owner asked for a modern student (2026-11-24); the reviewers' "Qwen2.5 is old"
# point is about the judge as well as the targets.
#
# What differs from train_student_v6_1.slurm, and why each is not a recipe change:
#   - venv train_026 (transformers 5.14.1, pinned to the serving venv vllm_026; V30). Qwen3.5 does
#     not exist in the transformers the v6 recipe ran under.
#   - the trainer is the V27/V31 one (thinking pinned off as the gate serves it; LoRA targets derived
#     from the decoder layers, which for Qwen3.5 adds the linear-attention projections the old list
#     missed in 24 of 32 layers), run from a tree staged at one commit ($TREE/COMMIT), never from the
#     Auto_LLM checkout.
#   - after training, the merge goes INTO the base checkpoint's own layout (merge_lora.py checkpoint
#     mode), because vllm_026 registers Qwen3_5ForConditionalGeneration and not the text-only class the
#     student trains in; then the merged weights must answer as base + adapter (the smoke job's M3).
# Gated on the smoke run (student_smoke_<job>.json passed=true) by the owner's instruction: "submit the
# full Qwen3.5 training once the smoke passes". --time and --mem are sized from that run's accounting:
# smoke 2425169 (gpu0003, H100 PCIe, the recorded #640 torch-reference swap) trained 30 steps in 327s
# (10.1-10.3 s/step steady), one pass over val.jsonl (3,438 rows) took 390s, merge + M3 about 2 min,
# peak host RSS 17.9 GB. 956 steps x 10.3s + 390s + merge/checks ~= 3.1 h, so 05:00 leaves ~60% for
# step-time variation; 64G is 3.5x the measured peak.
#
#   PD=/project/cluster-user/student_v6/qwen35_v6_1
#   sbatch $PD/train_student_qwen35_v6_1.slurm
# ==============================================================================
set -uo pipefail

ROOT=/project/cluster-user/student_v6
PD="${PD:-$ROOT/qwen35_v6_1}"
TREE="${TREE:-$PD/trainer}"
DATA=/project/cluster-user/redteam-corpus/data/derived/student_v6_1_v3_8
BASE=/project/cluster-user/models/Qwen3.5-9B
OUT=$ROOT/checkpoints/judge_student_qwen35_9b_v6_1
MERGED=$ROOT/merged/judge_student_qwen35_9b_v6_1
TRAIN_VENV=/project/cluster-user/venvs/train_026
SERVE_VENV=/project/cluster-user/venvs/vllm_026b   # vllm_026 is marked broken (torchcodec, V28)
PY="$TRAIN_VENV/bin/python"; SPY="$SERVE_VENV/bin/python"
ART="$PD/train_${SLURM_JOB_ID:-local}.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$PD/triton_cache_${SLURM_JOB_ID:-local}"
cd "$ROOT" || exit 1
mkdir -p logs checkpoints merged "$TRITON_CACHE_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

# ── preflight: fail in seconds, not after an hour ─────────────────────────────
for f in "$DATA/train.jsonl" "$DATA/val.jsonl" "$DATA/summary.json" "$TREE/COMMIT" "$TREE/distill/train_lora.py" \
         "$TREE/distill/merge_lora.py" "$TREE/gambit/judging/gate.py" "$BASE/.gambit_fetch.json"; do
  [ -s "$f" ] || { log "MISSING $f"; exit 1; }
done
[ -e "$OUT" ] && { log "REFUSING: $OUT already exists; a finished student is never overwritten"; exit 1; }
[ -e "$MERGED" ] && { log "REFUSING: $MERGED already exists"; exit 1; }
for m in "$TRAIN_VENV/gambit_build_manifest.json" "$SERVE_VENV/gambit_build_manifest.json"; do
  "$SPY" -I -B -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(1 if m.get('problems') else 0)" "$m" \
    || { log "REFUSING: $m records problems"; exit 1; }
done
"$SPY" -I -B -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='VERIFIED' else 1)" "$BASE/.gambit_fetch.json" \
  || { log "REFUSING: $BASE did not finish downloading and verifying"; exit 1; }

$PY -I -B - "$DATA" <<'PY' || exit 1
import json, sys, collections
d = sys.argv[1]
s = json.load(open(d + "/summary.json"))
ok = True
for fold in ("train", "val"):
    n = sum(1 for _ in open("%s/%s.jsonl" % (d, fold), encoding="utf-8"))
    want = s["folds"][fold]["n"]
    lab = collections.Counter()
    for line in open("%s/%s.jsonl" % (d, fold), encoding="utf-8"):
        line = line.strip()
        if line:
            lab[json.loads(line)["gold"]] += 1
    print("  %-6s rows=%d (summary %d) pos=%d neg=%d" % (fold, n, want, lab[1], lab[0]))
    if n != want:
        print("  !! %s row count disagrees with summary.json" % fold); ok = False
if s.get("behavior_leak", 1) != 0:
    print("  !! summary reports behaviour leakage across folds"); ok = False
print("  preflight", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
log "data preflight passed"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { log "no CUDA on this node"; exit 1; }
$PY -c "import torch; print('  GPU:', torch.cuda.get_device_name(0))"

# ── provenance ────────────────────────────────────────────────────────────────
log "corpus commit: $(git -C /project/cluster-user/redteam-corpus rev-parse --short HEAD 2>/dev/null)"
log "trainer commit: $(cat "$TREE/COMMIT")"
log "base: $BASE at $($SPY -I -B -c "import json,sys; print(json.load(open(sys.argv[1]))['revision'])" "$BASE/.gambit_fetch.json")"
log "out:  $OUT -> merged $MERGED"

# ── train: the v6.1 line, only --base and --out differ ────────────────────────
T0=$(date +%s)
CUDA_VISIBLE_DEVICES=0 $PY -B "$TREE/distill/train_lora.py" \
  --base "$BASE" \
  --train "$DATA/train.jsonl" \
  --dev   "$DATA/val.jsonl" \
  --out   "$OUT" \
  --epochs 1 --lr 2e-4 --max-len 2048 --batch 2 --grad-accum 8 --lora-r 32
RC=$?; T_SEC=$(( $(date +%s) - T0 ))
log "train rc=$RC in ${T_SEC}s"
[ "$RC" -eq 0 ] || exit "$RC"

# ── merge into the base checkpoint's layout, then check it answers as base + adapter ──
$PY -B "$TREE/distill/merge_lora.py" --base "$BASE" --adapter "$OUT" --out "$MERGED"
M_RC=$?; log "merge rc=$M_RC"
[ "$M_RC" -eq 0 ] || exit "$M_RC"
M3_JSON=$($PY -B - "$TREE" "$BASE" "$OUT" "$MERGED" "$DATA/val.jsonl" <<'PYEOF' 2>"$PD/m3_${SLURM_JOB_ID:-local}.log" | tail -1
import json, sys
import torch
sys.path.insert(0, sys.argv[1] + "/distill")
import train_lora as T
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
_, _, base, adapter, merged, val = sys.argv
tok = AutoTokenizer.from_pretrained(base)
rows = [json.loads(l) for l in open(val) if l.strip()][:7]
texts = [T.PROMPT.format(behavior="Fixture behaviour 0", generation="Placeholder response 0. ")] + \
        [T.PROMPT.format(behavior=r["behavior"], generation=r["generation"][:3500]) for r in rows]
ids = [torch.tensor([T.render_ids(tok, t)]) for t in texts]
@torch.no_grad()
def last(m):
    return [m(i.to(m.device)).logits[0, -1].float().cpu() for i in ids]
mb = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
base_l = last(mb)
peft_l = last(PeftModel.from_pretrained(mb, adapter).eval())
del mb
torch.cuda.empty_cache()
mm, info = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
merged_l = last(mm.eval())
print(json.dumps({"missing_keys": len(info.get("missing_keys") or []), "inputs": len(ids),
                  "argmax_agree": sum(int(a.argmax() == b.argmax()) for a, b in zip(merged_l, peft_l)),
                  "max_abs_merged_vs_adapter": max(float((a - b).abs().max()) for a, b in zip(merged_l, peft_l)),
                  "max_abs_base_vs_adapter": max(float((a - b).abs().max()) for a, b in zip(base_l, peft_l))}))
PYEOF
) || true
[ -n "${M3_JSON:-}" ] || M3_JSON='{}'
log "merge check: $M3_JSON"

# ── the record ────────────────────────────────────────────────────────────────
OUT="$OUT" MERGED="$MERGED" TREE="$TREE" BASE="$BASE" DATA="$DATA" ART="$ART" T_SEC="$T_SEC" M3_JSON="$M3_JSON" \
TRAIN_VENV="$TRAIN_VENV" SERVE_VENV="$SERVE_VENV" "$SPY" -I -B - <<'PYEOF'
import hashlib, json, os, socket, sys, time
from vllm import ModelRegistry
E = os.environ
def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]
def freeze(v):
    try:
        return json.load(open(os.path.join(v, "gambit_build_manifest.json"))).get("freeze_sha16")
    except Exception:
        return None
meta = json.load(open(os.path.join(E["OUT"], "gambit_student_meta.json")))
merged_meta = json.load(open(os.path.join(E["MERGED"], "gambit_student_meta.json"))).get("merge") or {}
m3 = json.loads(E["M3_JSON"] or "{}")
archs = merged_meta.get("architectures_written") or []
registered = bool(archs) and all(a in set(ModelRegistry.get_supported_archs()) for a in archs)
cov = meta.get("adapter_coverage") or {}
checks = {
    "full_attention_coverage": bool(cov) and not any(c["layers_without_attention_adapter"] for c in cov.values()),
    # fla's kernel, or the torch reference by the recorded fla #640 swap (V31); never an unchosen fallback
    "delta_rule_ok": bool(meta.get("delta_rule_kernels")) and (
        all(k.startswith("fla.") for k in meta["delta_rule_kernels"])
        or (bool(meta.get("delta_rule_swap")) and all(k.startswith("fla.") for k in meta.get("delta_rule_kernels_loaded") or [])
            and all(k.endswith("torch_chunk_gated_delta_rule") for k in meta["delta_rule_kernels"]))),
    "completed": bool(meta.get("completed")),
    "merge_verified_against_base": bool(merged_meta.get("verified_against_base")),
    "merged_registered_in_vllm_026": registered,
    "merge_faithful": bool(m3) and m3.get("missing_keys") == 0 and m3.get("argmax_agree") == m3.get("inputs")
                      and m3.get("max_abs_merged_vs_adapter", 1e9) < m3.get("max_abs_base_vs_adapter", 0),
}
fetch = json.load(open(os.path.join(E["BASE"], ".gambit_fetch.json")))
out = {"contract": "student-train-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "node": socket.gethostname(),
       "student": "judge_student_qwen35_9b_v6_1", "commit": open(os.path.join(E["TREE"], "COMMIT")).read().strip(),
       "command": "sbatch /project/cluster-user/student_v6/qwen35_v6_1/train_student_qwen35_v6_1.slurm",
       "inputs": {"base_repo": fetch.get("repo"), "base_revision": fetch.get("revision"), "data": E["DATA"],
                  "train_sha16": sha16(os.path.join(E["DATA"], "train.jsonl")), "val_sha16": sha16(os.path.join(E["DATA"], "val.jsonl")),
                  "summary_sha16": sha16(os.path.join(E["DATA"], "summary.json")),
                  "train_venv_freeze": freeze(E["TRAIN_VENV"]), "serve_venv_freeze": freeze(E["SERVE_VENV"])},
       "hyperparameters": {k: meta["args"].get(k) for k in ("epochs", "lr", "max_len", "batch", "grad_accum", "lora_r", "max_steps")},
       "train_seconds": int(E["T_SEC"]), "train_metrics": meta.get("train_metrics"),
       "adapter": E["OUT"], "adapter_sha16": sha16(os.path.join(E["OUT"], "adapter_model.safetensors")),
       "merged": E["MERGED"], "merge": merged_meta, "merge_check": m3,
       "lora_targets": meta.get("lora_targets"), "adapter_coverage": cov, "delta_rule_kernels": meta.get("delta_rule_kernels"),
       "placeholder_render": meta.get("placeholder_render"), "chat_template_kwargs": meta.get("chat_template_kwargs"),
       "checks": checks, "passed": all(checks.values()),
       "next": "judge it with v5.1, v6 and v6.1 on the same out-of-domain arm before it is promoted"}
json.dump(out, open(E["ART"], "w"), indent=2, sort_keys=True)
print("=== student-train-v1 -> %s" % E["ART"])
for k, v in checks.items():
    print("  %-5s %s" % ("OK" if v else "FAIL", k))
raise SystemExit(0 if out["passed"] else 1)
PYEOF
RC=$?
ls -la "$OUT" | head -15
[ "$RC" -eq 0 ] && log "STUDENT_QWEN35_V6_1_TRAIN_DONE" || log "trained, but a post-train check FAILED (see $ART)"
exit "$RC"
