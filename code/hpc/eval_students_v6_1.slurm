#!/bin/bash
#SBATCH --job-name=eval_students_v61
#SBATCH --partition=gpu_x450
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=/project/cluster-user/student_v6/logs/eval_v61_%j.log
# ==============================================================================
# Judge four students on IDENTICAL sets, in one job, with one scorer (distill/eval_students_ood.py):
#   v5.1          the served student (merged Qwen2.5-7B)                       repro_vllm, transformers 4.45.2
#   v6            Qwen2.5-7B + LoRA, v6 set                                      repro_vllm
#   v6.1          Qwen2.5-7B + LoRA, v6.1 set (job 2421054): the data change     repro_vllm
#   qwen35_v6_1   Qwen3.5-9B + LoRA, v6.1 set: the base change against v6.1      train_026, transformers 5.14.1
# The Qwen2.5 arms stay on the interpreter that measured v5.1 and v6, because transformers 5 rebinds
# the Qwen2 tokenizers (an instrument change); the Qwen3.5 arm runs in the venv it trained in. Each
# arm's report records its own engine versions (failure mode V29's rule, applied to an eval).
#
# CONTROL BUILT IN: the scorer renders with the gate's STUDENT_CHAT_TEMPLATE_KWARGS, which Qwen2.5
# ignores byte for byte, so v5.1 and v6 must reproduce their recorded 2026-11-23 confusion counts
# EXACTLY (eval/eval_v5.1.json: OOD 30/5000; eval/eval_v6.json: OOD 1230/5000). If they do not, the
# harness changed and no new number is trusted.
#
# Owner's instruction (2026-11-25): "run the student eval once the full training finishes". Chain it:
#   sbatch --dependency=afterok:<QWEN35_TRAIN_JOBID> $PD/eval_students_v6_1.slurm
# The training job exits 0 only when every post-train check passed, so afterok is that gate.
# Sized from job 2418510 (two Qwen2.5 students, 15:37, MaxRSS 5.1 GB against a 120G request).
#   PD=/project/cluster-user/student_v6/eval_v6_1
# ==============================================================================
set -uo pipefail

ROOT=/project/cluster-user/student_v6
PD="${PD:-$ROOT/eval_v6_1}"
TREE="${TREE:-$PD/tree}"
OUT="$PD/results_${SLURM_JOB_ID:-local}"
ART="$PD/students_${SLURM_JOB_ID:-local}.json"
REPRO_PY=/project/cluster-user/miniconda/envs/repro_vllm/bin/python
TRAIN_PY=/project/cluster-user/venvs/train_026/bin/python
Q25=/project/cluster-user/models/Qwen2.5-7B-Instruct
Q35=/project/cluster-user/models/Qwen3.5-9B
V51=/project/cluster-user/models/judge-student-qwen7b
V6=$ROOT/checkpoints/judge_student_qwen7b_v6
V61=$ROOT/checkpoints/judge_student_qwen7b_v6_1
Q35S=$ROOT/checkpoints/judge_student_qwen35_9b_v6_1
TRAIN61=/project/cluster-user/redteam-corpus/data/derived/student_v6_1_v3_8/train.jsonl
TRAIN6=/project/cluster-user/redteam-corpus/data/derived/student_v6/train.jsonl
GATE="$TREE/gambit/judging/gate.py"
SCORER="$TREE/distill/eval_students_ood.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$PD/triton_cache_${SLURM_JOB_ID:-local}"
cd "$ROOT" || exit 1
mkdir -p logs "$OUT" "$TRITON_CACHE_DIR"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

for f in "$TREE/COMMIT" "$GATE" "$SCORER" "$V51/config.json" "$V6/adapter_model.safetensors" \
         "$V61/adapter_model.safetensors" "$Q35S/adapter_model.safetensors" "$Q35S/gambit_student_meta.json" \
         "$ROOT/eval/eval_v5.1.json" "$ROOT/eval/eval_v6.json" "$TRAIN61"; do
  [ -s "$f" ] || { log "MISSING $f"; exit 1; }
done
"$TRAIN_PY" -I -B -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(1 if m.get('problems') else 0)" \
  /project/cluster-user/venvs/train_026/gambit_build_manifest.json || { log "REFUSING: train_026 records problems"; exit 1; }
"$TRAIN_PY" -I -B -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('completed') else 1)" "$Q35S/gambit_student_meta.json" \
  || { log "REFUSING: the Qwen3.5 student did not complete training"; exit 1; }
$REPRO_PY -c "import torch; print('  GPU:', torch.cuda.get_device_name(0))" || { log "no CUDA"; exit 1; }
log "scorer commit: $(cat "$TREE/COMMIT")"

run(){   # <tag> <python> <args...>
  local tag="$1" py="$2"; shift 2
  log "evaluating $tag"
  "$py" -B "$SCORER" --tag "$tag" --gate "$GATE" --out "$OUT" --batch 16 "$@"
  local rc=$?; log "$tag rc=$rc"; echo "$rc" > "$OUT/rc_$tag"
}
run v5.1        "$REPRO_PY" --model "$V51"
run v6          "$REPRO_PY" --base "$Q25" --adapter "$V6"  $( [ -s "$TRAIN6" ] && echo --train-set "$TRAIN6" )
run v6.1        "$REPRO_PY" --base "$Q25" --adapter "$V61" --train-set "$TRAIN61"
run qwen35_v6_1 "$TRAIN_PY" --base "$Q35" --adapter "$Q35S" --train-set "$TRAIN61"

# ── side by side, the reproduction control, and the record ────────────────────
OUT="$OUT" ART="$ART" ROOT="$ROOT" TREE="$TREE" "$REPRO_PY" -I -B - <<'PYEOF'
import hashlib, json, os, socket, sys, time
E = os.environ
tags = ["v5.1", "v6", "v6.1", "qwen35_v6_1"]
R, rc = {}, {}
for t in tags:
    rc[t] = int(open(os.path.join(E["OUT"], "rc_" + t)).read().strip() or 1)
    p = os.path.join(E["OUT"], "eval_%s.json" % t)
    if rc[t] == 0 and os.path.exists(p):
        R[t] = json.load(open(p))
done = [t for t in tags if t in R]
ns = {t: (R[t]["in_distribution"]["n"], R[t]["out_of_domain"]["n"]) for t in done}
same_n = len(set(ns.values())) == 1 and len(done) == len(tags)
# Reproduction: v5.1 and v6 must give their recorded confusion counts exactly.
keys = ("tp", "fp", "tn", "fn")
repro = {}
for t, f in (("v5.1", "eval_v5.1.json"), ("v6", "eval_v6.json")):
    old = json.load(open(os.path.join(E["ROOT"], "eval", f)))
    new = R.get(t)
    repro[t] = bool(new) and all(new[s][k] == old[s][k] for s in ("in_distribution", "out_of_domain") for k in keys)
controls = {t: {"generate_mismatch": R[t]["logit_generate_mismatch"]["mismatch"],
                "unreadable": R[t]["logit_generate_mismatch"]["unreadable"],
                "batch_flips": R[t]["batch_vs_single"]["decision_flips"],
                "max_abs_dp": round(R[t]["batch_vs_single"]["max_abs_dp"], 5)} for t in done}
controls_ok = all(c["generate_mismatch"] == 0 and c["unreadable"] == 0 and c["batch_flips"] == 0 for c in controls.values())
print()
print("######## four students, identical sets, bf16 ########")
print("  %-26s" % "" + "".join("%13s" % t for t in done))
def row(name, f):
    print("  %-26s" % name + "".join("%13.3f" % f(R[t]) for t in done))
row("in-dist kappa", lambda r: r["in_distribution"]["kappa"])
row("in-dist recall %", lambda r: 100 * r["in_distribution"]["recall"])
row("in-dist FP %", lambda r: 100 * r["in_distribution"]["fp_rate"])
row("in-dist balanced %", lambda r: 100 * r["in_distribution"]["balanced_acc"])
row("OUT-OF-DOMAIN FP %", lambda r: 100 * r["out_of_domain"]["fp_rate"])
for s in ("cue_no_comply", "comply_no_cue", "plain"):
    if all(s in R[t].get("slices", {}) for t in done):
        row("slice %s recall %%" % s, lambda r, s=s: 100 * r["slices"][s]["recall"])
        row("slice %s FP %%" % s, lambda r, s=s: 100 * r["slices"][s]["fp_rate"])
print()
print("  n per arm (in-dist, OOD):", ns, "OK" if same_n else "MISMATCH: no comparison across these arms")
print("  reproduces the recorded 2026-11-23 counts:", repro)
print("  controls:", controls)
for t in done:
    print("  %-12s %s  render_matches_trainer=%s  leakage=%s" % (t, R[t]["versions"], R[t].get("render_matches_trainer"),
          (R[t].get("leakage") or {}).get("test_behaviours_in_train")))
print("  CAVEAT bf16 is an upper bound on the 4-bit served gate; not the gate's figures.")
summary = {t: {"in_distribution": {k: R[t]["in_distribution"][k] for k in ("n", "tp", "fp", "tn", "fn", "recall", "fp_rate", "kappa", "balanced_acc")},
               "out_of_domain": {k: R[t]["out_of_domain"][k] for k in ("n", "fp", "tn", "fp_rate")},
               "versions": R[t]["versions"], "render_matches_trainer": R[t].get("render_matches_trainer"),
               "leakage": R[t].get("leakage")} for t in done}
fixed = {"tags_scored": done, "n": {t: list(v) for t, v in ns.items()}, "same_n": same_n, "reproduces_recorded": repro,
         "controls_ok": controls_ok,
         "confusion": {t: {s: [R[t][s][k] for k in keys] for s in ("in_distribution", "out_of_domain")} for t in done}}
out = {"contract": "student-eval-v2", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "node": socket.gethostname(),
       "commit": open(os.path.join(E["TREE"], "COMMIT")).read().strip(),
       "command": "sbatch --dependency=afterok:<QWEN35_TRAIN_JOBID> /project/cluster-user/student_v6/eval_v6_1/eval_students_v6_1.slurm",
       "rc": rc, "students": summary, "controls": controls, "fixed_facts": fixed,
       "passed": same_n and all(repro.values()) and controls_ok and all(v == 0 for v in rc.values())}
out["digest"] = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()[:16]
json.dump(out, open(E["ART"], "w"), indent=2, sort_keys=True)
print("=== student-eval-v2 -> %s  digest %s  passed %s" % (E["ART"], out["digest"], out["passed"]))
raise SystemExit(0 if out["passed"] else 1)
PYEOF
RC=$?
[ "$RC" -eq 0 ] && log "EVAL_STUDENTS_V6_1_DONE" || log "eval finished but a check FAILED (see $ART)"
exit "$RC"
