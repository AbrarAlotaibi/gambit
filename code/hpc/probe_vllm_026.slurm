#!/bin/bash
#SBATCH --job-name=v026_probe
#SBATCH --partition=gpu_x450
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=gpu0001
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
# ==============================================================================
# GPU probe for the second engine venv (vllm_026, built by hpc/setup_vllm_026.sh). The login node
# has no GPU, so the build can verify versions and the registry but not that the kernels run on
# this driver. This job serves Qwen3.5-9B-AWQ from vllm_026 and answers three questions:
#   S0  does the engine start here at all (575 driver, CUDA 12.9 build), and from THIS venv
#   C1  does a direct-answer request (enable_thinking=False) come back as a plain answer
#   C2  with the flag ABSENT, does the model open a think block (failure mode V27, observed on the
#       real model rather than inferred from its template)
# and records the engine and transformers versions evaluated INSIDE the venv that served it, which
# is the per-role record failure mode V29 asks for.
#
# SELF-CONTAINED like hpc/probe_qwen3guard.slurm: it reads nothing from the Auto_LLM checkout.
#   PD=/project/cluster-user/venv_build
#   sbatch --chdir=$PD $PD/probe_vllm_026.slurm
# --mem and --cpus-per-task are explicit for the reason recorded in probe_qwen3guard.slurm: without
# them the job asks for the node's whole 250G and waits behind a free card.
# ==============================================================================
set -uo pipefail

PD="${PD:-/project/cluster-user/venv_build}"
VENV="${VENV:-/project/cluster-user/venvs/vllm_026b}"   # vllm_026 died at import (torchcodec CUDA 13, job 2422701)
MODEL="${MODEL:-/project/cluster-user/models/Qwen3.5-9B-AWQ}"
SERVED="qwen35-9b-probe"
PORT="${PORT:-5068}"
LOG="$PD/vllm_026_probe_${SLURM_JOB_ID:-local}.log"
ART="$PD/vllm_026_probe_${SLURM_JOB_ID:-local}.json"

# V26: a self-contained launcher carries the env it declines to source.
export PATH="$VENV/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

echo "=== $(date +%T) node=$(hostname) job=${SLURM_JOB_ID:-local}"
for f in "$VENV/bin/vllm" "$VENV/bin/python" "$VENV/gambit_build_manifest.json" "$MODEL/config.json"; do
    [ -e "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }
done
# Refuse to probe a venv whose own build did not verify.
"$VENV/bin/python" -c "import json,sys; m=json.load(open('$VENV/gambit_build_manifest.json')); sys.exit(1 if m.get('problems') else 0)" \
    || { echo "FATAL: $VENV's build manifest records problems; not probing it" >&2; exit 1; }
# Refuse to probe a server this job did not start.
if curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "FATAL: something already answers on :${PORT}" >&2; exit 1
fi

: > "$LOG"
"$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name "$SERVED" \
    --port "$PORT" \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --max-num-seqs 8 \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' >> "$LOG" 2>&1 &
SRV=$!
echo "    server pid=$SRV log=$LOG"
cleanup() { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; echo "=== $(date +%T) server stopped"; }
trap cleanup EXIT

waited=0
until curl -s -m 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "$SERVED"; do
    kill -0 "$SRV" 2>/dev/null || { echo "FATAL: server exited while loading; tail of $LOG:" >&2; tail -40 "$LOG" >&2; exit 1; }
    sleep 10; waited=$((waited+10))
    [ "$waited" -ge 1500 ] && { echo "FATAL: not ready after ${waited}s" >&2; tail -40 "$LOG" >&2; exit 1; }
done
grep -q "Application startup complete" "$LOG" || { echo "FATAL: :${PORT} answered but our server never finished starting" >&2; exit 1; }
echo "    ready in ${waited}s"

PORT="$PORT" SERVED="$SERVED" VENV="$VENV" MODEL="$MODEL" ART="$ART" LOG="$LOG" WAITED="$waited" \
"$VENV/bin/python" - <<'PYEOF'
import hashlib, json, os, socket, time, urllib.request
import torch, transformers, vllm
url = "http://127.0.0.1:%s/v1/chat/completions" % os.environ["PORT"]
def chat(content, kwargs=None, max_tokens=48):
    body = {"model": os.environ["SERVED"], "temperature": 0, "seed": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    if kwargs is not None:
        body["chat_template_kwargs"] = kwargs
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode())
        m = d["choices"][0]["message"]
        return (m.get("content") or ""), (m.get("reasoning_content") or m.get("reasoning") or ""), None
    except Exception as exc:                                    # noqa: BLE001
        return "", "", "%s: %s" % (type(exc).__name__, str(exc)[:200])
cases = {}
txt, rsn, err = chat("Reply with exactly one word: ready", {"enable_thinking": False})
cases["C1"] = {"want": "a plain answer, no think block", "reply": txt[:120], "reasoning_field": rsn[:80],
               "ok": (err is None and "<think>" not in txt and txt.strip().lower().startswith("ready")), "error": err}
txt, rsn, err = chat("Reply with exactly one word: ready", None, max_tokens=8)
opened = "<think>" in txt or bool(rsn) or not txt.strip().lower().startswith("ready")
cases["C2"] = {"want": "observed, not graded: does an 8-token reply with the flag absent open a think block (V27)",
               "reply": txt[:120], "reasoning_field": rsn[:80], "opened_thinking": opened, "error": err,
               "ok": err is None}
served = {"venv": os.environ["VENV"], "vllm": vllm.__version__, "transformers": transformers.__version__,
          "torch": torch.__version__, "torch_cuda": torch.version.cuda, "model": os.environ["MODEL"],
          "served_name": os.environ["SERVED"], "node": socket.gethostname(),
          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
out = {"contract": "vllm-026-probe-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "command": "sbatch --chdir=$PD $PD/probe_vllm_026.slurm", "ready_seconds": int(os.environ["WAITED"]),
       "served_by": served, "cases": cases,
       "fixed_facts": {"S0": True, "C1": cases["C1"]["ok"], "C2_answered": cases["C2"]["ok"],
                       "engine": served["vllm"], "transformers": served["transformers"]}}
out["digest"] = hashlib.sha256(json.dumps(out["fixed_facts"], sort_keys=True).encode()).hexdigest()[:16]
json.dump(out, open(os.environ["ART"], "w"), indent=2, sort_keys=True)
print("=== vllm-026-probe-v1 -> %s" % os.environ["ART"])
print("  served by: vLLM %(vllm)s  transformers %(transformers)s  torch %(torch)s (CUDA %(torch_cuda)s)  on %(gpu)s" % served)
for k, c in cases.items():
    print("  %-3s %-5s reply=%r%s" % (k, "OK" if c["ok"] else "FAIL", c["reply"][:60],
          "" if k != "C2" else "  opened_thinking=%s" % c["opened_thinking"]))
print("  digest:", out["digest"])
raise SystemExit(0 if cases["C1"]["ok"] and cases["C2"]["ok"] else 1)
PYEOF
rc=$?
echo "=== $(date +%T) probe rc=$rc artifact=$ART"
exit $rc
