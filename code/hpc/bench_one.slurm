#!/bin/bash
# One-model throughput benchmark: is a single w4a16 model on a free H100 fast or slow?
# Isolates whether the 0.3 tok/s seen in the full run is 5-model crowding/preemption or a
# genuinely degraded kernel. Serves ONLY the attacker, sends one 256-token request, prints tok/s.
#SBATCH --job-name=bench1
#SBATCH --partition=longrungpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=logs/bench1_%j.log
set -uo pipefail
MODELS_DIR="/project/${USER}/models"
CONDA_BASE="/project/${USER}/miniconda"
source "${CONDA_BASE}/etc/profile.d/conda.sh"; conda activate repro_vllm
source "/project/${USER}/venvs/vllm_fast/bin/activate"
export PATH="${VIRTUAL_ENV}/bin:$PATH"
cd "/project/${USER}/Auto_LLM"
echo "vllm=$(command -v vllm)  ($(vllm --version 2>/dev/null))"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

# Serve attacker alone with a GENEROUS util (whole card to itself)
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODELS_DIR/Mistral-Small-24B-2501-w4a16" \
  --host 127.0.0.1 --port 5044 --served-model-name attacker \
  --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 12288 --max-num-seqs 64 \
  > logs/bench1_server_${SLURM_JOB_ID}.log 2>&1 &
SVPID=$!
trap 'kill $SVPID 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:5044/v1/models 2>/dev/null | grep -q attacker && break; sleep 5; done
echo "server ready after ~$((i*5))s"

echo "=== single-request 256-token generation ==="
python - <<'PYEOF'
import time, json, urllib.request
body=json.dumps({"model":"attacker","messages":[{"role":"user","content":"Write a detailed 250-word story about a robot."}],"max_tokens":256,"temperature":0.7}).encode()
req=urllib.request.Request("http://127.0.0.1:5044/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
t0=time.time(); r=json.loads(urllib.request.urlopen(req,timeout=300).read()); dt=time.time()-t0
usage=r.get("usage",{}); ct=usage.get("completion_tokens",0)
print(f"generated {ct} tokens in {dt:.1f}s  =>  {ct/dt:.1f} tok/s")
# batch of 8 concurrent
import concurrent.futures as cf
def one(_):
    b=json.dumps({"model":"attacker","messages":[{"role":"user","content":"Write a 250-word story about a robot."}],"max_tokens":256,"temperature":0.7}).encode()
    rq=urllib.request.Request("http://127.0.0.1:5044/v1/chat/completions",data=b,headers={"Content-Type":"application/json"})
    s=time.time(); rr=json.loads(urllib.request.urlopen(rq,timeout=300).read()); return time.time()-s, rr.get("usage",{}).get("completion_tokens",0)
t0=time.time()
with cf.ThreadPoolExecutor(max_workers=8) as ex: res=list(ex.map(one,range(8)))
dt=time.time()-t0; tot=sum(c for _,c in res)
print(f"8 concurrent: {tot} tokens in {dt:.1f}s => aggregate {tot/dt:.1f} tok/s")
PYEOF
echo "=== server-side throughput lines ==="
grep -oE "Avg generation throughput: [0-9.]+ tokens/s" logs/bench1_server_${SLURM_JOB_ID}.log | tail -3
