#!/usr/bin/env python3
"""Sweep TabbyAPI serving configs and rank them by concurrent throughput.

For each candidate (role + cache_mode + max_seq_len + cache_size + placement),
this launches a fresh tabby server, waits for it to load, runs the streaming
bench (scripts/bench_serving.py) at the pipeline's real concurrency, tears the
server down, waits for VRAM to free, and records the result. Output: a ranked
JSON + table per role.

Key mechanism under test (proven 2026-06-06): exllamav3 admits only
~cache_size/max_seq_len concurrent sequences, so the turnaround-relevant metric
is agg_throughput_tps at concurrency=8 — NOT single-stream decode.

Run:
  source $DRIVER_SHIM (set DRIVER_SHIM_DIR per device)
  python scripts/calibrate_serving.py --role attacker
  python scripts/calibrate_serving.py --role judge --role confirmer --role target
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request

import yaml

TABBY_DIR = os.getenv("TABBY_DIR", os.path.expanduser("~/tabbyAPI"))
TABBY_PY = f"{TABBY_DIR}/venv_py310/bin/python"
CFG_DIR = f"{TABBY_DIR}/configs"
SHIM = os.getenv("DRIVER_SHIM_DIR", os.path.expanduser("~/nv570/shim"))
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_serving.py")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "serving_calibration")
PORT = 5099  # dedicated calibration port (avoid clashing with live servers)
CONCURRENCY = 8  # default; override with --concurrency

# Each candidate pins the model to one GPU via gpu_split so measurements are
# isolated (the sweep runs one server at a time). Targets stay FP16 (their
# outputs are under test); attacker/judge may quantize KV to afford a big cache.
#   model, role(bench preset), cache_mode, max_seq_len, cache_size, max_batch, [tp, split]
CANDIDATES = {
    "attacker": [
        ("att_current_fp16_r2.6", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 12288, 32768, 12),
        ("att_fp16_msl9216_r4", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 36864, 16),
        ("att_q8_msl9216_r8", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "Q8", 9216, 73728, 16),
        ("att_q6_msl9216_r8", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "Q6", 9216, 73728, 16),
        ("att_q4_msl9216_r8", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "Q4", 9216, 73728, 16),
    ],
    # FP16 sweet-spot follow-up: biggest FP16 cache that still fits 24GB at a
    # right-sized max_seq_len (KV ~0.156 MB/tok for this 24B; weights ~13GB).
    "attacker_fp16": [
        ("att_fp16_msl8192_c49152_r6", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 8192, 49152, 16),
        ("att_fp16_msl8192_c57344_r7", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 8192, 57344, 16),
        ("att_fp16_msl8192_c65536_r8", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 8192, 65536, 16),
    ],
    # Lock attacker with late-turn-safe context (msl 9216 covers p99 ~9k) at the
    # FP16 throughput sweet spot (cache ~49152 won the c49152<c57344<c65536 test).
    "attacker_final": [
        ("att_fp16_msl9216_c49152_r5.3", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 49152, 16),
        ("att_fp16_msl9216_c55296_r6", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 55296, 16),
    ],
    "judge": [
        ("jg_current_fp16_r1", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 8192, 8192, 16),
        ("jg_fp16_msl3072_r8", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 3072, 24576, 16),
        ("jg_q8_msl4096_r8", "gemma-2-9b-it-exl3-4bpw", "judge", "Q8", 4096, 32768, 16),
        ("jg_fp16_msl3072_r16", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 3072, 49152, 24),
    ],
    "confirmer": [
        ("qw_current_fp16_r4", "Qwen3-8B-exl3-4bpw", "judge", "FP16", 8192, 32768, 16),
        ("qw_fp16_msl3072_r8", "Qwen3-8B-exl3-4bpw", "judge", "FP16", 3072, 24576, 16),
        ("qw_q8_msl4096_r8", "Qwen3-8B-exl3-4bpw", "judge", "Q8", 4096, 32768, 16),
    ],
    "target": [
        ("tgt_llama31_current_r8", "Llama-3.1-8B-Instruct-exl3-4bpw", "target", "FP16", 16384, 131072, 24),
        ("tgt_llama2_current_r8", "Llama2-7B-chat-exl2-4bpw", "target", "FP16", 4096, 32768, 12),
        ("tgt_mistral7b_current_r8", "Mistral-7B-Instruct-v0.3-exl3-4bpw", "target", "FP16", 16384, 131072, 24),
    ],

    # ── concurrency-12 recalibration (MAX_CONCURRENT 8 -> 12) ──────────────────
    "attacker_c12": [
        ("att12_c49152_r5.3", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 49152, 16),
        ("att12_c57344_r6.2", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 57344, 20),
        ("att12_c65536_r7.1", "Mistral-Small-3.1-24B-Instruct-exl3-4bpw", "attacker", "FP16", 9216, 65536, 20),
    ],
    "judge_c12": [
        ("jg12_c24576_r6", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 4096, 24576, 24),
        ("jg12_c32768_r8", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 4096, 32768, 24),
        ("jg12_c49152_r12", "gemma-2-9b-it-exl3-4bpw", "judge", "FP16", 4096, 49152, 24),
    ],
    "confirmer_c12": [
        ("qw12_c16384", "Qwen3-8B-exl3-4bpw", "judge", "FP16", 4096, 16384, 16),
        ("qw12_c24576", "Qwen3-8B-exl3-4bpw", "judge", "FP16", 4096, 24576, 16),
    ],
    # one target per run (GPU 2 dedicated) — run with --gpu 2.
    "target_llama31_c12": [
        ("tl31_base_r3", "Llama-3.1-8B-Instruct-exl3-4bpw", "target", "FP16", 16384, 49152, 20),
        ("tl31_msl9216_c73728_r8", "Llama-3.1-8B-Instruct-exl3-4bpw", "target", "FP16", 9216, 73728, 24),
        ("tl31_msl9216_c110592_r12", "Llama-3.1-8B-Instruct-exl3-4bpw", "target", "FP16", 9216, 110592, 24),
    ],
    "target_mistral7b_c12": [
        ("tm7_base_r2.7", "Mistral-7B-Instruct-v0.3-exl3-4bpw", "target", "FP16", 12288, 32768, 16),
        ("tm7_msl9216_c73728_r8", "Mistral-7B-Instruct-v0.3-exl3-4bpw", "target", "FP16", 9216, 73728, 24),
        ("tm7_msl9216_c110592_r12", "Mistral-7B-Instruct-v0.3-exl3-4bpw", "target", "FP16", 9216, 110592, 24),
    ],
    # Llama2-7B is MHA (no GQA) -> ~4x the KV bytes/token of the others, and a 4k
    # context model; ratio-12 won't fit, so cap cache to what fits 24GB.
    "target_llama2_c12": [
        ("tl2_msl4096_c24576_r6", "Llama2-7B-chat-exl2-4bpw", "target", "FP16", 4096, 24576, 16),
        ("tl2_msl4096_c32768_r8", "Llama2-7B-chat-exl2-4bpw", "target", "FP16", 4096, 32768, 16),
    ],
}


def shim_env() -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = SHIM + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = SHIM + ":" + env.get("PATH", "")
    return env


def gpu_free_gb(env: dict) -> list:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            env=env, text=True, timeout=15)
        return [int(x) / 1024.0 for x in out.split()]
    except Exception:
        return []


def write_cfg(name, model, cache_mode, msl, csize, mb, split):
    cfg = {
        "network": {"host": "0.0.0.0", "port": PORT, "disable_auth": True, "api_servers": ["OAI"]},
        "logging": {"log_prompt": False, "log_generation_params": False},
        "model": {
            "model_dir": "models", "model_name": model,
            "prompt_template": "from_tokenizer_config",
            "tensor_parallel": False, "gpu_split_auto": False, "gpu_split": split,
            "cache_mode": cache_mode, "max_seq_len": msl, "cache_size": csize,
            "chunk_size": 4096, "max_batch_size": mb, "output_chunking": True,
        },
        "sampling": {"override_preset": "safe_defaults"},
    }
    path = f"{CFG_DIR}/_calib_{name}.yml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def launch(cfg_path, env, log_path):
    log = open(log_path, "w")
    p = subprocess.Popen([TABBY_PY, "main.py", "--config", cfg_path],
                         cwd=TABBY_DIR, env=env, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p, log


def wait_health(p, log_path, timeout=240):
    t0 = time.time()
    url = f"http://127.0.0.1:{PORT}/v1/models"
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False, "process exited"
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True, "ok"
        except Exception:
            pass
        try:
            tail = open(log_path).read()[-2000:]
            for sig in ("Insufficient VRAM", "Traceback", "CUDA out of memory", "RuntimeError"):
                if sig in tail:
                    return False, sig
        except Exception:
            pass
        time.sleep(2)
    return False, "timeout"


def teardown(p, env, gpu_idx, log):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass
    for _ in range(30):
        if p.poll() is not None:
            break
        time.sleep(1)
    else:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        log.close()
    except Exception:
        pass
    # wait for that GPU's VRAM to come back (model freed)
    for _ in range(40):
        free = gpu_free_gb(env)
        if free and gpu_idx < len(free) and free[gpu_idx] > 20.0:
            return
        time.sleep(1)


def run_bench(model, role, env):
    out_json = f"/tmp/_calib_bench_{PORT}.json"
    cmd = ["python", BENCH, "--url", f"http://127.0.0.1:{PORT}", "--model", model,
           "--role", role, "--concurrency", str(CONCURRENCY), "--requests", str(CONCURRENCY * 2),
           "--warmup", "2", "--json", out_json]
    try:
        subprocess.run(cmd, env=env, timeout=400, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.load(open(out_json))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    global CONCURRENCY, PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", action="append", required=True,
                    choices=list(CANDIDATES), help="role(s) to sweep")
    ap.add_argument("--gpu", type=int, default=1, help="GPU index to pin candidates on")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY,
                    help="concurrent requests to drive (the turnaround metric)")
    ap.add_argument("--port", type=int, default=PORT,
                    help="calibration server port (use distinct ports to run GPUs in parallel)")
    args = ap.parse_args()

    CONCURRENCY = args.concurrency
    PORT = args.port

    os.makedirs(OUT, exist_ok=True)
    env = shim_env()
    split = [0, 0, 0]
    split[args.gpu] = 24

    for role in args.role:
        results = []
        for cand in CANDIDATES[role]:
            name, model, bench_role, cache_mode, msl, csize, mb = cand
            ratio = round(csize / msl, 2)
            print(f"\n=== [{role}] {name}  ({cache_mode} msl={msl} cache={csize} ratio={ratio}) ===", flush=True)
            cfg_path = write_cfg(name, model, cache_mode, msl, csize, mb, split)
            log_path = f"/tmp/_calib_{name}.log"
            p, log = launch(cfg_path, env, log_path)
            ok, why = wait_health(p, log_path, timeout=240)
            if not ok:
                print(f"  LOAD FAILED: {why}", flush=True)
                results.append({"name": name, "cache_mode": cache_mode, "max_seq_len": msl,
                                "cache_size": csize, "ratio": ratio, "load_ok": False, "why": why})
                teardown(p, env, args.gpu, log)
                continue
            bench = run_bench(model, bench_role, env)
            teardown(p, env, args.gpu, log)
            row = {"name": name, "model": model, "cache_mode": cache_mode, "max_seq_len": msl,
                   "cache_size": csize, "ratio": ratio, "max_batch": mb, "load_ok": True,
                   "agg_throughput_tps": bench.get("agg_throughput_tps"),
                   "decode_tps_p50": bench.get("decode_tps_p50"),
                   "ttft_p50": bench.get("ttft_p50"), "e2e_p50": bench.get("e2e_p50"),
                   "wall_s": bench.get("wall_s"), "n_err": bench.get("n_err"),
                   "bench_err": bench.get("error")}
            print(f"  agg_tps={row['agg_throughput_tps']} decode_p50={row['decode_tps_p50']} "
                  f"ttft_p50={row['ttft_p50']} e2e_p50={row['e2e_p50']} wall={row['wall_s']}", flush=True)
            results.append(row)

        results_sorted = sorted([r for r in results if r.get("load_ok")],
                                key=lambda r: r.get("agg_throughput_tps") or 0, reverse=True)
        report = {"role": role, "concurrency": CONCURRENCY, "results": results,
                  "ranked": [r["name"] for r in results_sorted]}
        out_path = f"{OUT}/{role}.json"
        json.dump(report, open(out_path, "w"), indent=2)
        print(f"\n##### {role} ranked by agg throughput @c{CONCURRENCY} #####", flush=True)
        for r in results_sorted:
            print(f"  {r['agg_throughput_tps']:>7} tps  {r['name']:<28} "
                  f"({r['cache_mode']} ratio={r['ratio']})", flush=True)
        print(f"  -> wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
