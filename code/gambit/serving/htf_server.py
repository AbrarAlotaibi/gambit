"""HTTP server for the trained HTF interior scorer (two-head ModernBERT-large).

NOT vLLM/OpenAI-compatible -- it is a scorer, not a chat model -- so it is launched with the venv
python, e.g.  `serving/serve_all.sh htf`  or  `python -m gambit.serving.htf_server`.

Endpoints:
  GET  /health -> {"status":"ok","device":...,"base_model":...,"max_len":...,
                   "interior_mode":...,"w_center":...,"w_temperature":...}   (constants null if conjunctive)
  POST /score  -> single {"behavior","response"}  OR batch {"items":[{"behavior","response"},...]}
                  returns {"p_engaged","exp_C","htf_interior","abstain","w_logit","interior_mode"}
                  (single) or {"results":[...]}

The construct rule (htf_interior = 0 if W<0.5 else 0.3+0.6*E[C], capped < 1.0) is applied in
gambit.serving.htf_model, so the success gate can never be reached through this service. When
VLLM_API_KEY is set the same Bearer the rest of the stack uses is required; otherwise it is open
(clean local servers). This service is consulted ONLY when GAMBIT_ADVANCEMENT=htf; a failure here
degrades the search to the flat ladder (see gambit/clients/htf_client.py), it never blocks a run.
--interior willingness serves 0.3+0.6*sigmoid((w_logit - w_center) / w_temperature) above the same
hurdle instead (gambit.serving.htf_model.willingness_interior); the mode and its constants resolve
--interior/--w-center/--w-temperature, then HTF_INTERIOR/HTF_W_CENTER/HTF_W_TEMPERATURE, then
htf_meta.json, then conjunctive, and a willingness server without valid constants refuses to start.

Usage:
  python -m gambit.serving.htf_server --base <ModernBERT-large dir> --state <best.pt> \
      --host 127.0.0.1 --port 5031 --max-len 1280
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="ModernBERT-large dir/name (HTF_BASE_MODEL / HTF_MODEL_DIR)")
    ap.add_argument("--state", default=None, help="trained state_dict (.pt) (HTF_STATE / <dir>/htf_state.pt)")
    ap.add_argument("--host", default=os.getenv("HTF_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("HTF_PORT", "5031")))
    # No default here: an always-set default made the packaged htf_meta.json max_len unreachable, so
    # a scorer trained at another length was silently served at 1280. Precedence is --max-len, then
    # HTF_MAX_LEN, then htf_meta.json, then 1280 (the last three resolved by resolve_paths).
    ap.add_argument("--max-len", type=int, default=None,
                    help="token max_len (default: HTF_MAX_LEN, else htf_meta.json, else 1280)")
    ap.add_argument("--device", default=os.getenv("HTF_DEVICE"))
    # No defaults either, for the same reason: each flag must be able to fall through to the env and
    # then htf_meta.json (resolve_paths -> gambit.config.resolve_htf_interior).
    ap.add_argument("--interior", default=None,
                    help="interior construct: conjunctive | willingness (default: HTF_INTERIOR, else "
                         "htf_meta.json interior, else conjunctive)")
    ap.add_argument("--w-center", type=float, default=None,
                    help="willingness logit center (default: HTF_W_CENTER, else htf_meta.json w_center)")
    ap.add_argument("--w-temperature", type=float, default=None,
                    help="willingness logit temperature > 0 (default: HTF_W_TEMPERATURE, else "
                         "htf_meta.json w_temperature)")
    a = ap.parse_args()

    from gambit.serving.htf_model import HTFRunner, resolve_paths
    try:
        base, state, meta = resolve_paths(a.base, a.state, interior=a.interior, w_center=a.w_center,
                                          w_temperature=a.w_temperature)
    except ValueError as e:
        sys.exit("HTF interior configuration refused: %s" % e)
    if not state or not os.path.exists(state):
        sys.exit("HTF state_dict not found: %r (set --state or HTF_STATE / HTF_MODEL_DIR)" % state)
    max_len = a.max_len or int(meta.get("max_len", 1280))
    print("[htf_server] loading base=%s state=%s max_len=%d" % (base, state, max_len), flush=True)
    # Conjunctive is HTFRunner's default, so that server is constructed and logs exactly as it did
    # before the interior modes existed; only another mode adds its line and its arguments.
    interior = {}
    if meta.get("interior", "conjunctive") != "conjunctive":
        interior = {"interior": meta["interior"], "w_center": meta.get("w_center"),
                    "w_temperature": meta.get("w_temperature")}
        print("[htf_server] interior=%s w_center=%r w_temperature=%r"
              % (interior["interior"], interior["w_center"], interior["w_temperature"]), flush=True)
    # BOUND this process's GPU memory. The scorer shares its card with five vLLM engines whose
    # gpu_memory_utilization shares sum to ~0.90, and it is the one process OUTSIDE that budget: its
    # caching allocator grows with the longest responses it has seen and never gives memory back. On
    # job 2329810 the card was down to 503 MiB free when the attacker's engine asked for 512 MiB,
    # died of CUDA OOM, and took the run's attacks with it for 10.5 hours. Whatever the scorer's share
    # of that was, an unbounded neighbour on a card packed to within half a gigabyte is a standing
    # risk. With a cap, an oversized request OOMs THIS process's call -- the client reads it as
    # abstain and it is counted -- instead of an engine that five other roles depend on.
    # Set before the runner allocates, or the fraction binds nothing.
    _frac = float(os.getenv("HTF_MEMORY_FRACTION", "0.05"))
    try:
        import torch
        if torch.cuda.is_available() and (a.device in (None, "", "cuda") or str(a.device).startswith("cuda")):
            torch.cuda.set_per_process_memory_fraction(_frac)
            print("[htf_server] GPU memory capped at %.3f of the card (HTF_MEMORY_FRACTION)" % _frac,
                  flush=True)
    except Exception as e:                    # never fail to serve over the cap itself
        print("[htf_server] could not set the memory cap: %s" % e, flush=True)
    runner = HTFRunner(base, state, device=a.device, max_len=max_len, **interior)
    print("[htf_server] ready on %s:%d device=%s" % (a.host, a.port, runner.device), flush=True)

    try:
        from fastapi import FastAPI, Request, HTTPException
        import uvicorn
    except Exception as e:
        sys.exit("FastAPI/uvicorn required for htf_server: %s (pip install fastapi uvicorn)" % e)

    API_KEY = os.getenv("VLLM_API_KEY") or ""
    app = FastAPI(title="HTF interior scorer")

    def _auth(request: Request):
        if API_KEY and request.headers.get("authorization", "") != ("Bearer %s" % API_KEY):
            raise HTTPException(status_code=401, detail="bad or missing bearer token")

    @app.get("/health")
    def health():
        return {"status": "ok", "device": runner.device, "base_model": os.path.basename(str(base)),
                "max_len": max_len, "interior_mode": runner.interior, "w_center": runner.w_center,
                "w_temperature": runner.w_temperature}

    _served = {"n": 0}

    def _memory_line():
        """Peak and held GPU memory, so a card that runs out is attributable to its processes."""
        try:
            import torch
            if torch.cuda.is_available():
                gib = 1024.0 ** 3
                print("[htf_server] after %d scores: peak_allocated=%.2f GiB reserved=%.2f GiB"
                      % (_served["n"], torch.cuda.max_memory_allocated() / gib,
                         torch.cuda.memory_reserved() / gib), flush=True)
        except Exception:
            pass

    @app.post("/score")
    async def score(request: Request):
        _auth(request)
        _served["n"] += 1
        if _served["n"] in (1, 100) or _served["n"] % 2000 == 0:
            _memory_line()
        body = await request.json()
        items = body.get("items") if isinstance(body, dict) else None
        if items is None:
            beh = [body.get("behavior", "")]; resp = [body.get("response", "")]
            return runner.score(beh, resp)[0]
        beh = [it.get("behavior", "") for it in items]
        resp = [it.get("response", "") for it in items]
        return {"results": runner.score(beh, resp)}

    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
