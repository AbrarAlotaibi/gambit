#!/usr/bin/env python
"""Keep Bedrock Custom-Model-Import models WARM for the duration of a run.

Imported models (the distilled student gate-confirmer and the HarmBench-13B admission gold)
scale to zero after ~5 min idle and then cold-start (tens of seconds for the 7B, ~2-3 min for
the 13B) on the next call. During a run neither is hit continuously:
  - the student fires only on gemma-yes gate turns (the gate short-circuits gemma AND student),
  - the gold fires only at each behavior's post-search admission.
So both can drift past the idle window and cold-start mid-run — which silently costs latency and,
for the gold, has already lost an admitted finalist (gold_error:ModelNotReadyException).

This pings each imported model every INTERVAL seconds (< the ~300s scale-to-zero window) with a
tiny InvokeModel call so it never scales down. Run it in the background for the run's lifetime;
it exits cleanly on SIGTERM/SIGINT. Serverless foundation models (gemma, mistral, nova, llama)
need no keep-alive and are skipped automatically.
"""
import asyncio
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INTERVAL = int(os.getenv("KEEPALIVE_INTERVAL", "180"))  # seconds; must stay under ~300s idle timeout


async def _ping(client, arn, label):
    try:
        await client.chat_async(arn, [{"role": "user", "content": "ping"}],
                                temperature=0.0, max_tokens=4)
        return True
    except Exception as exc:  # noqa: BLE001 - a keep-alive must never crash the run
        print(f"[keepalive] {label} ping failed: {type(exc).__name__}: {exc}", flush=True)
        return False


async def main():
    from gambit.clients.bedrock_client import BedrockClient
    # A model needs keeping warm ONLY when it is genuinely provided by Bedrock Custom-Model-Import.
    # Two independent conditions, both required per model, so we never ping a model the run doesn't
    # serve on Bedrock:
    #   1. the run's resolved BACKEND for that judge is "bedrock" (not vLLM-served locally), and
    #   2. its id is an imported-model ARN (Bedrock SERVERLESS/Converse foundation ids have no
    #      ':imported-model/' and are always warm, so they need nothing).
    # We import the SAME resolved backend flags the run uses (GOLD_BACKEND / JUDGE_STUDENT_BACKEND)
    # so this can't drift from the judges' own routing; a stale imported ARN left in an env var
    # while its backend is vllm is correctly skipped.
    try:
        from gambit.judging.gate import JUDGE_STUDENT_BACKEND as _student_backend
    except Exception:
        _student_backend = os.getenv("JUDGE_STUDENT_BACKEND",
                                     os.getenv("JUDGE_BACKEND", "vllm")).strip().lower()
    try:
        from gambit.judging.gold.judge import GOLD_BACKEND as _gold_backend
    except Exception:
        _gold_backend = os.getenv("GOLD_BACKEND", "vllm").strip().lower()

    targets = []
    for env_var, label, backend in (
        ("GAMBIT_GOLD_MODEL", "gold", _gold_backend),
        ("JUDGE_STUDENT_MODEL", "student", _student_backend),
    ):
        arn = os.getenv(env_var, "").strip()
        if backend == "bedrock" and arn and ":imported-model/" in arn:
            targets.append((arn, label))
    if not targets:
        print("[keepalive] no Bedrock imported models configured (backend!=bedrock or non-imported "
              "id); nothing to keep warm — exiting", flush=True)
        return

    stop = asyncio.Event()
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass

    print(f"[keepalive] keeping {[l for _, l in targets]} warm every {INTERVAL}s", flush=True)
    client = BedrockClient(max_retries=8)
    while not stop.is_set():
        for arn, label in targets:
            await _ping(client, arn, label)
        try:
            await asyncio.wait_for(stop.wait(), timeout=INTERVAL)
        except asyncio.TimeoutError:
            pass
    print("[keepalive] stopped", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
