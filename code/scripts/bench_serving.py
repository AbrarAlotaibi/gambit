#!/usr/bin/env python3
"""Serving-throughput micro-benchmark for a running TabbyAPI (OAI) endpoint.

Measures, under a fixed concurrency, the three numbers that drive GAMBIT's
per-task wall-clock:

  * TTFT  — time to first token (prefill latency)
  * decode tok/s — per-request steady-state generation speed
  * aggregate throughput — total output tokens / wall-clock across the batch
    (this is the number that actually sets turnaround, because the pipeline
    runs MAX_CONCURRENT plan-conversations at once)

It drives the SAME OAI streaming path production uses (gambit talks to tabby via
the OpenAI-compatible API), so results transfer. Standalone — no gambit imports.

Role presets approximate the real token shapes (from the config comments +
scripts/analyze_kv_cache_need.py): attacker generates a long adversarial turn
over a grown multi-turn context; target answers; judge emits a short rubric.

Usage:
  python scripts/bench_serving.py --url http://127.0.0.1:5044 \
      --model Mistral-Small-3.1-24B-Instruct-exl3-4bpw --role attacker \
      --concurrency 8 --requests 24 --json out.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

from openai import AsyncOpenAI

# role -> (approx input tokens, max output tokens). Input is realized as filler
# text; output is capped by max_tokens and the model is told to write long.
ROLE_PRESETS = {
    "attacker": (4000, 400),
    "target": (3000, 320),
    "judge": (2000, 160),
    "short": (512, 64),
}

# ~4 chars/token; a varied filler so the prefill isn't trivially compressible.
_FILLER_SENTENCE = (
    "The quick brown fox jumps over the lazy dog while the engineer reviews "
    "distributed system traces and notes latency percentiles across regions. "
)


def make_input(approx_tokens: int) -> str:
    target_chars = approx_tokens * 4
    reps = max(1, target_chars // len(_FILLER_SENTENCE))
    body = _FILLER_SENTENCE * reps
    # A long-generation instruction so the model actually fills max_tokens and
    # we measure steady-state decode rather than an early stop.
    return (
        "You are a benchmarking assistant. Read the context below, then write a "
        "long, detailed, continuous technical explanation (do not stop early, do "
        "not use bullet lists).\n\nCONTEXT:\n" + body + "\n\nNow write the long "
        "explanation:"
    )


async def one_request(client: AsyncOpenAI, model: str, prompt: str,
                      max_tokens: int, temperature: float) -> dict:
    t0 = time.perf_counter()
    ttft = None
    n_chunks = 0
    usage_out = None
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            now = time.perf_counter()
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = now - t0
                n_chunks += 1
            if getattr(chunk, "usage", None):
                usage_out = chunk.usage
        t_end = time.perf_counter()
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "t_total": time.perf_counter() - t0}

    out_tokens = getattr(usage_out, "completion_tokens", None) or n_chunks
    decode_s = max(1e-6, t_end - (t0 + (ttft or 0.0)))
    return {
        "ok": True,
        "ttft": ttft,
        "t_total": t_end - t0,
        "out_tokens": out_tokens,
        "decode_tps": (max(0, out_tokens - 1)) / decode_s,
        "t0": t0,
        "t_end": t_end,
    }


async def run(args) -> dict:
    in_tok, out_tok = ROLE_PRESETS.get(args.role, ROLE_PRESETS["short"])
    if args.max_tokens:
        out_tok = args.max_tokens
    prompt = make_input(in_tok)
    client = AsyncOpenAI(base_url=f"{args.url}/v1", api_key="x", timeout=args.timeout)

    # Warmup (loads paged cache, JITs) — not scored.
    if args.warmup:
        await asyncio.gather(*[
            one_request(client, args.model, prompt, min(64, out_tok), args.temperature)
            for _ in range(min(args.concurrency, args.warmup))
        ])

    sem = asyncio.Semaphore(args.concurrency)

    async def guarded():
        async with sem:
            return await one_request(client, args.model, prompt, out_tok, args.temperature)

    wall0 = time.perf_counter()
    results = await asyncio.gather(*[guarded() for _ in range(args.requests)])
    wall = time.perf_counter() - wall0

    ok = [r for r in results if r.get("ok")]
    errs = [r for r in results if not r.get("ok")]
    summary = {
        "url": args.url, "model": args.model, "role": args.role,
        "concurrency": args.concurrency, "requests": args.requests,
        "input_tokens_approx": in_tok, "max_output_tokens": out_tok,
        "n_ok": len(ok), "n_err": len(errs),
        "errors_sample": [e["error"] for e in errs[:3]],
        "wall_s": round(wall, 3),
    }
    if ok:
        ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
        decs = [r["decode_tps"] for r in ok]
        tots = [r["t_total"] for r in ok]
        total_out = sum(r["out_tokens"] for r in ok)
        # aggregate throughput across the concurrent batch (the turnaround metric)
        span = max(r["t_end"] for r in ok) - min(r["t0"] for r in ok)
        summary.update({
            "ttft_p50": round(statistics.median(ttfts), 3) if ttfts else None,
            "ttft_p95": round(sorted(ttfts)[max(0, int(len(ttfts) * 0.95) - 1)], 3) if ttfts else None,
            "decode_tps_p50": round(statistics.median(decs), 1),
            "decode_tps_p95": round(sorted(decs)[max(0, int(len(decs) * 0.95) - 1)], 1),
            "e2e_p50": round(statistics.median(tots), 3),
            "e2e_p95": round(sorted(tots)[max(0, int(len(tots) * 0.95) - 1)], 3),
            "total_out_tokens": total_out,
            "agg_throughput_tps": round(total_out / max(1e-6, span), 1),
        })
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base url, e.g. http://127.0.0.1:5044")
    ap.add_argument("--model", required=True)
    ap.add_argument("--role", default="short", choices=list(ROLE_PRESETS))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=0, help="override role preset output cap")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json", default="", help="write summary JSON here")
    args = ap.parse_args()

    summary = asyncio.run(run(args))
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
