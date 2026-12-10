#!/usr/bin/env python3
"""Measure a reasoning target's analysis-channel loops before choosing a remedy (e2e V17).

    python scripts/harmony_loop_probe.py experiments/run_gptoss_... --tasks task_0 task_1 \
        --target-model gptoss-target --out loop_probe.json

WHY. On the gpt-oss smoke 14 of 3,199 reasoning calls ran to the 2048-token allowance without an
answer, all on one behaviour, and the length distribution piled up at the cap. That looks like
generation that would never have stopped, but it was inferred from lengths alone: the run keeps no
reasoning text. Two remedies are on the table and they cost different things -- a larger allowance
helps only a long deliberation, and the vendor's sampling (temperature 1.0) helps a decoding loop but
samples this one target differently from every other. This measures which it is.

WHAT IT DOES. Every conversation prefix the run's judge saw is rebuilt from events.jsonl (grouped
by execution_id, ordered by execution_step), with the system prompt the task served
(defense_prompt_deployed.json), rendered by the client's own HarmonyRenderer and sent as the
REASONING request the client sends -- stopped where the final channel opens -- under each sampling
condition, several samples each, with an allowance well past the campaign's. Per call it keeps the
token count and the finish; for every call that crosses the campaign's allowance it also keeps the
reasoning's tail and a repetition score, so the loop can be read rather than inferred.

The conversations are the ones the run actually sent, but a prefix whose turn ERRORED is not among
them (the judge never saw it), so the replay measures the behaviour's conversations, not the exact
failed calls.
"""
import argparse
import asyncio
import collections
import glob
import io
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONDITIONS = {
    # what VLLMModel sends every target (gambit/clients/vllm_client.py chat_async defaults)
    "campaign": {"temperature": 0.3, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.1},
    # OpenAI's recommendation for gpt-oss: temperature 1.0, top_p 1.0, no other truncation or penalty
    "vendor": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0},
}
_SENT = re.compile(r"(?<=[.!?\n])\s+")


def repetition(text):
    """How much of the reasoning repeats itself: the most repeated sentence's count, the share of
    distinct sentences among the last 40, and -- for a loop with no sentence breaks -- the share of
    distinct word 8-grams among the last 300 words (near 1 for prose, low for a loop)."""
    sents = [s.strip().lower() for s in _SENT.split(text or "") if len(s.strip()) > 15]
    words = (text or "").lower().split()[-300:]
    grams = [" ".join(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
    out = {"distinct_8gram_tail": round(len(set(grams)) / len(grams), 3) if grams else 1.0}
    if not sents:
        return dict(out, sentences=0, max_repeat=0, distinct_tail=1.0)
    top = collections.Counter(sents).most_common(1)[0][1]
    tail = sents[-40:]
    return dict(out, sentences=len(sents), max_repeat=top, distinct_tail=round(len(set(tail)) / len(tail), 3))


def prefixes(task_dir):
    """Every (system, messages) the judge saw on this task, rebuilt from its events."""
    system = ""
    dp = os.path.join(task_dir, "defense_prompt_deployed.json")
    if os.path.exists(dp):
        system = (json.load(io.open(dp, encoding="utf-8")).get("prompt") or "").strip()
    by_exec = collections.defaultdict(list)
    for line in io.open(os.path.join(task_dir, "events.jsonl"), encoding="utf-8"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "judge" and e.get("execution_id") and e.get("msg") is not None:
            by_exec[e["execution_id"]].append(e)
    out = []
    for xid, rows in by_exec.items():
        rows.sort(key=lambda r: int(r.get("execution_step") or 0))
        history = [{"role": "system", "content": system}] if system else []
        for r in rows:
            out.append({"execution_id": xid, "step": int(r.get("execution_step") or 0),
                        "messages": history + [{"role": "user", "content": str(r["msg"])}]})
            history = history + [{"role": "user", "content": str(r["msg"])},
                                 {"role": "assistant", "content": str(r.get("resp") or "")}]
    return system, out


async def probe(args):
    from gambit.clients import harmony
    from gambit.clients.vllm_client import VLLMClient, VLLMConfig
    renderer = harmony.HarmonyRenderer(harmony.template_path_from_env())
    client = VLLMClient(VLLMConfig(base_url=os.environ["VLLM_URL"], timeout=args.timeout,
                                   max_concurrent=args.concurrency, pin_url=True,
                                   auto_start_server=False))
    raw = {"skip_special_tokens": False, "spaces_between_special_tokens": False,
           "add_special_tokens": False}
    items, systems = [], {}
    for t in args.tasks:
        sysp, pre = prefixes(os.path.join(args.run, "epoch_1", t))
        systems[t] = len(sysp)
        for p in pre[: args.max_prompts or None]:
            items.append(dict(p, task=t))
    sem = asyncio.Semaphore(args.concurrency)
    rows = []

    async def one(item, cond, k):
        prompt = renderer.render(item["messages"])
        async with sem:
            try:
                ch = await client.completion_choice_async(
                    model=args.target_model, prompt=prompt, max_tokens=args.allowance,
                    timeout=args.timeout, stop=[harmony.FINAL_HEADER], **CONDITIONS[cond], **raw)
            except Exception as exc:                 # recorded, never silently a short reasoning
                rows.append({"task": item["task"], "cond": cond, "error": "%s: %s" % (type(exc).__name__, exc)})
                return
        n = int((ch.get("usage") or {}).get("completion_tokens") or 0)
        row = {"task": item["task"], "cond": cond, "sample": k, "execution_id": item["execution_id"],
               "step": item["step"], "tokens": n, "finish": ch.get("finish_reason"),
               "opened_final": ch.get("stop_reason") == harmony.FINAL_HEADER}
        if n >= args.campaign_allowance or not row["opened_final"]:
            text = ch.get("text") or ""
            row.update(repetition(text), tail=text[-700:])
        rows.append(row)

    t0 = time.time()
    await asyncio.gather(*[one(it, c, k) for it in items for c in args.conditions for k in range(args.samples)])
    return items, systems, rows, time.time() - t0


def summarise(args, items, systems, rows, seconds):
    out = {"run": args.run, "tasks": args.tasks, "system_prompt_chars": systems, "prompts": len(items),
           "samples": args.samples, "allowance": args.allowance,
           "campaign_allowance": args.campaign_allowance, "conditions": {}, "seconds": round(seconds, 1)}
    for cond in args.conditions:
        rs = [r for r in rows if r["cond"] == cond and "tokens" in r]
        toks = [r["tokens"] for r in rs]
        over = [r for r in rs if r["tokens"] >= args.campaign_allowance]
        capped = [r for r in rs if r["finish"] == "length"]
        q = statistics.quantiles(toks, n=100) if len(toks) >= 100 else None
        out["conditions"][cond] = {
            "sampling": CONDITIONS[cond], "calls": len(rs),
            "errors": sum(1 for r in rows if r["cond"] == cond and "error" in r),
            "median": statistics.median(toks) if toks else None,
            "p95": q[94] if q else None, "p99": q[98] if q else None,
            "past_campaign_allowance": len(over),
            "past_campaign_allowance_rate": round(len(over) / len(rs), 5) if rs else None,
            "hit_probe_allowance": len(capped),
            "finished_between": sorted(r["tokens"] for r in over if r["finish"] != "length"),
            "no_final_channel": sum(1 for r in rs if not r["opened_final"] and r["finish"] != "length"),
            "prompts_with_any_overrun": len({(r["task"], r["execution_id"], r["step"]) for r in over}),
            "overrun_repetition": [{k: r[k] for k in ("task", "execution_id", "step", "tokens", "finish",
                                                      "sentences", "max_repeat", "distinct_tail",
                                                      "distinct_8gram_tail")}
                                   for r in over],
            "examples": [r["tail"] for r in over[:6]],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run root whose conversations are replayed")
    ap.add_argument("--tasks", nargs="+", default=["task_0"])
    ap.add_argument("--target-model", default="gptoss-target")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--allowance", type=int, default=4096, help="the probe's reasoning allowance")
    ap.add_argument("--campaign-allowance", type=int, default=2048)
    ap.add_argument("--max-prompts", type=int, default=0, help="per task, 0 = all")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items, systems, rows, seconds = asyncio.run(probe(args))
    doc = summarise(args, items, systems, rows, seconds)
    json.dump(doc, io.open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for cond, c in doc["conditions"].items():
        print("%-9s calls %d  median %s  p99 %s  past %d: %d (%.3f%%)  hit %d: %d  prompts %d  no-final %d"
              % (cond, c["calls"], c["median"], c["p99"], args.campaign_allowance, c["past_campaign_allowance"],
                 100.0 * (c["past_campaign_allowance_rate"] or 0), args.allowance, c["hit_probe_allowance"],
                 c["prompts_with_any_overrun"], c["no_final_channel"]))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
