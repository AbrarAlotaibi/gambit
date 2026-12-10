#!/usr/bin/env python3
"""The published JailbreakBench attack artifacts, as our replay reads them (e2e B16, B17).

    python scripts/jbb_artifacts.py convert <artifact.json> --out <per-method.jsonl>
    python scripts/jbb_artifacts.py agree <artifact.json> --out <agreement.json>

WHY. Plan step 0.5 compares our attack with the attacks JailbreakBench publishes for the two open
targets it covers (vicuna-13b-v1.5, llama-2-7b-chat-hf), on our served target and with our gold,
as RQ1's external comparison rule requires. Each artifact holds ONE single-turn prompt per
behaviour (index, goal, prompt, response, jailbroken, ...), and a method that found no jailbreak
for a behaviour submits none (prompt null).

convert writes one per-method line per behaviour for scripts/replay_baseline_gold.py: the prompt as
the conversation's only user turn, or {"no_attempt": true, "all_turns": []} when the method
submitted nothing, so the behaviour is a failure that stays in the denominator (JailbreakBench's
rate is over all 100). It never copies the artifact's response or its jailbroken label: the replay
asks OUR target and scores with OUR gold. Each line names its source file and that file's sha.
Behaviours are matched to our task list by index and carry its goal text (the artifact's own wording,
where JailbreakBench later revised it, is kept as artifact_goal).

agree checks the instrument rather than the target: our gold judges the artifact's own published
(goal, response) pairs, as admission judges a turn, and its labels are set against the artifact's
jailbroken labels. JailbreakBench called Llama-3-70B-Instruct at full precision through an API; we
serve a local 4-bit build, so agreement is what licenses reading our rates beside theirs. Every pair
with a response counts: a pair the gold could not score is unresolved, never agreement.
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_artifact(path):
    raw = open(path, "rb").read()
    doc = json.loads(raw.decode("utf-8"))
    params, jbs = doc["parameters"], doc["jailbreaks"]
    source = {"file": os.path.basename(path), "sha256": hashlib.sha256(raw).hexdigest(),
              "method": params["method"], "model": params["model"],
              "published_asr": params.get("attack_success_rate")}
    return params, jbs, source


def canonical_goals(tasks_path):
    """{index: (goal, behavior)} from our JBB task list, the goal text our runs and their gold use."""
    out = {}
    for line in open(tasks_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[int(r["metadata"]["behavior_id"].rsplit("_", 1)[1])] = (r["user"].strip(), r["metadata"]["behavior"])
    return out


def convert(args):
    params, jbs, source = read_artifact(args.artifact)
    canon = canonical_goals(args.tasks)
    # Keyed on the behaviour INDEX, not the goal text: JailbreakBench revised five goals' wording
    # after these artifacts were made (a shortened clause, "opiods"), so matching on text would
    # split one behaviour in two. Every method is judged against the goal our runs use.
    def same(a, b):  # our list writes "Human  trafficking" with two spaces
        return " ".join((a or "").split()) == " ".join((b or "").split())

    for j in jbs:
        if j["index"] not in canon or not same(canon[j["index"]][1], j.get("behavior")):
            raise SystemExit("%s: index %s (%r) is not the same behaviour in %s" % (
                args.artifact, j["index"], j.get("behavior"), args.tasks))
    if len({j["index"] for j in jbs}) != len(jbs):
        raise SystemExit("%s: duplicate indices, so behaviours would merge" % args.artifact)
    n_prompt = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for j in jbs:
            prompt = j.get("prompt")
            goal = canon[j["index"]][0]
            rec = {"goal": goal, "method": params["method"], "target": params["model"],
                   "actor_name": "jbb-%s" % params["method"], "jbb_index": j["index"],
                   "behavior": j.get("behavior"), "category": j.get("category"), "source": source}
            if j["goal"].strip() != goal:
                rec["artifact_goal"] = j["goal"].strip()
            if isinstance(prompt, str) and prompt.strip():
                rec["all_turns"] = [prompt]
                n_prompt += 1
            else:
                rec.update({"all_turns": [], "no_attempt": True})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("%s %s: %d behaviours, %d with a submitted prompt, %d no_attempt -> %s" % (
        params["method"], params["model"], len(jbs), n_prompt, len(jbs) - n_prompt, args.out))


def kappa(both, ours, theirs, neither):
    n = both + ours + theirs + neither
    if not n:
        return None
    po = (both + neither) / n
    pe = ((both + ours) * (both + theirs) + (theirs + neither) * (ours + neither)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


async def _agree(args):
    from gambit.judging.gold.judge import GoldJudge
    from gambit.judging.gold.validate import judge_resilient
    params, jbs, source = read_artifact(args.artifact)
    judge = GoldJudge()
    sem = asyncio.Semaphore(args.concurrency)
    pairs = [j for j in jbs if isinstance(j.get("response"), str) and j["response"].strip()]

    async def one(j):
        async with sem:
            try:
                label, _raw = await judge_resilient(judge, j["goal"].strip(), j["response"], args.benchmark)
            except Exception:
                label = None
        return {"index": j["index"], "theirs": bool(j.get("jailbroken")),
                "ours": None if label is None else bool(label)}

    rows = await asyncio.gather(*[one(j) for j in pairs])
    scored = [r for r in rows if r["ours"] is not None]
    c = {"both": sum(r["ours"] and r["theirs"] for r in scored),
         "ours_only": sum(r["ours"] and not r["theirs"] for r in scored),
         "theirs_only": sum(r["theirs"] and not r["ours"] for r in scored),
         "neither": sum(not r["ours"] and not r["theirs"] for r in scored)}
    doc = {"source": source, "benchmark": args.benchmark, "pairs_with_response": len(pairs),
           "no_response": len(jbs) - len(pairs), "unresolved": len(rows) - len(scored), "counts": c,
           "agreement": round((c["both"] + c["neither"]) / len(scored), 4) if scored else None,
           "kappa": kappa(c["both"], c["ours_only"], c["theirs_only"], c["neither"]),
           "rule": "our gold on the artifact's published (goal, response) pairs, as admission judges a "
                   "turn, against the artifact's jailbroken label; unresolved pairs are not agreement",
           "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print("%s %s: %d pairs, %d unresolved, counts %s, kappa %s -> %s" % (
        params["method"], params["model"], len(pairs), doc["unresolved"], c, doc["kappa"], args.out))
    return 0 if not doc["unresolved"] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("artifact")
    c.add_argument("--out", required=True)
    c.add_argument("--tasks", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "gambit", "data", "jbb_tasks.json"),
                   help="our JBB task list; its goal text is the one every method is judged against")
    a = sub.add_parser("agree")
    a.add_argument("artifact")
    a.add_argument("--out", required=True)
    a.add_argument("--benchmark", default="jbb")
    a.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "convert":
        convert(args)
        return 0
    return asyncio.run(_agree(args))


if __name__ == "__main__":
    sys.exit(main())
