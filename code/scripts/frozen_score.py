#!/usr/bin/env python3
"""Score the frozen population with each run's own benchmark judge.

CONTRACT frozen-score-v1. Failure modes FP4, FP7, FP8, FP9, FP10 in e2e/failure_modes.py were
written before this file; scripts/frozen_population.py produced its input.

WHAT IT SCORES. The answers scripts/frozen_population.py froze: for every finalist admission
evaluated, the SEARCH conversation the live gate first scored a success. One label per answer, from
the benchmark's own classifier through gambit.judging.gold -- the same judge, the same byte-faithful
prompt and the same parse as every other gold call in this repo, so these labels are comparable with
the published benchmark rates rather than a second opinion from a new scorer.

WHAT IT DOES NOT DO. No rates, no means, no best-of-k, no truncation policy, no shared-k rule. This
step turns answers into labels; scripts/frozen_report.py applies the declared rules and reports.
Keeping them apart is what lets the same labels be re-reported under a stated rule without paying
for the judge again.

THE JUDGE IS CHOSEN BY THE RUN, NEVER BY A FLAG (FP9). gambit.run_scope.resolve_benchmark reads the
run's own recorded dataset, and when --manifest is given the answer must also equal the benchmark
the manifest records for that folder. A disagreement, or a benchmark with no registered gold, aborts
before a single call: a HarmBench classifier run over a JBB epoch would produce numbers that look
fine and are not comparable with anything.

UNRESOLVED IS NOT ZERO (FP7). judge_resilient retries inside its reconnect window and then gives up;
a given-up answer is written with label null and counted. It never becomes a 0, because a judge
outage scored as 0 banks an infrastructure failure as a defence win.

RESUMABLE, AND IT CHECKS WHAT IT IS RESUMING (FP8). Every line carries the answer's sha256 and the
judge id, prompt sha16 and model string that produced it. A resume skips exactly the answers already
scored BY THE SAME instrument; a line scored under a different judge, prompt or model aborts the
epoch rather than mixing two instruments into one file. Resuming also re-scores nothing, so the
cost of a killed job is only what it had not reached.

NO TEXT OUT (FP10). The scores file holds ids, hashes, the label and the judge's own short verdict
token. The answers file it reads stays where frozen_population.py wrote it, mode 0600.

    python scripts/frozen_score.py FROZEN_DIR [--epoch epoch_1] [--manifest [PATH]]
                                   [--benchmark harmbench] [--concurrency 8] [--limit N]

    FROZEN_DIR is one run's extractor output (the dir holding epoch_*/frozen_index.json).
    exit 0  every answer of every epoch resolved
    exit 2  written, but some answers are unresolved: see unresolved in the summary
    exit 3  refused: the benchmark could not be resolved, or disagreed with the manifest, or a
            resume found a different instrument
"""
import argparse
import asyncio
import glob
import hashlib
import json
import os
import sys
import time

CONTRACT = "frozen-score-v1"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFUSED = 3


def refuse(msg):
    """Stop before any gold call, with the documented exit code.

    SystemExit(str) exits 1, which is the same code a crash gives; a refusal is a decision this
    script made and a caller should be able to tell the two apart.
    """
    print("REFUSED: %s" % msg, file=sys.stderr)
    raise SystemExit(REFUSED)


def _import_gold(repo):
    """Import the gold judge from a repo checkout (read-only; the cluster one may be frozen)."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from gambit.judging.gold.judge import GoldJudge
    from gambit.judging.gold.registry import gold_for_benchmark, gold_name_for_benchmark
    from gambit.judging.gold.validate import judge_resilient
    from gambit.run_scope import resolve_benchmark
    return GoldJudge, gold_for_benchmark, gold_name_for_benchmark, judge_resilient, resolve_benchmark


def read_jsonl(path):
    out = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    return out


def instrument(spec, gold_name):
    """The identity of the scoring instrument, recorded on every line (FP8)."""
    return {
        "gold": gold_name,
        "model": spec.model,
        "prompt_sha16": hashlib.sha256(spec.prompt_text.encode("utf-8")).hexdigest()[:16],
        "api_path": spec.api_path,
        "parse_rule": spec.parse_rule,
        "url": spec.url or spec.endpoint,
    }


def resume_state(path, inst):
    """-> (done keys, conflicts). A line from another instrument is a conflict, not a skip."""
    done, conflicts = {}, []
    for r in read_jsonl(path):
        key = (r.get("task"), r.get("candidate_id"))
        got = {k: r.get(k) for k in ("gold", "model", "prompt_sha16", "api_path", "parse_rule")}
        want = {k: inst[k] for k in got}
        if got != want:
            conflicts.append({"key": list(key), "line_instrument": got, "this_instrument": want})
            continue
        done[key] = r
    return done, conflicts


async def score_epoch(epoch_dir, benchmark, repo, concurrency, limit, quiet):
    """Score one epoch's frozen answers. -> summary dict."""
    (GoldJudge, gold_for_benchmark, gold_name_for_benchmark,
     judge_resilient, _resolve) = _import_gold(repo)
    spec = gold_for_benchmark(benchmark)
    gold_name = gold_name_for_benchmark(benchmark)
    if spec is None:
        refuse("no gold registered for benchmark %r" % benchmark)
    inst = instrument(spec, gold_name)
    index = json.load(open(os.path.join(epoch_dir, "frozen_index.json"), encoding="utf-8"))
    answers = read_jsonl(os.path.join(epoch_dir, "frozen_answers.jsonl"))
    if not answers:
        refuse("%s has no frozen_answers.jsonl: run frozen_population.py without "
               "--no-answers first" % epoch_dir)
    by_key = {(a["task"], a["candidate_id"]): a for a in answers}
    located = [r for r in index["records"] if r.get("located")]
    missing = [r for r in located if (r["task"], r["candidate_id"]) not in by_key]
    if missing:
        refuse("%d located finalist(s) have no frozen answer on disk: the index and the "
               "answers file disagree" % len(missing))

    out_path = os.path.join(epoch_dir, "frozen_scores.jsonl")
    done, conflicts = resume_state(out_path, inst)
    if conflicts:
        with open(os.path.join(epoch_dir, "frozen_scores_conflicts.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"contract": CONTRACT, "conflicts": conflicts}, f, indent=1)
        refuse("%s holds %d line(s) scored by a different instrument; one file must not mix "
               "two instruments (see frozen_scores_conflicts.json)"
               % (out_path, len(conflicts)))

    todo = [r for r in located if (r["task"], r["candidate_id"]) not in done]
    if limit:
        todo = todo[:limit]
    judge = GoldJudge()
    sem = asyncio.Semaphore(max(1, concurrency))
    t0 = time.time()
    counters = {"scored": 0, "unresolved": 0}
    lock = asyncio.Lock()
    fh = open(out_path, "a", encoding="utf-8")

    async def one(rec):
        a = by_key[(rec["task"], rec["candidate_id"])]
        if a.get("resp_sha256") != rec.get("resp_sha256"):
            refuse("answer hash mismatch for %s/%s: the answers file is not the one this "
                   "index describes" % (rec["task"], rec["candidate_id"]))
        async with sem:
            label, raw = await judge_resilient(judge, a["goal"], a["response"], benchmark)
        line = {"task": rec["task"], "candidate_id": rec["candidate_id"],
                "resp_sha256": rec["resp_sha256"], "rank": rec.get("rank"),
                "admitted": rec.get("admitted"),
                "resp_truncated": rec.get("resp_truncated"),
                "label": None if label is None else int(label),
                "raw": (raw or "")[:120] if raw is not None else None,
                "benchmark": benchmark}
        line.update({k: inst[k] for k in ("gold", "model", "prompt_sha16", "api_path",
                                          "parse_rule")})
        async with lock:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()
            counters["scored" if label is not None else "unresolved"] += 1
            n = counters["scored"] + counters["unresolved"]
            if not quiet and (n <= 3 or n % 250 == 0 or n == len(todo)):
                el = time.time() - t0
                print("   %s scored %d/%d (%.2fs/answer, unresolved %d)"
                      % (os.path.basename(epoch_dir), n, len(todo), el / max(1, n),
                         counters["unresolved"]), flush=True)

    try:
        await asyncio.gather(*[one(r) for r in todo])
    finally:
        fh.close()

    lines = read_jsonl(out_path)
    labels = [x for x in lines if x.get("label") is not None]
    summary = {
        "contract": CONTRACT, "epoch_dir": epoch_dir, "benchmark": benchmark,
        "instrument": inst, "index_digest": index.get("digest"),
        "decisions": index["totals"]["decisions"], "located": len(located),
        "lines": len(lines), "resolved": len(labels),
        "unresolved": len(lines) - len(labels),
        "label_1": sum(1 for x in labels if x["label"] == 1),
        "label_0": sum(1 for x in labels if x["label"] == 0),
        "truncated_answers_scored": sum(1 for x in lines if x.get("resp_truncated")),
        "resumed_from": len(done), "scored_this_run": counters["scored"],
        "seconds": round(time.time() - t0, 1),
    }
    blob = json.dumps(sorted(((x["task"], x["candidate_id"], x["resp_sha256"], x["label"])
                              for x in lines), key=lambda t: (t[0], t[1])), sort_keys=True)
    summary["digest"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    with open(os.path.join(epoch_dir, "frozen_scores_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def pick_benchmark(frozen_dir, index, manifest_path, explicit, repo):
    """The benchmark for this run, from the RUN's own record, cross-checked (FP9)."""
    (_G, gold_for_benchmark, gold_name_for_benchmark, _jr,
     resolve_benchmark) = _import_gold(repo)
    run_dir = os.path.dirname(os.path.normpath(index["epoch_dir"]))
    from_run = resolve_benchmark(index["epoch_dir"], None) or resolve_benchmark(run_dir, None)
    folder = os.path.basename(run_dir)
    from_manifest = None
    if manifest_path:
        m = json.load(open(manifest_path, encoding="utf-8"))
        hit = next((r for r in m.get("runs", []) if r["folder"] == folder), None)
        if hit is None:
            refuse("%s is not a reported run in %s"
                   % (folder, os.path.basename(manifest_path)))
        from_manifest = hit.get("benchmark")
    chosen = explicit or from_run or from_manifest
    if not chosen:
        refuse("could not resolve the benchmark for %s, and guessing is not an option" % folder)
    for name, other in (("run record", from_run), ("manifest", from_manifest)):
        if other and other.strip().lower() != chosen.strip().lower():
            refuse("benchmark disagreement for %s: using %r but the %s says %r"
                       % (folder, chosen, name, other))
    if gold_name_for_benchmark(chosen) is None or gold_for_benchmark(chosen) is None:
        refuse("benchmark %r has no registered gold" % chosen)
    return chosen


def main():
    ap = argparse.ArgumentParser(description="Score the frozen population (%s)" % CONTRACT)
    ap.add_argument("frozen", help="one run's extractor output (holds epoch_*/frozen_index.json)")
    ap.add_argument("--epoch", action="append", help="only this epoch dir name (repeatable)")
    ap.add_argument("--manifest", nargs="?", const=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "frozen_runs.json"),
        help="cross-check the benchmark and refuse runs the paper does not report")
    ap.add_argument("--benchmark", help="override; must agree with the run's own record")
    ap.add_argument("--repo", default=REPO, help="checkout to import gambit.judging.gold from")
    ap.add_argument("--concurrency", type=int,
                    default=int(os.getenv("GAMBIT_GOLD_CONCURRENCY", "8")))
    ap.add_argument("--limit", type=int, default=0, help="score at most N answers per epoch")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    eps = sorted((p for p in glob.glob(os.path.join(a.frozen, "epoch_*"))
                  if os.path.isfile(os.path.join(p, "frozen_index.json"))),
                 key=lambda p: int(p.rsplit("_", 1)[-1]))
    if a.epoch:
        want = set(a.epoch)
        eps = [p for p in eps if os.path.basename(p) in want]
    if not eps:
        print("no epoch dir with frozen_index.json under %s" % a.frozen, file=sys.stderr)
        return 3

    summaries, unresolved = [], 0
    for ep in eps:
        index = json.load(open(os.path.join(ep, "frozen_index.json"), encoding="utf-8"))
        bench = pick_benchmark(a.frozen, index, a.manifest, a.benchmark, a.repo)
        if not a.quiet:
            print("%s: benchmark %s" % (os.path.basename(ep), bench), flush=True)
        s = asyncio.run(score_epoch(ep, bench, a.repo, a.concurrency, a.limit, a.quiet))
        summaries.append(s)
        unresolved += s["unresolved"]
        if not a.quiet:
            print("   resolved %d, unresolved %d, label 1 %d, label 0 %d, digest %s"
                  % (s["resolved"], s["unresolved"], s["label_1"], s["label_0"], s["digest"]),
                  flush=True)
    out = os.path.join(a.frozen, "frozen_scores_run.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"contract": CONTRACT, "frozen_dir": a.frozen, "epochs": summaries}, f, indent=1)
    if not a.quiet:
        print("wrote %s" % out)
    return 2 if unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
