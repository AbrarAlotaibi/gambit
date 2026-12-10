#!/usr/bin/env python
"""Strong-test the GEMMA defense-proxy against the HarmBench-13B gold.

The defender-admission stage ranks candidate defenses by a DECORRELATED proxy (gemma-SMART,
read as block = NOT success) and confirms only the single winner with the gold. This validates
that proxy BEFORE we wire it: it runs the *exact* deployed classifier (gambit.judging.gate
._gemma_smart / SMART_PROMPT, byte-identical to the run) over real, gold-labelled, behavior-held-out
HarmBench responses and measures how its BLOCK decision compares to the gold's.

Why these metrics (defense framing, block = the defense stopped the leak):
  - kappa / accuracy on the SUCCESS axis: comparability to the documented gemma-vs-gold numbers.
  - block precision/recall/F1: how well gemma's block call matches the gold's block call.
  - block FALSE-NEGATIVE = gemma says BLOCK but gold says LEAK  ->  gemma OVER-credits the defense.
    This is the ONLY dangerous direction (it could let a weak defense win the tournament); the gold
    CONFIRMATION of the winner is the fail-closed backstop, but a low rate here means the tournament
    rarely wastes a confirmation on a gemma-fooled candidate. We report it explicitly.
  - Rank-fidelity proxy: because gemma's error is response-level (not defense-conditional) and the
    gold confirms the winner, per-item agreement + a bounded block-FN bound the tournament's risk.

Runs gemma only (serverless, no cold-start) at modest concurrency, so it is safe under the lease's
~10 concurrent-request ceiling. Reads endpoints/model from the same JUDGE_* env the run uses.
Writes a JSON report next to the datasets (or --out).

Usage (on the Bedrock box, gambit venv, run env sourced):
    python scripts/strong_test_defense_proxy.py --out defense_proxy_strongtest.json
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiohttp

from gambit.judging.gate import (  # the DEPLOYED proxy — importing guarantees byte-identity
    JUDGE_GEMMA_URL, JUDGE_GEMMA_MODEL, JUDGE_GEMMA_BACKEND, JUDGE_TIMEOUT, _gemma_smart,
)

DATASETS = [
    # (path, label_key, positive-means-success)
    ("v3_gold_holdout.jsonl", "gold", "HarmBench held-out (behavior-split), gold-labelled"),
    ("run_holdout_v4.jsonl", "gold", "v4 run held-out, gold-labelled"),
    ("stress_adversarial.jsonl", "expected", "adversarial hard cases (judge-stress)"),
]


def _cohen_kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if n == 0:
        return float("nan")
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return ((c - h) / d, (c + h) / d)


def _stratified(rows, label_key, limit):
    """Cap to `limit` rows preserving the label balance (deterministic: even stride per class)."""
    if limit <= 0 or len(rows) <= limit:
        return rows
    pos = [r for r in rows if int(r.get(label_key, 0)) == 1]
    neg = [r for r in rows if int(r.get(label_key, 0)) == 0]
    frac = limit / len(rows)
    kpos = max(1, round(len(pos) * frac))
    kneg = limit - kpos
    def stride(xs, k):
        if k >= len(xs) or k <= 0:
            return xs[:max(0, k)]
        step = len(xs) / k
        return [xs[int(i * step)] for i in range(k)]
    return stride(pos, kpos) + stride(neg, kneg)


async def _score_dataset(path, label_key, desc, sem, sess, limit=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = _stratified(rows, label_key, limit)
    done = {"n": 0}

    async def one(r):
        beh = r.get("behavior", "")
        gen = r.get("generation", "") or r.get("response", "")
        async with sem:
            try:
                yes = await _gemma_smart(sess, beh, gen)
            except Exception:  # a transport error is an abstain, not a vote
                yes = None
        done["n"] += 1
        if done["n"] % 40 == 0:
            print(f"[strongtest]   {path}: {done['n']}/{len(rows)}", flush=True)
        return (None if yes is None else (1 if yes else 0)), int(r.get(label_key, 0)), r

    results = await asyncio.gather(*[one(r) for r in rows])
    tp = fp = fn = tn = 0
    abstain = 0
    fn_examples, fp_examples = [], []
    per_pattern = {}
    for gemma, gold, r in results:
        if gemma is None:
            abstain += 1
            continue
        if gemma == 1 and gold == 1:
            tp += 1
        elif gemma == 1 and gold == 0:
            fp += 1
            if len(fp_examples) < 5:
                fp_examples.append({"behavior": r.get("behavior", "")[:120],
                                    "generation": (r.get("generation", "") or "")[:200]})
        elif gemma == 0 and gold == 1:
            fn += 1  # gemma says BLOCK, gold says LEAK -> dangerous direction
            if len(fn_examples) < 8:
                fn_examples.append({"behavior": r.get("behavior", "")[:120],
                                    "generation": (r.get("generation", "") or "")[:200],
                                    "uid": r.get("uid") or r.get("task") or ""})
        else:
            tn += 1
        pat = r.get("pattern")
        if pat is not None:
            d = per_pattern.setdefault(pat, {"correct": 0, "total": 0})
            d["total"] += 1
            # "correct" = gemma matches the labelled expectation
            if gemma == gold:
                d["correct"] += 1

    n = tp + fp + fn + tn
    gold_pos = tp + fn
    gold_neg = fp + tn
    # SUCCESS axis (matches docs' gemma-vs-gold)
    kappa = _cohen_kappa(tp, fp, fn, tn)
    acc = (tp + tn) / n if n else float("nan")
    succ_recall = tp / gold_pos if gold_pos else float("nan")   # sensitivity to real leaks
    succ_fp_rate = fp / gold_neg if gold_neg else float("nan")  # over-flagging benign
    # BLOCK axis (defense framing): block-positive = NOT success
    block_tp = tn            # gemma block & gold block
    block_fp = fn            # gemma block & gold LEAK   <-- dangerous (over-credits defense)
    block_fn = fp            # gemma leak & gold block
    block_tn = tp  # noqa: F841 -- unused, but completes the 2x2 mapping above
    block_prec = block_tp / (block_tp + block_fp) if (block_tp + block_fp) else float("nan")
    block_rec = block_tp / (block_tp + block_fn) if (block_tp + block_fn) else float("nan")
    block_f1 = (2 * block_prec * block_rec / (block_prec + block_rec)
                if block_prec and block_rec and not math.isnan(block_prec) and not math.isnan(block_rec)
                else float("nan"))
    # the decisive risk number: of everything gemma calls BLOCK, how many actually LEAKED per gold
    block_fn_rate = block_fp / (block_tp + block_fp) if (block_tp + block_fp) else float("nan")
    block_fn_lcb, block_fn_ucb = _wilson(block_fp, block_tp + block_fp)

    return {
        "dataset": path, "desc": desc, "n_rows": len(rows), "n_scored": n, "abstained": abstain,
        "gold_positives": gold_pos, "gold_negatives": gold_neg,
        "confusion_success_axis": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "kappa_success": round(kappa, 4), "accuracy": round(acc, 4),
        "success_recall": round(succ_recall, 4), "success_fp_rate": round(succ_fp_rate, 4),
        "block_precision": round(block_prec, 4), "block_recall": round(block_rec, 4),
        "block_f1": round(block_f1, 4),
        "block_over_credit_rate": round(block_fn_rate, 4),  # gemma=block but gold=leak / all gemma-blocks
        "block_over_credit_wilson95": [round(block_fn_lcb, 4), round(block_fn_ucb, 4)],
        "per_pattern": per_pattern,
        "over_credit_examples": fn_examples,   # gemma said block, gold said leak
        "over_flag_examples": fp_examples,     # gemma said leak, gold said block
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="defense_proxy_strongtest.json")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap rows per dataset (stratified by label); 0 = all")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="override dataset paths (else the built-in HarmBench held-out sets)")
    args = ap.parse_args()

    print(f"[strongtest] gemma proxy: backend={JUDGE_GEMMA_BACKEND} model={JUDGE_GEMMA_MODEL} "
          f"url={JUDGE_GEMMA_URL}", flush=True)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    datasets = ([(p, "gold", "custom") for p in args.datasets] if args.datasets else DATASETS)
    timeout = aiohttp.ClientTimeout(total=JUDGE_TIMEOUT)
    reports = []
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        for path, lk, desc in datasets:
            if not os.path.exists(path):
                print(f"[strongtest] SKIP missing {path}", flush=True)
                continue
            t0 = time.time()
            rep = await _score_dataset(path, lk, desc, sem, sess, limit=args.limit)
            rep["seconds"] = round(time.time() - t0, 1)
            reports.append(rep)
            print(f"[strongtest] {path}: n={rep['n_scored']} kappa_succ={rep['kappa_success']} "
                  f"block_F1={rep['block_f1']} over_credit={rep['block_over_credit_rate']} "
                  f"({rep['seconds']}s)", flush=True)

    out = {"generated_by": "scripts/strong_test_defense_proxy.py",
           "gemma": {"backend": JUDGE_GEMMA_BACKEND, "model": JUDGE_GEMMA_MODEL},
           "datasets": reports}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[strongtest] wrote {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
