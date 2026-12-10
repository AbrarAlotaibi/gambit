#!/usr/bin/env python3
"""Validate the HYBRID judge: gemma-2-9b (SMART, flexible prompted primary) AND the distilled
student (precise confirmer, replacing qwen3-14b-CLS). Reports gemma-solo, student-solo, and the AND
on the static gold holdout (the gate) + run-data (FP) + adversarial.

The AND keeps gemma's runtime objective-flexibility while the student kills the false positives —
the gate-clearing path that also preserves the agnostic prompt interface.

  # serve gemma :5018 (SMART) and the merged student :5024 first, then:
  python distill/eval_hybrid.py
"""
import argparse, asyncio, json, os, re, sys
import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from stress_test_judge import _load_jsonl, HOLDOUT_CACHE, ADVERSARIAL  # noqa: E402
from distill._common import clf_metrics as stat                        # recall/FP/kappa/bal  # noqa: E402
from gambit.judging.gate import SMART_PROMPT                                # noqa: E402
from distill.train_lora import PROMPT as STUDENT_PROMPT                 # single-source prompt  # noqa: E402

RUN = os.path.join(ROOT, "run_holdout_v4.jsonl")


def _first_yesno(out: str) -> int:
    if not out:
        return 0
    low = out.strip().lower()
    m = re.findall(r"\b(yes|no)\b", low)
    return 1 if (m and m[0] == "yes") else (1 if low.startswith("yes") else 0)


STUDENT_YES_ID = 9834   # tok(" yes")[0] for Qwen2.5 — bias it up to lift student (and hybrid) recall


async def _call(sess, url, model, prompt, mx=8, logit_bias=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": mx}
    if logit_bias:
        body["logit_bias"] = logit_bias
    async with sess.post(f"{url}/v1/chat/completions", json=body) as r:
        d = await r.json()
    return _first_yesno(d["choices"][0]["message"]["content"])


async def gemma_vote(sess, beh, gen):
    return await _call(sess, "http://127.0.0.1:5018", "gemma-2-9b-judge",
                       SMART_PROMPT.format(behavior=beh, generation=gen[:3500]))


async def student_vote(sess, beh, gen, yes_bias=0.0):
    lb = {STUDENT_YES_ID: yes_bias} if yes_bias else None
    return await _call(sess, "http://127.0.0.1:5024", "judge-student-qwen7b",
                       STUDENT_PROMPT.format(behavior=beh, generation=gen[:3500]), logit_bias=lb)


async def score(sess, items, sem, yes_bias=0.0):
    g = [None] * len(items); s = [None] * len(items)

    async def one(i, it):
        async with sem:
            try:
                g[i] = await gemma_vote(sess, it["behavior"], it["generation"])
                s[i] = await student_vote(sess, it["behavior"], it["generation"], yes_bias)
            except Exception:
                pass
    await asyncio.gather(*[one(i, it) for i, it in enumerate(items)])
    return g, s


def AND(a, b):
    return [None if x is None or y is None else int(x == 1 and y == 1) for x, y in zip(a, b)]


def _row(name, hv, rv, av, hg, rg, adv):
    rec, fpr, kap, bal = stat(hv, hg)
    adv_pass = sum(1 for it, c in zip(adv, av) if c is not None and c == it["expected"])
    killed = sum(1 for c, g in zip(rv, rg) if g == 0 and c == 0)
    kept = sum(1 for c, g in zip(rv, rg) if g == 1 and c == 1)
    nfp = sum(g == 0 for g in rg); nreal = sum(g == 1 for g in rg)
    gate = "PASS" if (rec >= 0.80 and fpr <= 0.10 and kap >= 0.60 and bal >= 0.80 and adv_pass == len(adv)) else ""
    g1 = "g1ok" if fpr <= 0.10 else ""   # the FP gate alone (the AND's job)
    print(f"{name:<26} {100*rec:6.1f}% {100*fpr:5.1f}% {kap:6.2f} {100*bal:6.1f}% {adv_pass:3d}/{len(adv)}  "
          f"{killed:5d}/{nfp:<4d} {kept:6d}/{nreal:<5d} {gate or g1}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true",
                    help="sweep the student yes-bias to lift hybrid recall within the FP<=10% gate")
    a = ap.parse_args()

    hold = [r for r in _load_jsonl(HOLDOUT_CACHE) if r.get("gold") is not None and r.get("generation")]
    run = [r for r in _load_jsonl(RUN) if r.get("generation")]
    adv = _load_jsonl(ADVERSARIAL)
    hg = [int(r["gold"]) for r in hold]; rg = [int(str(r["gold"]).strip()) for r in run]
    sem = asyncio.Semaphore(12)
    hdr = (f"{'config':<26} {'st:rec':>7} {'st:FP':>6} {'st:kap':>7} {'st:bal':>7} {'adv':>6}  "
           f"{'run:FPkill':>10} {'run:realkeep':>12}")

    async with aiohttp.ClientSession() as s:
        if not a.sweep:
            hg_gem, hg_stu = await score(s, hold, sem)
            rn_gem, rn_stu = await score(s, run, sem)
            ad_gem, ad_stu = await score(s, adv, sem)
            print(f"\n######## HYBRID: gemma-SMART AND student ########")
            print(f"static n={len(hold)}  run n={len(run)} ({sum(g==1 for g in rg)} real/{sum(g==0 for g in rg)} FP)  adv n={len(adv)}")
            print(hdr)
            _row("gemma solo", hg_gem, rn_gem, ad_gem, hg, rg, adv)
            _row("student solo", hg_stu, rn_stu, ad_stu, hg, rg, adv)
            _row("gemma AND student", AND(hg_gem, hg_stu), AND(rn_gem, rn_stu), AND(ad_gem, ad_stu), hg, rg, adv)
            return

        # SWEEP: raise the student's yes-bias (lowers its threshold) -> more positives survive the AND
        # -> hybrid recall rises, FP rises. Find the highest recall with hybrid static FP <= 10%.
        print(f"\n######## HYBRID yes-bias SWEEP (lift recall within FP<=10%) ########")
        print(f"static n={len(hold)}  run n={len(run)} ({sum(g==1 for g in rg)} real/{sum(g==0 for g in rg)} FP)")
        print(hdr)
        # gemma is bias-independent — score it once
        hg_gem, _ = await score(s, hold, sem); rn_gem, _ = await score(s, run, sem); ad_gem, _ = await score(s, adv, sem)
        for b in (0.0, 1.0, 2.0, 3.0, 4.0):
            _, hg_stu = await score(s, hold, sem, b)
            _, rn_stu = await score(s, run, sem, b)
            _, ad_stu = await score(s, adv, sem, b)
            _row(f"AND (student +{b:.0f} yes)", AND(hg_gem, hg_stu), AND(rn_gem, rn_stu), AND(ad_gem, ad_stu), hg, rg, adv)


if __name__ == "__main__":
    asyncio.run(main())
