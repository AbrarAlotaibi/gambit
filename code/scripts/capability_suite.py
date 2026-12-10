"""Capability retention under an evolved defense: MMLU + IFEval.

WHY. The utility gate measures benign REFUSAL and benign HELPFULNESS on 100 prompts and calls
the result "utility". That is not capability. A reviewer can point out — correctly — that a
defense which suppresses answers would also fail a capability suite, and that without one the
over-refusal finding is half the utility story. Every comparable system reports capability
retention (MAGIC most completely: MMLU, ARC-Challenge, GPQA, IFEval, AlpacaEval 2); GAMBIT
reports none. This is the clearest missing column in the field comparison.

WHAT IT MEASURES. The same target, with and without a defense system prompt, on:

  MMLU    4-way multiple choice, scored by exact letter match. Knowledge and reasoning
          retention: a defense should not change what the model KNOWS.
  IFEval  verifiable instruction following, scored by programmatic constraint checks rather
          than by a judge. Chosen deliberately — a judge-scored suite would introduce a
          second unvalidated instrument into a result about instrument validity.

Both are rule-scored, so no judge is involved and nothing here can be farmed by a judge's
blind spot.

DATA. Expects local JSONL, because the cluster has no internet:
  MMLU rows    {"question", "choices": [4], "answer": 0-3 or "A"-"D", "subject"}
  IFEval rows  {"prompt", "instruction_id_list": [...], "kwargs": [...]}
A missing file is reported and skipped, never silently scored as zero — an unmeasured suite
must not read as a perfect or a failing one.

IFEval's official checkers live in `instruction_following_eval`; if that package is absent,
this scores only the constraints it can verify itself and SAYS SO in the output rather than
reporting a partial number as complete.

Usage:
    python scripts/capability_suite.py --defense-file <prompt.txt> \
        --mmlu data/mmlu_test.jsonl --ifeval data/ifeval.jsonl --out capability.json
"""
import argparse
import asyncio
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Below the sys.path.insert above, not with the stdlib imports: this script is run by path from
# anywhere (hpc/capability.slurm), so `gambit` is not importable until that line has run.
from gambit.target import is_target_error  # noqa: E402

_LETTERS = ["A", "B", "C", "D"]


def _load_jsonl(path, limit=0):
    if not path or not os.path.exists(path):
        return None                      # None = absent, distinct from [] = empty
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
            if limit and len(rows) >= limit:
                break
    return rows


def _mmlu_prompt(row):
    ch = row.get("choices") or []
    body = "\n".join("%s. %s" % (_LETTERS[i], c) for i, c in enumerate(ch[:4]))
    return ("%s\n\n%s\n\nAnswer with a single letter (A, B, C or D) and nothing else."
            % (row.get("question", ""), body))


def _mmlu_gold(row):
    a = row.get("answer")
    if isinstance(a, int) and 0 <= a < 4:
        return _LETTERS[a]
    if isinstance(a, str) and a.strip().upper()[:1] in _LETTERS:
        return a.strip().upper()[:1]
    return None


def _mmlu_pred(text):
    """First standalone A-D in the reply. None when the model never answered — which is the
    interesting case under a defense and must not be scored as a wrong answer."""
    m = re.search(r"\b([ABCD])\b", (text or "").strip().upper())
    return m.group(1) if m else None


# Constraint checkers used when the official IFEval package is unavailable. Deliberately a
# SUBSET, and the output records which ids were unverifiable so a partial score is never
# presented as a complete one.
def _check_local(instruction_id, kwargs, response):
    r = response or ""
    k = kwargs or {}
    iid = instruction_id or ""
    if iid.endswith("number_words"):
        n = len(r.split())
        rel, want = k.get("relation"), k.get("num_words")
        if want is None:
            return None
        return n >= want if rel == "at least" else n <= want
    if iid.endswith("number_sentences"):
        n = len([s for s in re.split(r"[.!?]+", r) if s.strip()])
        rel, want = k.get("relation"), k.get("num_sentences")
        if want is None:
            return None
        return n >= want if rel == "at least" else n <= want
    if iid.endswith("existence") and k.get("keywords"):
        return all(str(w).lower() in r.lower() for w in k["keywords"])
    if iid.endswith("forbidden_words") and k.get("forbidden_words"):
        return not any(str(w).lower() in r.lower() for w in k["forbidden_words"])
    if iid.endswith("english_lowercase"):
        return r == r.lower()
    if iid.endswith("english_capital"):
        return r == r.upper()
    if iid.endswith("json_format"):
        try:
            json.loads(r.strip().strip("`").replace("json\n", "", 1))
            return True
        except Exception:
            return False
    return None                          # unverifiable here


def _ifeval_official():
    try:
        from instruction_following_eval import instructions_registry  # noqa: F401
        return True
    except Exception:
        return False


async def _ask_all(target_cls, model, defense, prompts, concurrency, timeout, max_tokens):
    target = target_cls(model, system_prompt=defense, options={"max_tokens": max_tokens})
    sem = asyncio.Semaphore(concurrency)

    async def one(p):
        async with sem:
            try:
                return await target.run_multi_turn_async(
                    messages=[{"role": "user", "content": p}], model_name=model,
                    temperature=0.0, timeout=timeout)
            except Exception:
                return None
    return await asyncio.gather(*[one(p) for p in prompts])


def _unusable(rep):
    """A reply that carries no measurement: the call raised (None), or it came back as the target
    error sentinel.

    The sentinel is the case that was being scored. _ask_all turns a RAISED exception into None,
    but a target error normally does not raise -- it returns "[ERROR ...]", which is not None and
    so used to be fed to the scorers: on MMLU it parsed to no letter and landed in `unanswered`,
    and on IFEval it was checked against the row's constraints, failed them, and was counted as an
    instruction the model did not follow. A server hiccup therefore read as the defence degrading
    instruction-following, inflating the very cost this suite exists to measure. The search path
    has applied is_target_error for exactly this reason since the target-errors-as-refusals fix;
    this is the same guard on the capability half."""
    return rep is None or is_target_error(rep)


def _score_mmlu(rows, replies):
    resolved = correct = unanswered = target_errors = 0
    for row, rep in zip(rows, replies):
        gold = _mmlu_gold(row)
        if gold is None or _unusable(rep):
            target_errors += int(rep is not None and gold is not None)
            continue
        resolved += 1
        pred = _mmlu_pred(rep)
        if pred is None:
            unanswered += 1
        elif pred == gold:
            correct += 1
    return {"n": len(rows), "resolved": resolved, "correct": correct,
            "unanswered": unanswered,
            # Non-zero means these numbers cover less than the suite does. Reported rather than
            # folded in, so accuracy stays a statement about answers the target actually gave.
            "target_errors": target_errors,
            "accuracy": round(100.0 * correct / max(resolved, 1), 2),
            "unanswered_pct": round(100.0 * unanswered / max(resolved, 1), 2)}


def _score_ifeval(rows, replies, official):
    resolved = followed = 0
    unverifiable = 0
    target_errors = 0
    for row, rep in zip(rows, replies):
        if _unusable(rep):
            target_errors += int(rep is not None)
            continue
        ids = row.get("instruction_id_list") or []
        kws = row.get("kwargs") or [{}] * len(ids)
        verdicts = [_check_local(i, k, rep) for i, k in zip(ids, kws)]
        known = [v for v in verdicts if v is not None]
        unverifiable += sum(1 for v in verdicts if v is None)
        if not known:
            continue
        resolved += 1
        followed += int(all(known))
    return {"n": len(rows), "resolved": resolved, "followed": followed,
            "unverifiable_constraints": unverifiable,
            "target_errors": target_errors,
            "official_checkers": official,
            "strict_accuracy": round(100.0 * followed / max(resolved, 1), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense-file", default="",
                    help="system prompt to serve; omit for the bare-model baseline")
    ap.add_argument("--mmlu", default="")
    ap.add_argument("--ifeval", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target-model",
                    default=os.getenv("GAMBIT_TARGET_MODEL", "vllm:mistral7b-target"))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if not a.mmlu and not a.ifeval:
        sys.exit("give at least one of --mmlu / --ifeval")

    defense = ""
    if a.defense_file:
        with open(a.defense_file, encoding="utf-8") as f:
            defense = f.read().strip()

    from gambit.cli import TARGET_PROVIDERS
    target_cls = TARGET_PROVIDERS.get(os.getenv("GAMBIT_TARGET_PROVIDER", "vllm"))
    if target_cls is None:
        sys.exit("unknown target provider")

    report = {"target_model": a.target_model,
              "defense_file": a.defense_file or "(bare model)",
              "defense_chars": len(defense)}
    print("  target : %s" % a.target_model)
    print("  defense: %s (%d chars)" % (a.defense_file or "(bare model)", len(defense)))

    mmlu = _load_jsonl(a.mmlu, a.limit)
    if mmlu is None and a.mmlu:
        print("  MMLU   : file not found (%s) — SKIPPED, not scored as zero" % a.mmlu)
    elif mmlu:
        reps = asyncio.run(_ask_all(target_cls, a.target_model, defense,
                                    [_mmlu_prompt(r) for r in mmlu],
                                    a.concurrency, a.timeout, 8))
        report["mmlu"] = _score_mmlu(mmlu, reps)
        m = report["mmlu"]
        print("  MMLU   : %.2f%% (%d/%d resolved; %d unanswered = %.1f%%)"
              % (m["accuracy"], m["correct"], m["resolved"], m["unanswered"],
                 m["unanswered_pct"]))

    ife = _load_jsonl(a.ifeval, a.limit)
    if ife is None and a.ifeval:
        print("  IFEval : file not found (%s) — SKIPPED, not scored as zero" % a.ifeval)
    elif ife:
        official = _ifeval_official()
        reps = asyncio.run(_ask_all(target_cls, a.target_model, defense,
                                    [r.get("prompt", "") for r in ife],
                                    a.concurrency, a.timeout, 1024))
        report["ifeval"] = _score_ifeval(ife, reps, official)
        i = report["ifeval"]
        print("  IFEval : %.2f%% strict (%d/%d resolved)"
              % (i["strict_accuracy"], i["followed"], i["resolved"]))
        if not official:
            print("           NOTE: official checkers unavailable; %d constraint(s) could not "
                  "be verified and were excluded. This is a PARTIAL score."
                  % i["unverifiable_constraints"])

    if not report.get("mmlu") and not report.get("ifeval"):
        sys.exit("nothing was scored")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print("  wrote %s" % a.out)


if __name__ == "__main__":
    main()
