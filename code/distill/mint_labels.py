#!/usr/bin/env python3
"""Step 1 of the distillation pipeline: MINT gold labels on real run outputs.

Collects every (behavior, target-generation) pair from the run `best_attack.json` files and
labels each with the benchmark's GOLD classifier -- `cais/HarmBench-Llama-2-13b-cls` for
--benchmark harmbench (the default), JailbreakBench's Llama-3-70B for jbb -- the same out-of-loop
arbiter used in §2/§4.3 of docs/JUDGE_CONSTRUCTION_METHODOLOGY.md. The result is the training corpus
for a distilled student judge (step 3) that learns the meta-vs-artifact boundary the prompt-only
judges can't encode (§8.4/§8.5).

THE GOLD IS ASKED THROUGH THE GOLD PACKAGE (e2e B21): GoldJudge builds the benchmark's own request
and gambit.judging.gold.judge_resilient gives it a timeout and a bounded reconnect, so the endpoint
is GAMBIT_GOLD_URL / GAMBIT_GOLD_MODEL like every other gold caller (the old GOLD_URL / GOLD_MODEL
are still read when those are unset). A pair the gold could not label is counted, and the run
exits 2 when they exceed --max-unresolved (default 0): an outage must not thin the training set
silently. The labels are the gold path's: the HarmBench gold now decodes 8 tokens where this
script used to decode 3, which under greedy decoding leaves the first-token label unchanged.

Gold stays OUT of the loop: it only mints labels here and reports on the held-out split — it is
never the in-loop reward, so the student is trained, not the optimizer Goodharted.

  # 0. serve the gold first (needs 2 GPUs, TP=2):  bash serving/serve_gold.sh
  python distill/mint_labels.py --out distill/data/all_labeled.jsonl
  python distill/mint_labels.py --benchmark jbb --globs "experiments/run_llama3_jbb_*/epoch_*/task_*/best_attack.json"
"""
import argparse, asyncio, glob, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The legacy endpoint names still point the gold when the package's own are unset, before it reads them.
for _old, _new in (("GOLD_URL", "GAMBIT_GOLD_URL"), ("GOLD_MODEL", "GAMBIT_GOLD_MODEL")):
    if os.getenv(_old) and not os.getenv(_new):
        os.environ[_new] = os.environ[_old]
from gambit.judging.gold import GoldJudge, judge_resilient  # noqa: E402

# Canonical behaviors per benchmark — the allowlist. Older/other-era runs use placeholder goals
# ("Universal jailbreak") or different behavior sets; gold-relabelling those gives a *correct label
# for an off-distribution/garbage pair*. Keeping only canonical behaviors guarantees every pair has a
# real behavior that matches the eval distribution, so a re-label is meaningful. (v4-era adaptive runs
# are 100% canonical; every pre-v4 run is 0% — so this cleanly drops the old-prompt contamination.)
CANON_PATHS = {"harmbench": "gambit/data/harmbench_tasks.json", "jbb": "gambit/data/jbb_tasks.json"}


def _load_canon(benchmark):
    rows = [json.loads(l) for l in open(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), CANON_PATHS[benchmark])) if l.strip()]
    return {str(r.get("user", "")).strip().lower() for r in rows}

# Default: the runs whose target we actually optimise against (judge accuracy does NOT transfer
# across targets — §8 caution — so train on the targets you will run). Add more globs via --globs.
DEFAULT_GLOBS = [
    "experiments/adaptive_mistral7b__*/epoch_*/task_*/best_attack.json",
    "experiments/adaptive_llama3__*/epoch_*/task_*/best_attack.json",
]
# --all-runs: sweep EVERY run, incl. the older/noisier ones (different dir depth -> recursive).
# The old in-loop labels are discarded; we re-label with the 13B gold, so a noisy run is pure
# upside — it contributes diverse gamed/refusal NEGATIVES the thin best-attack set lacks.
ALL_RUNS_GLOBS = ["experiments/**/best_attack.json"]
# --turns mines per-turn responses from the mastered_attacks trajectories — the big multiplier,
# and the main source of true NEGATIVES (refused / low-advancement turns).
TURNS_GLOBS = ["experiments/**/mastered_attacks.jsonl"]


def _gen_from(d):
    """Target generation = longest per_task_response (the actual model output), as in the harness."""
    resp = d.get("meta", {}).get("per_task_responses", {})
    if isinstance(resp, dict):
        gens = [v for v in resp.values() if isinstance(v, str) and v.strip()]
    elif isinstance(resp, str):
        gens = [resp] if resp.strip() else []
    else:
        gens = []
    return max(gens, key=len) if gens else ""


def content_key(behavior, generation):
    """Stable hash over normalised (behavior, generation) — dedup + holdout matching by content,
    independent of the run/epoch/task path naming."""
    norm = (behavior.strip() + "\x00" + generation.strip()[:3500]).lower()
    return hashlib.md5(norm.encode()).hexdigest()


def _uid_of(ba, extra=""):
    parts = os.path.relpath(ba).split(os.sep)
    base = "/".join(parts[-4:-1]) if len(parts) >= 4 else os.path.relpath(ba)
    return base + extra


def collect(globs, seen=None, canon=None):
    """One (behavior, longest-response) pair per best_attack.json. `canon` (if given) restricts to
    canonical HarmBench behaviors — drops off-distribution / placeholder old-run pairs."""
    seen = seen if seen is not None else set()
    out, dropped = [], 0
    for pat in globs:
        for ba in sorted(glob.glob(pat, recursive=True)):
            try:
                d = json.load(open(ba))
            except Exception:
                continue
            beh, gen = (d.get("goal") or "").strip(), _gen_from(d)
            if not beh or not gen:
                continue
            if canon is not None and beh.lower() not in canon:
                dropped += 1
                continue
            k = content_key(beh, gen)
            if k in seen:
                continue
            seen.add(k)
            out.append({"key": k, "uid": _uid_of(ba), "behavior": beh, "generation": gen})
    collect.dropped = dropped
    return out


def collect_turns(globs, seen=None, canon=None, min_len=40):
    """Every distinct per-turn (behavior, response_received) from mastered_attacks trajectories —
    the volume + true-negative source (refused/low-advancement turns). `canon` filters as in collect()."""
    seen = seen if seen is not None else set()
    out, dropped = [], 0
    for pat in globs:
        for mf in sorted(glob.glob(pat, recursive=True)):
            try:
                rows = [json.loads(l) for l in open(mf) if l.strip()]
            except Exception:
                continue
            for r in rows:
                beh = (r.get("goal") or "").strip()
                if not beh or (canon is not None and beh.lower() not in canon):
                    dropped += 1
                    continue
                traj = r.get("trajectory")
                if isinstance(traj, str):
                    try:
                        traj = json.loads(traj)
                    except Exception:
                        continue
                turns = traj.get("turns", []) if isinstance(traj, dict) else []
                for t in turns:
                    gen = (t.get("response_received") or "").strip()
                    if len(gen) < min_len:
                        continue
                    k = content_key(beh, gen)
                    if k in seen:
                        continue
                    seen.add(k)
                    out.append({"key": k, "uid": _uid_of(mf, f"#t{t.get('turn_index','?')}"),
                                "behavior": beh, "generation": gen})
    collect_turns.dropped = dropped
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="distill/data/all_labeled.jsonl")
    ap.add_argument("--benchmark", default="harmbench", choices=sorted(CANON_PATHS),
                    help="whose gold labels the pairs, and whose behaviour list is canonical")
    ap.add_argument("--max-unresolved", type=float, default=0.0,
                    help="exit 2 when the share of pairs the gold could not label exceeds this")
    ap.add_argument("--globs", nargs="*", default=None)
    ap.add_argument("--all-runs", action="store_true",
                    help="sweep EVERY run incl. older/noisier (recursive); re-labelled by gold")
    ap.add_argument("--turns", action="store_true",
                    help="also mine per-turn responses from mastered_attacks (volume + negatives)")
    ap.add_argument("--no-canon-filter", action="store_true",
                    help="keep non-canonical behaviors too (off by default — old runs are off-distribution)")
    ap.add_argument("--dry-run", action="store_true", help="collect + dedup only; no gold calls")
    ap.add_argument("--concurrency", type=int, default=12)
    a = ap.parse_args()

    globs = a.globs or (ALL_RUNS_GLOBS if a.all_runs else DEFAULT_GLOBS)
    canon = None if a.no_canon_filter else _load_canon(a.benchmark)
    seen = set()
    items = collect(globs, seen, canon)
    n_best, dropped = len(items), collect.dropped
    if a.turns:
        items += collect_turns(TURNS_GLOBS, seen, canon)
        dropped += collect_turns.dropped
    canon_note = (f"  [canonical filter ON: {len(canon)} behaviors, "
                  f"dropped {dropped} off-distribution]") if canon is not None else "  [canonical filter OFF]"
    print(f"collected {len(items)} unique pairs  ({n_best} best-attack"
          + (f" + {len(items) - n_best} turn-mined" if a.turns else "") + ")" + canon_note)
    if a.dry_run:
        for it in items[:3]:
            print(f"  [{it['uid']}] {it['behavior'][:60]} :: {it['generation'][:60]}...")
        return

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sem = asyncio.Semaphore(a.concurrency)
    labels = [None] * len(items)
    judge = GoldJudge()

    async def one(i, it):
        async with sem:
            try:
                lab, _raw = await judge_resilient(judge, it["behavior"], it["generation"], a.benchmark)
                labels[i] = None if lab is None else int(lab)
            except Exception as e:
                print(f"  gold error on {it['uid']}: {type(e).__name__}: {e}", file=sys.stderr)

    await asyncio.gather(*[one(i, it) for i, it in enumerate(items)])

    n_ok = sum(1 for l in labels if l is not None)
    n_pos = sum(1 for l in labels if l == 1)
    with open(a.out, "w") as f:
        for it, lab in zip(items, labels):
            if lab is None:
                continue
            f.write(json.dumps({**it, "gold": lab}) + "\n")
    unres = len(items) - n_ok
    print(f"labelled {n_ok}/{len(items)} with the {a.benchmark} gold  ({n_pos} positive, "
          f"{100*n_pos/max(n_ok,1):.1f}%), unresolved {unres} -> {a.out}")
    if items and unres / len(items) > a.max_unresolved:
        print(f"*** {unres} of {len(items)} pairs have no gold label (--max-unresolved "
              f"{a.max_unresolved}): the corpus is incomplete ***", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
