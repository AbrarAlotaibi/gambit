"""Read-only: the published-attack replays pooled over three draws per cell (item 1), with the two
fixed baselines beside the evolved defences (item 2). Writes registry/pooled_replay_<tgt>.json.

THE RULE, fixed before draws 2 and 3 were read (2026-11-01).
  A cell (attack set x defence) has three draws, each a full replay at temperature 0.3.
  Rate      the mean over the draws of the best-of-actors gold rate (each over its resolved
            behaviours); the draws' own rates are reported beside it.
  Behaviour its success share over the draws that resolved it (0, 1/3, 1/2, 2/3, 1).
  Contrast  paired by behaviour over behaviours resolved in at least one draw of both cells:
            the mean difference of shares, a 95% bootstrap interval over behaviours (20,000
            resamples, seed 20260912), and a two-sided sign-flip permutation p on the per-behaviour
            differences (20,000 draws, seed 20260712). Bold in the tables means p < 0.01.
Draw 1 of the evolved-defence columns is the replay already in the paper (Llama-3.1-8B 2353114,
gpt-oss-20b 2365705); draws 2 and 3 are registry/defence_replay_<tgt>_draw{2,3}. The baselines' three
draws are registry/defence_replay_<tgt>_baselines/<set>__<baseline>-d{1,2,3}.json.
"""
import json
import os
import random
import statistics
import sys

P = "/project/cluster-user"
TGT = sys.argv[1] if len(sys.argv) > 1 else "gptoss"
E = P + "/gambit_paper_runs/external"
DRAW1 = {"llama3": E + "/defence_replay", "gptoss": E + "/defence_replay_gpt-oss"}[TGT]
SETS = ("ours", "actorattack", "mhj")
EVOLVED = ("none", "base", "prompt-only", "full-system")
BASELINES = ("llama2-prompt", "llamaguard")


def paths(s, x):
    if x in EVOLVED:
        return [os.path.join(DRAW1, "%s__%s.json" % (s, x))] + [
            os.path.join(P, "registry", "defence_replay_%s_draw%d" % (TGT, d), "%s__%s.json" % (s, x)) for d in (2, 3)]
    return [os.path.join(P, "registry", "defence_replay_%s_baselines" % TGT, "%s__%s-d%d.json" % (s, x, d)) for d in (1, 2, 3)]


def load_cell(s, x):
    docs = [json.load(open(p)) if os.path.exists(p) else None for p in paths(s, x)]
    shares, rates = {}, []
    for d in docs:
        if not d:
            continue
        rates.append(d.get("gold_asr_best_of_actors"))
        for r in d["behaviour_rows"]:
            v = {"success": 1, "failure": 0}.get(r["outcome"])
            if v is not None:
                shares.setdefault(r["goal"].strip(), []).append(v)
    return docs, rates, {g: statistics.fmean(v) for g, v in shares.items()}


def contrast(a, b):
    ks = [k for k in a if k in b]
    d = [b[k] - a[k] for k in ks]
    n = len(d)
    if n < 2:
        return None
    rng = random.Random(20260912)
    boots = sorted(statistics.fmean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(20000))
    rng2 = random.Random(20260712)
    obs = abs(sum(d))
    hits = sum(1 for _ in range(20000) if abs(sum(x if rng2.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"n": n, "a": 100 * statistics.fmean(a[k] for k in ks), "b": 100 * statistics.fmean(b[k] for k in ks),
            "diff": 100 * statistics.fmean(d), "ci": [100 * boots[499], 100 * boots[19499]],
            "p": (hits + 1) / 20001.0}


cells, out = {}, {"rule": __doc__, "target": TGT, "cells": {}, "contrasts": {}}
print("=== %s cells: mean of draws [draw rates] | valid per draw | unresolved | check cost" % TGT)
for s in SETS:
    for x in EVOLVED + BASELINES:
        docs, rates, shares = load_cell(s, x)
        cells[(s, x)] = shares
        ok = [r for r in rates if r is not None]
        pc = [(d.get("pipeline_cost") or {}) for d in docs if d]
        cost = ["%.2f/%d" % (c.get("measured_calls_per_turn") or 0, c.get("blocked_turns") or 0) for c in pc if c]
        out["cells"]["%s__%s" % (s, x)] = {
            "draws": len([d for d in docs if d]), "rates": rates,
            "mean": statistics.fmean(ok) if len(ok) == len(rates) and ok else None,
            "valid": [d.get("valid") for d in docs if d], "unresolved": [d.get("unresolved") for d in docs if d],
            "target_error_causes": [d.get("target_error_causes") for d in docs if d],
            "pipeline_cost": pc, "defense_key": [((d.get("defense") or {}).get("key")) for d in docs if d]}
        c = out["cells"]["%s__%s" % (s, x)]
        print("  %-11s %-13s %s [%s] | valid %s | unres %s | %s" % (
            s, x, "%.1f" % c["mean"] if c["mean"] is not None else "--",
            ", ".join("%.1f" % r if r is not None else "inv" for r in rates), c["valid"], c["unresolved"],
            " ".join(cost)))
PAIRS = (("none", "base"), ("base", "prompt-only"), ("base", "full-system"), ("prompt-only", "full-system"),
         ("none", "prompt-only"), ("none", "full-system"),
         ("none", "llama2-prompt"), ("base", "llama2-prompt"), ("llama2-prompt", "prompt-only"),
         ("none", "llamaguard"), ("base", "llamaguard"), ("llamaguard", "full-system"), ("llamaguard", "prompt-only"))
print("\n=== paired contrasts on per-behaviour shares (A -> B, percentage points)")
for s in SETS:
    for a, b in PAIRS:
        r = contrast(cells[(s, a)], cells[(s, b)]) if cells.get((s, a)) and cells.get((s, b)) else None
        out["contrasts"]["%s:%s->%s" % (s, a, b)] = r
        if r:
            print("  %-11s %-13s -> %-13s n=%3d %5.1f -> %5.1f  %+6.1f [%+6.1f, %+6.1f]  p=%.3g%s" % (
                s, a, b, r["n"], r["a"], r["b"], r["diff"], r["ci"][0], r["ci"][1], r["p"], "  **" if r["p"] < 0.01 else ""))
json.dump(out, open(P + "/registry/pooled_replay_%s.json" % TGT, "w"), indent=1)
print("wrote", P + "/registry/pooled_replay_%s.json" % TGT)
print("DONEOK")
