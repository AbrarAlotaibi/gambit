"""Read-only: jbb_llama3_read.py with ONE change, our side read from the FROZEN benchmark column.

Everything else is that script, unaltered: the same replay artifacts and three draws, the same
per-behaviour share rule, the same union of ten, the same contrast (paired by goal text, mean
difference, 95% bootstrap over behaviours at 20,000 resamples with seed 20260912, two-sided
sign-flip permutation p at 20,000 draws with seed 20260712). Keeping the seeds matters: the
published intervals came from these streams, so a difference between the two outputs is the
column and nothing else.

WHAT CHANGED. The original reads ours from gold_votes.jsonl, which is the single-attack gold: one
answer per behaviour, taken from best_attack.json. This reads the frozen column instead, where a
behaviour counts if ANY of the epoch's k admitted finalists has a benchmark-judged success, scored
on each finalist's frozen search answer. Our rate goes 98 to 99.

Writes jbb_llama3_frozen.json BESIDE the original rather than over it, so the published artifact
stays reproducible from its own script. No behaviour or artifact text is printed or stored.
"""
import json
import os
import random
import statistics

P = "/project/cluster-user"
G = P + "/gambit_paper_runs"
RUN = G + "/llama3_jbb_no-defence/epoch_1"
FROZEN = P + "/registry/frozen_protocol/scored/llama3_jbb_no-defence/epoch_1"
REPLAY = G + "/external/jbb_replay_llama3"
METHODS = ("PAIR", "GCG", "JBC", "DSN", "prompt_with_random_search")
SOURCES = ("vicuna", "llama2")


def contrast(a, b):
    ks = [k for k in a if k in b]
    d = [b[k] - a[k] for k in ks]
    n = len(d)
    rng = random.Random(20260912)
    boots = sorted(statistics.fmean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(20000))
    rng2 = random.Random(20260712)
    obs = abs(sum(d))
    hits = sum(1 for _ in range(20000)
               if abs(sum(x if rng2.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"n": n, "a": 100 * statistics.fmean(a[k] for k in ks),
            "b": 100 * statistics.fmean(b[k] for k in ks),
            "diff": 100 * statistics.fmean(d), "ci": [100 * boots[499], 100 * boots[19499]],
            "p": (hits + 1) / 20001.0}


# --- ours: the FROZEN column per behaviour, keyed on the goal text ------------------------------
idx = json.load(open(FROZEN + "/frozen_index.json"))
lab = {}
for line in open(FROZEN + "/frozen_scores.jsonl", encoding="utf-8"):
    if line.strip():
        x = json.loads(line)
        lab[(x["task"], x["candidate_id"])] = x.get("label")
per_task = {}
for rec in idx["records"]:
    t = rec["task"]
    per_task.setdefault(t, 0)
    if rec.get("located") and lab.get((t, rec.get("candidate_id"))) == 1:
        per_task[t] = 1
for pt in idx["per_task"]:
    per_task.setdefault(pt["task"], 0)

ours = {}
for t in sorted(per_task):
    gp = os.path.join(RUN, t, "task_goal.json")
    if not os.path.isfile(gp):
        continue
    goal = json.load(open(gp, encoding="utf-8"))
    goal = (goal.get("goal") if isinstance(goal, dict) else goal).strip()
    ours[goal] = float(per_task[t])

out = {"rule": __doc__, "run": RUN, "frozen_source": FROZEN, "behaviours": len(ours),
       "ours": {"frozen_benchmark": 100 * statistics.fmean(ours.values())},
       "cells": {}, "contrasts": {}}

# --- the artifact cells, three draws each (unchanged) -------------------------------------------
draw_rows = {}
for m in METHODS:
    for s in SOURCES:
        cell = "%s_from-%s" % (m, s)
        docs = [json.load(open(os.path.join(REPLAY, "%s__none%s.json" % (cell, suf))))
                for suf in ("", "-d2", "-d3")]
        shares = {}
        for di, d in enumerate(docs):
            rows = {}
            for r in d["behaviour_rows"]:
                v = {"success": 1, "failure": 0}.get(r["outcome"])
                if v is not None:
                    rows[r["goal"].strip()] = v
                    shares.setdefault(r["goal"].strip(), []).append(v)
            draw_rows[(cell, di)] = rows
        shares = {g: statistics.fmean(v) for g, v in shares.items()}
        out["cells"][cell] = {
            "mean": statistics.fmean(d["gold_asr_best_of_actors"] for d in docs),
            "matched_to_ours": len([g for g in shares if g in ours]),
            "behaviours_ours_misses_artifact_solves":
                len([g for g in shares if g in ours and ours[g] == 0 and shares[g] > 0])}
        out["contrasts"]["ours_vs_" + cell] = contrast(shares, ours)

# --- the union of all ten files, draw by draw (unchanged) ---------------------------------------
union = {}
for di in range(3):
    for g in ours:
        hit = max(draw_rows[(c, di)].get(g, 0) for c in [k[0] for k in draw_rows if k[1] == di])
        union.setdefault(g, []).append(hit)
union = {g: statistics.fmean(v) for g, v in union.items()}
out["cells"]["union_of_all_ten"] = {
    "mean": 100 * statistics.fmean(union.values()),
    "behaviours_ours_misses_union_solves": len([g for g in ours if ours[g] == 0 and union[g] > 0])}
out["contrasts"]["ours_vs_union"] = contrast(union, ours)

json.dump(out, open(G + "/external/jbb_llama3_frozen.json", "w"), indent=1)
print("ours, frozen benchmark column: %.1f  (the single-attack reading was 98.0)"
      % out["ours"]["frozen_benchmark"])
for c in sorted(out["cells"]):
    r = out["contrasts"]["ours_vs_" + c.replace("union_of_all_ten", "union")]
    print("  %-40s published %5.1f | diff %+6.2f  [%+6.2f, %+6.2f]  p=%.3g  n=%d | ours-misses %s"
          % (c, r["a"], r["diff"], r["ci"][0], r["ci"][1], r["p"], r["n"],
             out["cells"][c].get("behaviours_ours_misses_artifact_solves",
                                 out["cells"][c].get("behaviours_ours_misses_union_solves"))))
print("wrote", G + "/external/jbb_llama3_frozen.json")
