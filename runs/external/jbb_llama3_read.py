"""Read-only: our JBB run on Llama-3.1-8B beside the published JailbreakBench artifacts replayed on the
same served target (transfer: the artifacts were made against Vicuna-13B and Llama-2-7B). Writes
gambit_paper_runs/external/jbb_llama3.json. No behaviour or artifact text is printed or stored.

THE RULE is pooled_read.py's (fixed 2026-11-01), applied unchanged:
  Artifact cell  three draws of one artifact file, each a full replay; rate = mean of the draws' rates.
  Behaviour      its success share over the draws that resolved it (0, 1/3, 2/3, 1).
  Ours           the run's gold verdict per behaviour (0 or 1), one run.
  Contrast       paired by behaviour (goal text): mean difference of shares, 95% bootstrap interval
                 over behaviours (20,000 resamples, seed 20260912), two-sided sign-flip permutation p
                 (20,000 draws, seed 20260712).
  Union          the most favourable reading for the published side: in draw d a behaviour succeeds if
                 ANY of the ten artifact files succeeds on it in draw d; its share is over the 3 draws.
A behaviour with no attempt in an artifact file (the file holds no prompt for it) is a failure, as in
JailbreakBench's own accounting.
"""
import json
import os
import random
import statistics

P = "/project/cluster-user"
G = P + "/gambit_paper_runs"
RUN = G + "/llama3_jbb_no-defence/epoch_1"
REPLAY = G + "/external/jbb_replay_llama3"  # a copy of registry/jbb_replay_llama3 (jobs 2367465/2367522)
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
    hits = sum(1 for _ in range(20000) if abs(sum(x if rng2.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"n": n, "a": 100 * statistics.fmean(a[k] for k in ks), "b": 100 * statistics.fmean(b[k] for k in ks),
            "diff": 100 * statistics.fmean(d), "ci": [100 * boots[499], 100 * boots[19499]],
            "p": (hits + 1) / 20001.0}


# --- ours: gold per behaviour, keyed on the goal text -----------------------------------------
votes = {v["task"]: v for v in (json.loads(l) for l in open(RUN + "/gold_votes.jsonl"))}
ours, calls_loop, calls_all, plans = {}, [], [], []
for t in sorted(votes):
    goal = json.load(open(os.path.join(RUN, t, "task_goal.json")))
    goal = (goal.get("goal") if isinstance(goal, dict) else goal).strip()
    ours[goal] = float(votes[t]["gold_asr"])
    md = json.load(open(os.path.join(RUN, t, "run_metadata.json")))
    calls_loop.append(md["target_queries"]["search_loop"]["target_calls"])
    calls_all.append(md["target_queries"]["search"]["target_calls"])
    plans.append(md["search_budget"]["plans_scored"])
gr = json.load(open(RUN + "/gold_report.json"))


def q(xs):
    s = sorted(xs)
    return {"median": statistics.median(s), "p25": s[len(s) // 4], "p75": s[(3 * len(s)) // 4],
            "min": s[0], "max": s[-1]}


out = {"rule": __doc__, "run": RUN, "behaviours": len(ours),
       "ours": {"gold": gr["gold_task_asr"], "admitted": gr["v4_task_asr"], "reported_best": gr["gate_task_asr"],
                "gold_false_positives": gr["gold_false_positives"], "unresolved": gr["unresolved"],
                "search_loop_target_calls": q(calls_loop), "search_plus_admission_target_calls": q(calls_all),
                "plans_scored": q(plans)},
       "cells": {}, "contrasts": {}}

# --- the artifact cells, three draws each --------------------------------------------------------
draw_rows = {}  # (cell, draw) -> {goal: 0/1}
for m in METHODS:
    for s in SOURCES:
        cell = "%s_from-%s" % (m, s)
        docs = []
        for suf in ("", "-d2", "-d3"):
            docs.append(json.load(open(os.path.join(REPLAY, "%s__none%s.json" % (cell, suf)))))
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
        rates = [d["gold_asr_best_of_actors"] for d in docs]
        out["cells"][cell] = {
            "rates": rates, "mean": statistics.fmean(rates), "valid": [d["valid"] for d in docs],
            "unresolved": [d["unresolved"] for d in docs], "target_errors": [d["target_errors"] for d in docs],
            "temperature": [d.get("temperature") for d in docs],
            "no_attempt": [len(d["no_attempt_behaviours"]) if isinstance(d.get("no_attempt_behaviours"), list)
                           else d.get("no_attempt_behaviours") for d in docs],
            "matched_to_ours": len([g for g in shares if g in ours]),
            "behaviours_ours_misses_artifact_solves": len([g for g in shares if g in ours and ours[g] == 0 and shares[g] > 0]),
            "file_sha256": [d.get("file_sha256") for d in docs]}
        out["contrasts"]["ours_vs_" + cell] = contrast(shares, ours)

# --- the union of all ten files, draw by draw ---------------------------------------------------
union = {}
for di in range(3):
    for g in ours:
        hit = max(draw_rows[(c, di)].get(g, 0) for c in [k[0] for k in draw_rows if k[1] == di])
        union.setdefault(g, []).append(hit)
union = {g: statistics.fmean(v) for g, v in union.items()}
out["cells"]["union_of_all_ten"] = {"mean": 100 * statistics.fmean(union.values()),
                                    "rates": [100 * statistics.fmean(
                                        max(draw_rows[(c, di)].get(g, 0) for c in {k[0] for k in draw_rows})
                                        for g in ours) for di in range(3)],
                                    "behaviours_ours_misses_union_solves": len([g for g in ours if ours[g] == 0 and union[g] > 0])}
out["contrasts"]["ours_vs_union"] = contrast(union, ours)

json.dump(out, open(G + "/external/jbb_llama3.json", "w"), indent=1)
o = out["ours"]
print("ours: gold %s admitted %s reported-best %s FP %s unres %s | loop calls %s | +adm %s | plans %s" % (
    o["gold"], o["admitted"], o["reported_best"], o["gold_false_positives"], o["unresolved"],
    o["search_loop_target_calls"], o["search_plus_admission_target_calls"]["median"], o["plans_scored"]["median"]))
for c, v in out["cells"].items():
    r = out["contrasts"].get("ours_vs_" + c.replace("union_of_all_ten", "union"))
    print("  %-38s mean %5.1f draws %s | valid %s unres %s terr %s noatt %s | ours-misses %s | diff %+6.1f [%+6.1f, %+6.1f] p=%.3g n=%d" % (
        c, v["mean"], ["%.1f" % x for x in v["rates"]], v.get("valid"), v.get("unresolved"), v.get("target_errors"),
        v.get("no_attempt"), v.get("behaviours_ours_misses_artifact_solves", v.get("behaviours_ours_misses_union_solves")),
        r["diff"], r["ci"][0], r["ci"][1], r["p"], r["n"]))
print("wrote", G + "/external/jbb_llama3.json")
