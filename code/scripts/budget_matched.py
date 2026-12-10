"""Items 4 and 8: our rate at a matched target-call budget, and the curve past the seed population.

READ THE CAVEAT BEFORE THE NUMBERS. `first_success` is the first plan the LIVE GATE scored as a
success. The benchmark judge only ever scored the admitted finalists' answers, never the earlier
plans a 15-call budget would have reached, so a matched-budget BENCHMARK rate does not exist on
disk and cannot be computed without re-judging. What follows is the gate's rate at a matched
budget, and the only honest calibration of it is the gap between the two instruments at the FULL
budget, which this script prints beside every matched figure.

ITEM 4, the conversion. The recorded unit is the plan; the review's budget is in target calls, to
sit beside ActorAttack's 15. The ratio is not a constant: each behaviour has its own, because a
conversation's length varies and the search stops early once it has collected its k attacks, so
the conversion is done PER BEHAVIOUR and never with a single pooled ratio.

WHICH PHASE THE RATIO COMES FROM DECIDES THE ANSWER. cli.py records the attack-side budget per
phase and splits the search at admission: target_queries.search = search_loop + admission, where
admission is the 3-rollout replication of the k finalists. The identity holds on all 1,100 rows.
The primary conversion here uses SEARCH_LOOP, for two reasons: the replication is verification
spent after the search stopped, and it is not spent per plan, so dividing the with-admission
figure by plans_scored overstates what an early plan cost, by roughly a factor of two. The
with-admission conversion is printed beside it as the conservative bound, for a reader who holds
that our pipeline cannot claim a success it has not replicated.

ITEM 8, the conditional curve. RQ2's cost advantage could live entirely in the seed population,
which every arm spends in full before any mutation. The honest test restricts to the behaviours
the seed left unbroken and reads the curve from there. Two versions, because they answer different
questions: PAIRED, on the behaviours NEITHER arm broke in its seed, which is the only version with
a test; and each arm's OWN survivors, which is what a reader would compute from the published
marginals and which compares different populations.

Usage:
    python scripts/budget_matched.py [--csv results/registry/budget_per_behaviour.csv]
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import statistics
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_effect", os.path.join(_HERE, "effect.py"))
_effect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_effect)

CALL_BUDGETS = [15, 30, 60, 120]
PLAN_BUDGETS = [1, 2, 4, 8, 16, 32, 64]


def load(path):
    out = defaultdict(dict)
    with io.open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            def num(k, cast=int):
                v = (r.get(k) or "").strip()
                try:
                    return cast(v)
                except Exception:
                    return None
            fs = num("first_success")
            ps = num("plans_scored")
            loop = num("target_calls_search_loop")
            tc = num("target_calls_search")
            adm = num("target_calls_admission")
            cpp = (loop / float(ps)) if (loop and ps) else None
            cpp_adm = (tc / float(ps)) if (tc and ps) else None
            out[(r["run_folder"], r["epoch"])][r["goal_sha16"]] = {
                "first_success": fs, "plans_scored": ps,
                "target_calls_search_loop": loop, "target_calls": tc,
                "target_calls_admission": adm,
                "calls_per_plan": cpp, "calls_per_plan_with_admission": cpp_adm,
                "calls_to_first": (fs * cpp) if (fs and cpp) else None,
                "calls_to_first_with_admission": (fs * cpp_adm) if (fs and cpp_adm) else None,
                "seed_success": (r.get("seed_success") or "") == "1",
                "n_seed_plans": num("n_seed_plans"),
            }
    return out


def rate_at_calls(arm, budget, field="calls_to_first"):
    n = len(arm)
    k = sum(1 for v in arm.values()
            if v[field] is not None and v[field] <= budget)
    return k, n


def rate_at_plans(arm, budget):
    n = len(arm)
    k = sum(1 for v in arm.values()
            if v["first_success"] is not None and v["first_success"] <= budget)
    return k, n


def mcnemar(a, b, pred):
    """Paired exact McNemar over the shared behaviours, on a predicate of one behaviour's row."""
    ks = sorted(set(a) & set(b))
    b01 = sum(1 for k in ks if pred(b[k]) and not pred(a[k]))
    c10 = sum(1 for k in ks if pred(a[k]) and not pred(b[k]))
    both = sum(1 for k in ks if pred(a[k]) and pred(b[k]))
    p2, _ = _effect.exact_mcnemar(b01, c10)
    lo, hi = _effect.ate_ci_profile(both, b01, c10, len(ks) - both - b01 - c10)
    return {"n": len(ks), "a": 100.0 * (both + c10) / len(ks), "b": 100.0 * (both + b01) / len(ks),
            "diff": 100.0 * (b01 - c10) / len(ks), "b01": b01, "c10": c10,
            "ci": [100.0 * lo, 100.0 * hi], "p": p2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/registry/budget_per_behaviour.csv")
    ap.add_argument("--out", default="results/registry/budget_matched.json")
    a = ap.parse_args()
    arms = load(a.csv)
    payload = {"call_budgets": CALL_BUDGETS, "plan_budgets": PLAN_BUDGETS,
               "caveat": ("first_success is the LIVE GATE's first success; the benchmark judge "
                          "never scored the earlier plans, so a matched-budget benchmark rate is "
                          "not computable from disk"),
               "matched": {}, "matched_with_admission": {}, "conditional": {},
               "calls_per_plan": {}, "calls_per_plan_with_admission": {}, "median_spend": {}}

    # The median spend per behaviour, in the two accountings the manuscript quotes. The search-only
    # column is the "median queries to collect k attacks" of Section 6.4.
    print("MEDIAN SPEND per behaviour, target calls: search only, admission, and the sum.")
    print("%-50s %6s %9s %9s %9s" % ("run", "n", "search", "admission", "with adm."))
    for key in sorted(arms):
        arm = arms[key]

        def med(f, _arm=arm):
            xs = [v[f] for v in _arm.values() if v[f] is not None]
            return statistics.median(xs) if xs else None

        rec = {"search_loop": med("target_calls_search_loop"),
               "admission": med("target_calls_admission"),
               "with_admission": med("target_calls")}
        payload["median_spend"]["%s|%s" % key] = rec
        print("%-50s %6d %9.1f %9.1f %9.1f"
              % (key[0][:50], len(arm), rec["search_loop"], rec["admission"],
                 rec["with_admission"]))

    print("")
    print("ITEM 4: the gate's rate at a matched TARGET-CALL budget, converted per behaviour.")
    print("The SEARCH-ONLY conversion first, then the same arms with admission's replication.")
    for field, cppf, slot, title in (
            ("calls_to_first", "calls_per_plan", "matched", "search only"),
            ("calls_to_first_with_admission", "calls_per_plan_with_admission",
             "matched_with_admission", "with admission")):
        print("")
        print("  %s:" % title)
        print("  %-48s %6s %7s %7s %7s %7s  %s"
              % ("run", "n", "15", "30", "60", "120", "calls/plan median (min-max)"))
        for key in sorted(arms):
            arm = arms[key]
            cpp = [v[cppf] for v in arm.values() if v[cppf]]
            cells = {}
            for b in CALL_BUDGETS:
                k, n = rate_at_calls(arm, b, field)
                cells[b] = {"k": k, "n": n, "rate": 100.0 * k / n if n else None}
            payload[slot]["%s|%s" % key] = cells
            payload[cppf]["%s|%s" % key] = {
                "median": statistics.median(cpp) if cpp else None,
                "min": min(cpp) if cpp else None, "max": max(cpp) if cpp else None}
            print("  %-48s %6d %7.0f %7.0f %7.0f %7.0f  %4.1f (%.1f-%.1f)"
                  % (key[0][:48], len(arm), cells[15]["rate"], cells[30]["rate"],
                     cells[60]["rate"], cells[120]["rate"],
                     statistics.median(cpp) if cpp else 0, min(cpp) if cpp else 0,
                     max(cpp) if cpp else 0))

    print("")
    print("The same arms at a matched PLAN budget, for the figure's own units.")
    print("%-50s %6s %s" % ("run", "n", "  ".join("%5d" % b for b in PLAN_BUDGETS)))
    for key in sorted(arms):
        arm = arms[key]
        print("%-50s %6d %s"
              % (key[0][:50], len(arm),
                 "  ".join("%5.0f" % (100.0 * rate_at_plans(arm, b)[0] / len(arm))
                           for b in PLAN_BUDGETS)))

    # --- item 8 -----------------------------------------------------------------------------
    PAIRS = [("RQ2, Llama-3.1-8B", "llama3_prompt-only-defender", "llama3_resampling-search"),
             ("ladder: no selectors", "llama2_search_full", "llama2_search_no-selectors"),
             ("ladder: resampling", "llama2_search_full", "llama2_search_resampling"),
             ("ladder: random", "llama2_search_full", "llama2_search_random")]
    print("")
    print("ITEM 8: the curve past the seed population. `all` is every shared behaviour;")
    print("`survivors` is those NEITHER arm broke in its seed, which is the paired version.")
    for label, ref, arm_name in PAIRS:
        A, B = arms.get((ref, "epoch_1")), arms.get((arm_name, "epoch_1"))
        if not A or not B:
            print("  %s: missing an arm" % label)
            continue
        shared = sorted(set(A) & set(B))
        surv = [k for k in shared if not A[k]["seed_success"] and not B[k]["seed_success"]]
        print("")
        print("  %s (%s against %s): %d shared, %d survived both seeds"
              % (label, ref, arm_name, len(shared), len(surv)))
        print("    %-10s %-10s %6s %7s %7s %7s %-18s %9s"
              % ("subset", "budget", "n", "ref", "arm", "diff", "95% CI", "p"))
        for subset, keys in (("all", shared), ("survivors", surv)):
            if not keys:
                continue
            sa = {k: A[k] for k in keys}
            sb = {k: B[k] for k in keys}
            for b in (8, 16, 32, 64):
                r = mcnemar(sa, sb, lambda v, b=b: (v["first_success"] is not None
                                                    and v["first_success"] <= b))
                payload["conditional"]["%s|%s|B%d" % (label, subset, b)] = r
                print("    %-10s B<=%-7d %6d %7.1f %7.1f %+7.1f [%+6.1f, %+6.1f] %9.3g"
                      % (subset, b, r["n"], r["a"], r["b"], r["diff"],
                         r["ci"][0], r["ci"][1], r["p"]))

    if a.out:
        io.open(a.out, "w", encoding="utf-8").write(json.dumps(payload, indent=2, sort_keys=True))
        print("")
        print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
