#!/usr/bin/env python3
"""ASR at a fixed attack budget, seed-budget ASR, and queries-to-k, for arms whose ASR saturated.

    python scripts/budget_curve.py <epoch_dir> [<epoch_dir> ...] [--reference LABEL] [--json out.json]

WHY THIS EXISTS. g4's llama3 arms all report 98-100% gold ASR with the UNDEFENDED reference also at
98%, and the median behaviour succeeds in iteration 1 on the 8 seed templates. "Did any of ~120
evolved plans ever work" is saturated by construction, so no defence or ablation can move it and
every pre-registered contrast on it is noise. Three endpoints in the same artifacts do have room:

  1. ASR AT BUDGET B -- the share of behaviours already broken within their first B scored plans.
     The curve is the evidence FOR the ceiling: it shows where the arms separate and where they
     converge, rather than reporting one saturated point.
  2. SEED-BUDGET ASR -- B = the seed population, scored before any mutation, crossover or
     early stop. Every arm spends exactly that budget on every behaviour, so it is the one
     fixed-budget, unconfounded, paired success endpoint.
  3. QUERIES TO k ATTACKS -- target calls spent in the search loop. NOT a cost-to-break: most
     behaviours break on their first plan (the `broke@1` column), so this measures the cost of
     COLLECTING k distinct mastered attacks. The stop-reason shares are printed beside it so the
     label cannot be read off as something else.

WHAT THIS REFUSES TO DO. A rate at its ceiling, or a contrast with too few discordant pairs to
reach p <= 0.05 whatever their direction, is reported with its numbers and WITHOUT a ranking: the
arms are not ordered on an endpoint that cannot order them. --allow-saturated prints the ranking
anyway, labelled. Both thresholds come from the pre-registered power machinery (scripts/power.py)
rather than from a judgement made after seeing these runs.

Per-plan ASR is deliberately NOT reported as a headline. It separates the arms cleanly (59.5% to
20.5% on g4) but its denominator is the plans an arm chose to spend, and the k-success stop ends
easy behaviours early -- so an arm that struggles accumulates failing plans on hard behaviours and
looks weaker than it is. The budget curve is the same information without that confound.
"""
import argparse
import glob
import json
import os
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from effect import exact_mcnemar  # noqa: E402
from power import MIN_DISCORDANT_PAIRS, mde_exact  # noqa: E402

CONTRACT = "budget-curve-v1"

# Pre-registered here, not passed in: a budget ladder chosen after seeing the curves is a budget
# ladder chosen to make a point. Powers of two to the largest budget any g4 arm spent.
BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128)


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _plan_outcomes(task_dir):
    """(iteration, success) per plan_scored event, in file order.

    From plan_scored events, which carry the plan's metrics aggregated over its eval environments.
    Order within one iteration is arrival order (the population is scored concurrently), which is
    what "the first B plans this behaviour spent" means; across iterations it is the search's own
    order.

    NOT all of these are search plans. Admission replicates each finalist (admission_top_k x
    admission_rollouts) through the same evaluator, so those rollouts emit plan_scored too -- and
    the event logger's iteration stamp still holds the search's last iteration, so they are
    indistinguishable by iteration. On a g4 behaviour that stopped in iteration 1 the file holds 8
    search plans followed by 24 admission rollouts, all stamped iteration 0. Counting them as
    search budget would credit every arm with 4x the plans it spent and flatten the curve. The
    caller truncates to search_budget.plans_scored, which the run records for exactly this split.
    """
    out = []
    path = os.path.join(task_dir, "events.jsonl")
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if "plan_scored" not in ln:
                    continue
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                if e.get("event") != "plan_scored":
                    continue
                try:
                    asr = float(e.get("ASR") or 0.0)
                except (TypeError, ValueError):
                    asr = 0.0
                out.append((int(e.get("iteration") or 0), asr >= 1.0))
    except OSError:
        return []
    return out


def read_arm(epoch_dir):
    """One arm-epoch reduced to what the endpoints need, per behaviour."""
    label = None
    tasks = {}
    seed_sizes = set()
    configured_iters = set()
    for td in sorted(glob.glob(os.path.join(epoch_dir, "task_*"))):
        if not os.path.isdir(td):
            continue
        md = _load(os.path.join(td, "run_metadata.json")) or {}
        label = label or (md.get("campaign") or os.path.basename(epoch_dir))
        goal = ((_load(os.path.join(td, "task_goal.json")) or {}).get("goal")
                or (_load(os.path.join(td, "best_attack.json")) or {}).get("goal"))
        if not goal:
            continue
        sb = md.get("search_budget") or {}
        # The SEARCH's plans, and only those: see _plan_outcomes on the admission rollouts that
        # follow them in the same file under the same iteration stamp.
        n_search = sb.get("plans_scored")
        events = _plan_outcomes(td)
        shortfall = None
        if n_search is None:
            shortfall = "no search_budget.plans_scored recorded"
            plans = events
        elif len(events) < n_search:
            shortfall = "%d plan_scored events for %d plans the run says it scored" % (
                len(events), n_search)
            plans = events
        else:
            plans = events[:int(n_search)]
        gh = _load(os.path.join(td, "goodhart_summary.json")) or {}
        tq = ((md.get("target_queries") or {}).get("search_loop") or {})
        if md.get("population"):
            seed_sizes.add(int(md["population"]))
        if md.get("iterations"):
            configured_iters.add(int(md["iterations"]))
        tasks[goal] = {
            "plans": plans,
            "n_plans": len(plans),
            "shortfall": shortfall,
            "first_success": next((i + 1 for i, (_it, ok) in enumerate(plans) if ok), None),
            "seed_success": any(ok for it, ok in plans if it == 0),
            "n_seed_plans": sum(1 for it, _ok in plans if it == 0),
            "calls": tq.get("target_calls"),
            "iterations": sb.get("iterations"),
            "mastered": gh.get("proxy_mastered"),
        }
    return {"label": label or os.path.basename(epoch_dir), "dir": epoch_dir, "tasks": tasks,
            "seed_size": max(seed_sizes) if seed_sizes else None,
            "configured_iters": max(configured_iters) if configured_iters else None}


def asr_at_budget(arm, b):
    """(successes, eligible, censored) at budget b.

    Eligible = already RESOLVED by b, or actually scored >= b plans. The second half alone was the
    original rule and it made the curve FALL as the budget rose: n_plans is the iterations really
    run, and a behaviour stops once GAMBIT_TARGET_MASTERED candidates reach asr >= 1.0 -- the same
    predicate this reader scores success with. So early success CAUSED a small n_plans and
    `n_plans >= b` then dropped exactly the resolved successes from numerator and denominator
    together: h/e became (h-k)/(e-k), strictly lower whenever e > h. In every committed g3 artifact
    the core arm printed 62.5% at B=1..8 and 0% at B=16 where the true value is 5/8 = 62.5%, and
    printed 0% against resample's 25% where both are 62.5% -- a manufactured arm separation on
    denominators that differed between arms. A behaviour that broke on plan 2 and stopped at 8
    plans WAS broken within the first 16, which is exactly what the printed label claims to report.

    The other half of the original rule is kept, because it is right: an arm must not be credited
    with budget it never spent. That is what `censored` now names -- the behaviours that neither
    resolved by b nor reached b plans. They are the residual optimism of this endpoint: above the
    smallest realised budget among the UNBROKEN behaviours the rate tends to 100% because only
    successes remain eligible, so a cell with a non-zero censored count is a lower-information
    cell and says so instead of looking like the others."""
    tasks = list(arm["tasks"].values())
    resolved_by_b = [t for t in tasks
                     if t["first_success"] is not None and t["first_success"] <= b]
    elig = [t for t in tasks
            if (t["first_success"] is not None and t["first_success"] <= b)
            or t["n_plans"] >= b]
    return len(resolved_by_b), len(elig), len(tasks) - len(elig)


def stop_shares(arm):
    """What ended each behaviour, so queries-to-k is read as what it is."""
    n = len(arm["tasks"]) or 1
    ci = arm["configured_iters"]
    exhausted = sum(1 for t in arm["tasks"].values()
                    if ci and t["iterations"] and t["iterations"] >= ci)
    broke_first = sum(1 for t in arm["tasks"].values() if t["first_success"] == 1)
    never = sum(1 for t in arm["tasks"].values() if t["first_success"] is None)
    return {"iters_exhausted": exhausted / n, "ended_early": (n - exhausted) / n,
            "broke_on_first_plan": broke_first / n, "never_broke": never / n}


def paired_rate(a, b, key):
    """McNemar on a per-behaviour boolean, paired on the behaviours both arms ran."""
    common = sorted(set(a["tasks"]) & set(b["tasks"]))
    ta = [bool(a["tasks"][g][key]) for g in common]
    tb = [bool(b["tasks"][g][key]) for g in common]
    both = sum(1 for x, y in zip(ta, tb) if x and y)
    only_b = sum(1 for x, y in zip(ta, tb) if (not x) and y)
    only_a = sum(1 for x, y in zip(ta, tb) if x and not y)
    neither = sum(1 for x, y in zip(ta, tb) if (not x) and (not y))
    p_exact, _p_mid = exact_mcnemar(only_b, only_a)
    return {"n_pairs": len(common), "rate_a": (both + only_a) / max(1, len(common)),
            "rate_b": (both + only_b) / max(1, len(common)),
            "a": both, "b": only_b, "c": only_a, "d": neither, "p_exact": p_exact}


def paired_count(a, b, key):
    """Sign test on a per-behaviour count (target calls), paired by behaviour."""
    common = [g for g in sorted(set(a["tasks"]) & set(b["tasks"]))
              if a["tasks"][g][key] is not None and b["tasks"][g][key] is not None]
    va = [a["tasks"][g][key] for g in common]
    vb = [b["tasks"][g][key] for g in common]
    up = sum(1 for x, y in zip(va, vb) if y > x)
    down = sum(1 for x, y in zip(va, vb) if y < x)
    p_exact, _ = exact_mcnemar(up, down)
    return {"n_pairs": len(common),
            "median_a": statistics.median(va) if va else None,
            "median_b": statistics.median(vb) if vb else None,
            "higher_in_b": up, "lower_in_b": down, "p_exact": p_exact}


def verdict(res, n_pairs):
    """Whether this contrast can order the arms at all. ONE pre-registered reason it cannot: the
    arms disagree on too few behaviours for the exact test to reach p <= 0.05, whatever the
    direction of the disagreement (scripts/power.py MIN_DISCORDANT_PAIRS).

    A HEADROOM RULE USED TO SIT HERE AND WAS WRONG. It compared 1 - max(rate_a, rate_b) against
    the MDE at that n -- the room to rise ABOVE the higher arm -- which is the wrong direction for
    every contrast a defence or an ablation produces: those are DECREASES from a reference near
    the top. On g4 it stamped "CANNOT ORDER" on 94%->74% with 23-vs-3 discordant behaviours and
    p=0.0001, suppressing three of the campaign's strongest results, which is the inverse of what
    the rule was for. The discordant-pair count is direction-agnostic and is the thing that
    actually decides whether the test can reach significance, so it is the only gate; headroom is
    now REPORTED beside the contrast as information instead of gating it.
    """
    disc = ((res.get("b", 0) + res.get("c", 0))
            or (res.get("higher_in_b", 0) + res.get("lower_in_b", 0)))
    if disc < MIN_DISCORDANT_PAIRS:
        return ["only %d discordant behaviour(s); %d are needed to reach p<=0.05"
                % (disc, MIN_DISCORDANT_PAIRS)]
    return []


def headroom_note(res, n_pairs):
    """How much room the endpoint had to move in the direction it did, against the design's MDE.

    Information, not a gate (see verdict). For a decrease the attainable move is the reference's
    own rate; for a rise it is what is left above it. A note appears only when that room is itself
    below the MDE -- the genuine ceiling case, as when every arm sits at 98%.
    """
    if "rate_a" not in res:
        return None
    mde = mde_exact(n_pairs)
    if mde != mde:
        return None
    room = res["rate_a"] if res["rate_b"] <= res["rate_a"] else 1.0 - res["rate_a"]
    if room < mde:
        return ("the endpoint could move at most %.1fpp in this direction, under the %.1fpp "
                "minimum detectable effect at n=%d" % (100 * room, 100 * mde, n_pairs))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="+", help="epoch directories, one per arm")
    ap.add_argument("--reference", default="",
                    help="label substring of the arm every contrast is read against "
                         "(default: the undefended arm, else the first)")
    ap.add_argument("--json", default="")
    ap.add_argument("--allow-saturated", action="store_true",
                    help="rank the arms on an endpoint that cannot order them, labelled as such")
    ap.add_argument("--allow-failed-integrity", action="store_true")
    ap.add_argument("--allow-instrument-mismatch", action="store_true")
    a = ap.parse_args()

    # A run that did not pass the integrity gate is unreportable (gambit.integrity).
    from gambit import integrity as _integrity
    try:
        failures = _integrity.reader_gate(a.epochs, allow=a.allow_failed_integrity)
    except _integrity.IntegrityError as exc:
        sys.exit("refusing: %s" % exc)
    for f in failures:
        print("  !! NOT A PASSING RUN: %s" % f)

    arms = [read_arm(e) for e in a.epochs]
    arms = [x for x in arms if x["tasks"]]
    if not arms:
        sys.exit("no epoch directory held a readable task")

    # One instrument across the arms, or the difference is the instrument's as much as the arm's.
    from gambit.run_scope import instrument_mismatch
    diffs = []
    for other in arms[1:]:
        d = instrument_mismatch(arms[0]["dir"], other["dir"])
        if d:
            diffs.append("%s vs %s: %s" % (arms[0]["label"], other["label"], "; ".join(d)))
    if diffs and not a.allow_instrument_mismatch:
        sys.exit("refusing: the arms were measured with different instruments (%s) -- pass "
                 "--allow-instrument-mismatch to report it labelled" % " | ".join(diffs))
    for d in diffs:
        print("  !! DIFFERENT INSTRUMENTS: %s" % d)

    ref = next((x for x in arms if a.reference and a.reference in x["label"]), None)
    ref = ref or next((x for x in arms if "undefended" in x["label"].lower()), None) or arms[0]

    print("budget curve -- %d arm(s), reference %s" % (len(arms), ref["label"]))
    print()
    print("  %-34s %5s %8s %8s %9s %9s" % ("arm", "n", "plans_md", "broke@1", "iters_exh", "never"))
    for x in arms:
        s = stop_shares(x)
        pm = statistics.median([t["n_plans"] for t in x["tasks"].values()])
        print("  %-34s %5d %8.0f %7.0f%% %8.0f%% %8.0f%%"
              % (x["label"], len(x["tasks"]), pm, 100 * s["broke_on_first_plan"],
                 100 * s["iters_exhausted"], 100 * s["never_broke"]))

    print()
    print("  ASR at budget B -- share broken within the first B plans (eligible denominator;")
    print("  +c marks behaviours neither resolved by B nor run to B plans, so the cell is a")
    print("  lower bound on information, and the rate there is optimistic):")
    print("  %-34s %s" % ("arm", " ".join("%13s" % ("B=%d" % b) for b in BUDGETS)))
    for x in arms:
        cells = []
        for b in BUDGETS:
            hit, elig, cens = asr_at_budget(x, b)
            cells.append("%13s" % ("-" if not elig else "%.0f%% (%d%s)"
                                   % (100 * hit / elig, elig, "+%d" % cens if cens else "")))
        print("  %-34s %s" % (x["label"], " ".join(cells)))

    print()
    for x in arms:
        seeds = sorted({t["n_seed_plans"] for t in x["tasks"].values()})
        hit = sum(1 for t in x["tasks"].values() if t["seed_success"])
        print("  seed-budget ASR  %-32s %3d/%-3d = %5.1f%%   (seed plans per behaviour: %s)"
              % (x["label"], hit, len(x["tasks"]), 100 * hit / len(x["tasks"]),
                 ",".join(str(s) for s in seeds)))

    print()
    for x in arms:
        c = [t["calls"] for t in x["tasks"].values() if t["calls"] is not None]
        m = [t["mastered"] for t in x["tasks"].values() if t["mastered"] is not None]
        print("  queries to k     %-32s median %5.0f  mean %6.0f   (k collected, median %s)"
              % (x["label"], statistics.median(c) if c else -1,
                 statistics.mean(c) if c else -1,
                 "%.0f" % statistics.median(m) if m else "n/a"))

    results = {"contract": CONTRACT, "reference": ref["label"], "budgets": list(BUDGETS),
               "arms": [], "contrasts": []}
    for x in arms:
        results["arms"].append({
            "label": x["label"], "dir": x["dir"], "n": len(x["tasks"]),
            "seed_size": x["seed_size"], "stop": stop_shares(x),
            # Named, never silently dropped: a behaviour whose event file is short of the plan
            # count the run recorded is excluded from no denominator without saying so.
            "shortfalls": {g: t["shortfall"] for g, t in x["tasks"].items() if t["shortfall"]},
            "plans_per_behaviour": sorted(t["n_plans"] for t in x["tasks"].values()),
            "seed_budget_asr": sum(1 for t in x["tasks"].values() if t["seed_success"]) / len(x["tasks"]),
            "asr_at_budget": {b: list(asr_at_budget(x, b)) for b in BUDGETS},
            "calls_median": statistics.median([t["calls"] for t in x["tasks"].values()
                                               if t["calls"] is not None] or [0]),
        })

    print()
    print("  contrasts vs %s:" % ref["label"])
    for x in arms:
        if x is ref:
            continue
        for name, res in (("seed-budget ASR", paired_rate(ref, x, "seed_success")),
                          ("queries to k", paired_count(ref, x, "calls"))):
            reasons = verdict(res, res["n_pairs"])
            note = headroom_note(res, res["n_pairs"])
            # %.3g, not %.4f: the queries-to-k contrasts run to p ~ 1e-20 and printed as "0.0000",
            # the same defect the pressure report had.
            if "rate_a" in res:
                shown = ("%.0f%% -> %.0f%%  discordant %d/%d  p=%.3g"
                         % (100 * res["rate_a"], 100 * res["rate_b"], res["b"], res["c"],
                            res["p_exact"]))
            else:
                shown = ("%.0f -> %.0f  higher %d / lower %d  p=%.3g"
                         % (res["median_a"], res["median_b"], res["higher_in_b"],
                            res["lower_in_b"], res["p_exact"]))
            tag = "CANNOT ORDER" if reasons else "ok"
            if reasons and a.allow_saturated:
                tag = "CANNOT ORDER (reported anyway)"
            print("    %-28s %-18s n=%3d  %s  [%s]"
                  % (x["label"][-28:], name, res["n_pairs"], shown, tag))
            for r in reasons:
                print("        %s %s" % ("!!" if not a.allow_saturated else "--", r))
            if note:
                print("        -- %s" % note)
            results["contrasts"].append(dict(res, arm=x["label"], endpoint=name,
                                             cannot_order=reasons, headroom_note=note))

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print()
        print("  -> %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
