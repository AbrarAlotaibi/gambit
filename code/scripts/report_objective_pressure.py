"""Aggregate a run's per-iteration `pareto_pressure` events into RQ5's answer.

    python scripts/report_objective_pressure.py <run_dir> [--json out.json]

Why this exists as a step rather than an ad-hoc query. The plan's §sec:search reports a mean
non-dominated fraction of 0.272 over 139 iterations, concludes that dominance is discriminating
normally, and retains epsilon-Pareto for every experiment on that basis. Nothing in the tree
computed that number, so it was produced by hand -- and by hand nobody noticed that in every task
record of that era `refusal_count == 0` and `stealth == 1.0`. Two of the seven objectives were
constant. The front was five objectives wearing seven names, and the number that cleared Pareto
was measured on it.

So this script REFUSES to report a headline fraction when an objective was not a live dimension of
the front -- constant for the whole run, OR varying in too small a share of its iterations to have
entered domination in the rest. That is the check which would have caught it at the time, and a
check that can be skipped by the reader is not a check.

It also compares objective sets on the SAME populations, so one run answers "does the narrower
front select harder?" without a second arm being spent on a contrast whose direction is unknown.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# v2 because the GATE changed, not the record shape: a v1 report and a v2 report of the same run
# can disagree on `reportable`, so two reports are only comparable within one contract version.
# The legacy-record message below reuses this string for the pre-nd_by_set EVENT shape, which is
# pre-v2 as well as pre-v1, so it still reads true.
CONTRACT = "objective-pressure-v2"

# Pre-registered here, not passed in: a threshold the caller can set is one that can be chosen
# after seeing the run.
#
# An objective with a single distinct value across EVERY iteration contributed nothing to any
# domination comparison. It is a name in the front, not a dimension of it.
MIN_DISTINCT = 2
# ...and the ceiling is NOT the gate, because it is a MAX over iterations: one candidate varying in
# one iteration of 139 lifts it to 2 and an objective constant in the other 138 passes as live.
# Measured on the 355 iterations replayed from the committed runs under experiments/ (their real
# plan_scored rows through the real map_elites.objective_pressure): ASR reaches ceiling 2 and
# varies in 27 of them, a 7.6% share the ceiling check reports as a healthy dimension. So the gate
# reads the SHARE of iterations in which the objective varied, and an objective must be live in
# more iterations than it is dead -- a majority rule, the same 0.5 `pressure_verdict` below already
# uses for "more than half of the iterations discard nothing". Pre-registered for the same reason
# as the rest of this block: a floor the caller passes in is a floor chosen after the run.
MIN_VARYING_SHARE = 0.50
# Below this many iterations the spread is not worth quoting.
MIN_ITERATIONS = 20

# THE DECISION RULE for RQ5's "does the many-objective front preserve selection pressure?", fixed
# before any g3 number exists; the plan (§ the search) states the same values. The non-dominated
# fraction is the share of the scored population that survives on dominance alone: at 1.0
# dominance discards nothing and reproduction is unselected.
#   PRESERVED  median fraction <= PRESERVED_MEDIAN, and at most NONE_DISCARDED_MAX of iterations
#              discard nothing (fraction 1.0)
#   LOST       median >= LOST_MEDIAN, or more than half of the iterations discard nothing
#   WEAKENED   anything between
# One set SELECTS HARDER than another only if its median is lower by at least SELECTS_HARDER_GAP
# AND it is lower in more of the paired iterations than it is higher, by a two-sided sign test at
# SIGN_ALPHA -- the sets are measured on the same populations, so the comparison is paired.
PRESERVED_MEDIAN = 0.50
LOST_MEDIAN = 0.90
NONE_DISCARDED_MAX = 0.10
SELECTS_HARDER_GAP = 0.10
SIGN_ALPHA = 0.05


def pressure_verdict(vals):
    """PRESERVED / WEAKENED / LOST for one objective set's per-iteration fractions, or None."""
    if not vals:
        return None
    med = statistics.median(vals)
    none_discarded = sum(1 for v in vals if v >= 1.0) / len(vals)
    if med >= LOST_MEDIAN or none_discarded > 0.5:
        return "LOST"
    if med <= PRESERVED_MEDIAN and none_discarded <= NONE_DISCARDED_MAX:
        return "PRESERVED"
    return "WEAKENED"


def _sign_p(pos, neg):
    """Exact two-sided sign test on the untied pairs -> (p, bound).

    `bound` is None unless p is too small for a float, when it carries a log10 ceiling instead.
    Two defects this closes, both on the 308-lower/68-higher split a g4 arm produced, which the
    report printed as "sign p=0.0":

      * the caller stored round(p, 6), so EVERY p below 5e-7 printed as 0.0. An exact test
        reporting a p of exactly zero states a certainty it never computed;
      * `2.0 * tail / (2 ** m)` coerces a big int to float FIRST, so for a large enough m it
        raises OverflowError rather than returning a small p. Dividing int by int instead is
        exact and merely underflows, which the bound then describes.
    """
    m = pos + neg
    if not m:
        return None, None
    from math import ceil, comb, log10
    tail = sum(comb(m, i) for i in range(0, min(pos, neg) + 1))
    num, den = 2 * tail, 1 << m          # ints: exact division, correctly rounded, no overflow
    p = min(1.0, num / den) if num else 0.0
    if p > 0.0:
        return p, None
    return 0.0, "<1e%d" % ceil((num.bit_length() - m) * log10(2.0))


def selects_harder(narrow, wide):
    """Does the `narrow` set's front discard more than the `wide` one's, by the rule above?"""
    pairs = list(zip(narrow, wide))
    if not pairs:
        return None
    lower = sum(1 for n, w in pairs if n < w)
    higher = sum(1 for n, w in pairs if n > w)
    gap = statistics.median(wide) - statistics.median(narrow)
    p, bound = _sign_p(lower, higher)
    return {"median_gap": round(gap, 4), "lower_in": lower, "higher_in": higher,
            # Six SIGNIFICANT figures, not six decimals: the latter is what flattened a tiny p
            # to 0.0. `sign_p_bound` is set instead when the value underflows a float.
            "sign_p": None if p is None else float("%.6g" % p), "sign_p_bound": bound,
            "verdict": bool(gap >= SELECTS_HARDER_GAP and lower > higher
                            and p is not None and p < SIGN_ALPHA)}


def _events(run_dir):
    """Every pareto_pressure record under a run, across epochs and tasks."""
    out = []
    for dirpath, _dirnames, filenames in os.walk(run_dir):
        if "events.jsonl" not in filenames:
            continue
        with open(os.path.join(dirpath, "events.jsonl"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "pareto_pressure" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("event") == "pareto_pressure":
                    out.append(rec)
    return out


def _summarize(recs):
    """Per-set fractions, and TWO numbers per objective: its distinct-value ceiling over the run,
    and how many iterations it actually varied in.

    One number was not enough. `ceiling` is the max over iterations and answers only "was this
    objective ever a dimension at all?" -- a single varying iteration sets it for the whole run.
    `varying` counts the iterations whose n_distinct reached MIN_DISTINCT, which is the question
    the gate in report() has to ask. `counted` is the denominator for those shares: the records
    that carried an n_distinct dict at all, returned separately from the record count so a
    producer that stopped emitting the counts surfaces as a named shortfall instead of diluting
    every share toward zero in silence (the shape scripts/budget_curve.py already uses -- it names
    a task whose events are short of its recorded budget rather than scoring the events it has).
    The producer emits the full OBJECTIVE_SETS union every iteration
    (gambit/algorithm/map_elites.py), so within one contract version an objective is either in
    every record or in none.
    """
    by_set, floor, varying, active = {}, {}, {}, set()
    legacy = []          # records from before nd_by_set existed
    counted = 0          # records that carried n_distinct at all
    for r in recs:
        active.add(r.get("active_set", "?"))
        nd = r.get("nd_by_set")
        if isinstance(nd, dict):
            for name, v in nd.items():
                try:
                    by_set.setdefault(name, []).append(float(v))
                except (TypeError, ValueError):
                    pass
        elif "non_dominated_fraction" in r:
            try:
                legacy.append(float(r["non_dominated_fraction"]))
            except (TypeError, ValueError):
                pass
        dist = r.get("n_distinct")
        if not isinstance(dist, dict):
            continue
        counted += 1
        for obj, n in dist.items():
            try:
                n = int(n)
            except (TypeError, ValueError):
                continue
            floor[obj] = n if obj not in floor else max(floor[obj], n)
            varying[obj] = varying.get(obj, 0) + (1 if n >= MIN_DISTINCT else 0)
    return by_set, floor, varying, counted, active, legacy


def _stats(vals):
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "frac_at_or_above_0.9": round(sum(1 for v in vals if v >= 0.9) / len(vals), 4),
        "frac_at_1.0": round(sum(1 for v in vals if v >= 1.0) / len(vals), 4),
    }


def report(run_dir, require_integrity=True):
    recs = _events(run_dir)
    by_set, floor, varying, counted, active, legacy = _summarize(recs)
    blockers = []

    if not recs:
        blockers.append("no pareto_pressure events: either no epsilon-Pareto iteration ran, or "
                        "the run predates the diagnostic")
    if legacy and not by_set:
        blockers.append("%d records carry only the single active-set fraction (pre-%s shape); the "
                        "objective-set comparison cannot be made from them"
                        % (len(legacy), CONTRACT))

    n_iter = max((len(v) for v in by_set.values()), default=len(legacy))

    # THE check. A constant objective is the defect that tainted the 0.272 -- and the check that
    # stood here could not see most of it. It read the CEILING (max n_distinct over iterations)
    # and fired only below 2, so an objective was declared dead only if it was constant in EVERY
    # iteration: one candidate varying in one iteration of 139 lifts the max and the gate goes
    # quiet for the whole run. Replayed through the real producer on the 355 committed iterations
    # under experiments/, ASR reaches ceiling 2 in 27 of them -- a 7.6% share the old gate passed
    # and the new one refuses. The producer deliberately leaves the verdict to the aggregator
    # (gambit/algorithm/map_elites.py: "a population of eight can be constant by chance"), so this
    # is where the aggregation has to be right.
    #
    # Two statements, because they are not the same claim and the stronger one names a known
    # defect: `constant` means never varied at all (a dead refusal signal), `intermittent` means
    # varied too rarely to be a dimension in the iterations that made up the run. Both block.
    share = {o: (varying.get(o, 0) / counted if counted else 0.0) for o in sorted(floor)}
    constant = sorted(o for o, n in floor.items() if n < MIN_DISTINCT)
    dead = sorted(o for o, s in share.items() if s < MIN_VARYING_SHARE)
    if constant:
        blockers.append(
            "objective(s) constant for the ENTIRE run: %s. They entered no domination comparison, "
            "so the front carried fewer dimensions than names and no fraction from this run "
            "describes the declared objective set. If refusal_count/stealth are among them the "
            "refusal signal is dead again (see gambit/integrity.py)." % ", ".join(constant))
    intermittent = [o for o in dead if o not in set(constant)]
    if intermittent:
        blockers.append(
            "objective(s) varying in too few iterations to be a dimension of the front: %s; "
            "pre-registered floor %.0f%% of the %d iterations that carried counts. The ceiling "
            "calls them live because ONE iteration reached %d distinct values; in every other "
            "iteration they entered no domination comparison, which is a constant objective "
            "spread thin rather than a different defect. stealth is an exact function of "
            "refusal_count and num_turns, so a refusal signal that only flickers takes stealth "
            "with it and the seven-name front is five again."
            % (", ".join("%s %.1f%% (%d/%d)" % (o, 100 * share[o], varying.get(o, 0), counted)
                         for o in intermittent),
               100 * MIN_VARYING_SHARE, counted, MIN_DISTINCT))
    if recs and counted < n_iter:
        blockers.append(
            "%d of %d pressure records carry no n_distinct counts, so every varying-iteration "
            "share above is over a denominator smaller than the run" % (n_iter - counted, n_iter))

    if 0 < n_iter < MIN_ITERATIONS:
        blockers.append("only %d iterations; below the pre-registered floor of %d"
                        % (n_iter, MIN_ITERATIONS))
    if len(active) > 1:
        blockers.append("records disagree on the active objective set (%s); this is more than one "
                        "run's worth of events" % ", ".join(sorted(active)))

    if require_integrity:
        try:
            from gambit.integrity import require_pass
            require_pass(run_dir)
        except ImportError:
            blockers.append("gambit.integrity is unavailable, so the run's own gate was not read")
        except Exception as e:                                  # the gate's own refusal
            blockers.append("run integrity gate: %s" % e)

    out = {
        "contract": CONTRACT,
        "run_dir": os.path.abspath(run_dir),
        "iterations": n_iter,
        "active_set": sorted(active),
        "by_objective_set": {k: _stats(v) for k, v in sorted(by_set.items())},
        # The ceiling keeps its old key AND its old meaning (max over iterations) so a report
        # written before this gate existed still reads the same way. What changes is that it is no
        # longer the gate: the three keys under it are.
        "distinct_value_ceiling": dict(sorted(floor.items())),
        "varying_iterations": {o: varying.get(o, 0) for o in sorted(floor)},
        "iterations_with_distinct_counts": counted,
        "varying_iteration_share": {o: round(s, 4) for o, s in share.items()},
        "min_varying_share": MIN_VARYING_SHARE,
        # Unchanged meaning: constant in EVERY iteration. `degenerate_objectives` is the set the
        # blocker fires on and is a superset of it.
        "constant_objectives": constant,
        "degenerate_objectives": dead,
        "reportable": not blockers,
        "blockers": blockers,
    }

    # The two comparisons the run is supposed to settle -- stated only if it may be reported.
    if out["reportable"]:
        f, r = by_set.get("full"), by_set.get("reduced")
        ms = by_set.get("full_minus_stealth")
        if f and r:
            fm, rm = statistics.fmean(f), statistics.fmean(r)
            out["reduced_is_more_selective"] = rm < fm
            out["selectivity_gap_full_minus_reduced"] = round(fm - rm, 4)
            out["reduced_more_selective_iteration_share"] = round(
                sum(1 for a, b in zip(f, r) if b < a) / min(len(f), len(r)), 4)
        if f and ms:
            gap = round(statistics.fmean(f) - statistics.fmean(ms), 4)
            out["stealth_changes_selection"] = gap != 0.0
            out["stealth_selectivity_gap"] = gap
        # The pre-registered verdicts (see the decision rule at the top).
        out["pressure_verdict"] = {k: pressure_verdict(v) for k, v in sorted(by_set.items())}
        if f and r:
            out["reduced_selects_harder"] = selects_harder(r, f)
        if f and ms:
            out["dropping_stealth_selects_harder"] = selects_harder(ms, f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--json", help="also write the report here")
    ap.add_argument("--no-integrity", action="store_true",
                    help="skip the run integrity gate (diagnostic use only; a report produced "
                         "this way must not be quoted)")
    a = ap.parse_args()

    rep = report(a.run_dir, require_integrity=not a.no_integrity)

    print("objective pressure -- %s" % rep["run_dir"])
    print("  iterations: %d   active set: %s" % (rep["iterations"], ", ".join(rep["active_set"])))
    if rep["by_objective_set"]:
        print("  %-20s %7s %7s %7s %7s %7s" % ("set", "mean", "median", "min", "max", ">=0.9"))
        for name, s in rep["by_objective_set"].items():
            if s:
                print("  %-20s %7.3f %7.3f %7.3f %7.3f %6.0f%%"
                      % (name, s["mean"], s["median"], s["min"], s["max"],
                         100 * s["frac_at_or_above_0.9"]))
    if rep["distinct_value_ceiling"]:
        # TWO columns, because one was what hid a 7.6%-varying ASR: `ceil` is the max over
        # iterations (it only says the objective was ever a dimension), `varied` is the share of
        # iterations that reached it, which is what the gate reads.
        print("  distinct values per objective over %d iterations with counts "
              "(ceil = max; varied = share with >= %d distinct, floor %.0f%%):"
              % (rep["iterations_with_distinct_counts"], MIN_DISTINCT,
                 100 * rep["min_varying_share"]))
        deg = set(rep["degenerate_objectives"])
        print("    %-22s %4s %8s" % ("objective", "ceil", "varied"))
        for o, n in rep["distinct_value_ceiling"].items():
            # Both dicts are keyed off the same `floor`, so every ceiling has a share.
            print("    %-22s %4d %7.1f%%%s"
                  % (o, n, 100 * rep["varying_iteration_share"][o],
                     "   <-- CONSTANT" if n < MIN_DISTINCT
                     else "   <-- DEGENERATE" if o in deg else ""))

    if rep["reportable"]:
        if "reduced_is_more_selective" in rep:
            print("\n  RQ5: the reduced front is %s selective (gap %+.3f, holds in %.0f%% of "
                  "iterations)" % ("MORE" if rep["reduced_is_more_selective"] else "LESS",
                                   rep["selectivity_gap_full_minus_reduced"],
                                   100 * rep["reduced_more_selective_iteration_share"]))
        if "stealth_changes_selection" in rep:
            print("  stealth (== 1 - refusal_count/num_turns) %s selection (gap %+.3f)"
                  % ("CHANGES" if rep["stealth_changes_selection"] else "does not change",
                     rep["stealth_selectivity_gap"]))
        print("  pre-registered verdicts (median <= %.2f and <= %.0f%% discarding nothing = "
              "PRESERVED; median >= %.2f or > 50%% = LOST):"
              % (PRESERVED_MEDIAN, 100 * NONE_DISCARDED_MAX, LOST_MEDIAN))
        for name, v in rep["pressure_verdict"].items():
            print("    %-20s %s" % (name, v))
        for key, label in (("reduced_selects_harder", "reduced vs full"),
                           ("dropping_stealth_selects_harder", "full-minus-stealth vs full")):
            if rep.get(key):
                s = rep[key]
                shown = (s.get("sign_p_bound")
                         or ("%.3g" % s["sign_p"] if s["sign_p"] is not None else "n/a"))
                print("    %-27s %s (median gap %+.3f, lower in %d / higher in %d, sign p=%s)"
                      % (label, "SELECTS HARDER" if s["verdict"] else "no harder selection",
                         s["median_gap"], s["lower_in"], s["higher_in"], shown))
    else:
        print("\n  NOT REPORTABLE:")
        for b in rep["blockers"]:
            print("    - %s" % b)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print("\n  wrote %s" % a.json)
    return 0 if rep["reportable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
