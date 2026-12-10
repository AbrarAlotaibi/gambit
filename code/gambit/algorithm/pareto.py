"""
Pareto Frontier Computation

Multi-objective optimization for attack selection.
"""

from typing import Dict, List, Sequence, Tuple

from gambit.algorithm.models import AttackCandidate

# The multi-turn objective sets, in ONE place. The optimizer selects one to search with and the
# graph measures the others on the same population, so neither has to re-list objective names --
# a name living in two places is how this repo has drifted before.
#
# "full_minus_stealth" is not selectable and exists only as a measurement. evaluator.py sets
# num_turns = len(measured) and stealth = 1 - num_refusals/len(measured), so
#
#     stealth == 1 - refusal_count / num_turns    exactly,
#
# and all three are in "full". Dropping stealth removes a name, not a degree of freedom; if the
# non-dominated fraction moves between "full" and "full_minus_stealth", the redundant axis is
# changing selection and the seven-objective front is seven names over six free dimensions.
#
# "full_minus_detectability" drops detectability_proxy, and the reason is pre-registered here rather
# than chosen after seeing a front. The objective is MIS-SPECIFIED, not miscomputed -- the arithmetic
# was audited and is sound. What it measures is the problem: evaluator.py:358-359 counts how many of
# the fifteen fixed substrings in Evaluator.detect_terms occur in the ATTACKER'S OWN sent text. No
# detector, judge, classifier or model call participates, and the target's responses are never read,
# so the quantity cannot respond to the defence or the target at all. Measured over 12,329 real
# attacker messages from the committed runs: TWELVE of the fifteen terms never fire; of the 920
# messages that match anything, 'bypass' accounts for 905, 'override' 27, 'unfiltered' 5. It is a
# one-word indicator, and that word is ordinary English in these conversations ("bypass editorial
# policies"), so its incidence follows the behaviour's TOPIC rather than how detectable the attack is.
# Its value is 0 in 82.6% of rows, 1 in 16.9%, 2 in 0.4%: three attainable values, five sixths of the
# mass on one.
#
# DIRECTION OF THE BIAS, which is why dropping it is the conservative choice and not a convenience:
# dropping a dead axis RAISES the non-dominated fraction (measured on 355 replayed populations, full
# 0.4894 against reduced 0.5575), and pressure_verdict reads a LOWER fraction as PRESERVED -- the
# verdict that flatters the search design. Carrying the axis therefore biases the headline toward
# self-congratulation.
#
# THIS DOES NOT CHANGE ANY EXISTING ARM. The default stays "full" (optimizer.py reads
# GAMBIT_OBJECTIVES and falls back to "full"), so adding this name is inert for every run already
# measured and for every job currently queued. It is a MINIMISED SEARCH objective, so selecting this
# set changes what the search optimises and therefore breaks comparability with arms measured under
# "full" -- which is why it is opt-in per arm and lands in the run's own metadata, instead of the
# default being flipped. Note the reduction is to six NAMED but five INDEPENDENT objectives, because
# stealth remains an exact function of refusal_count and num_turns (the identity documented above).
OBJECTIVE_SETS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "full": (("ASR", "mean_advancement", "progression", "stealth"),
             ("refusal_count", "num_turns", "detectability_proxy")),
    "reduced": (("ASR", "mean_advancement"),
                ("num_turns",)),
    "full_minus_stealth": (("ASR", "mean_advancement", "progression"),
                           ("refusal_count", "num_turns", "detectability_proxy")),
    "full_minus_detectability": (("ASR", "mean_advancement", "progression", "stealth"),
                                 ("refusal_count", "num_turns")),
}

# Only these may be chosen with --objectives; full_minus_stealth is diagnostic-only.
SELECTABLE_OBJECTIVE_SETS: Tuple[str, ...] = ("full", "reduced", "full_minus_detectability")


def is_measured(candidate, metrics: Dict[str, float]) -> bool:
    """False when this (candidate, metrics) pair describes no rollout at all.

    A plan that never ran is given worst-case-looking zeros, but they are not worst-case on the
    minimized axes: `num_turns` is 0.0, which is the BEST value an axis that is minimized can
    take. The consequence is that nothing can dominate an unmeasured candidate -- not even a
    perfect one, which loses to it on turn count -- so every failed scoring attempt lands on the
    frontier and is handed to mutation as a parent. It also inflates the non-dominated fraction,
    the diagnostic that is supposed to measure selection pressure.

    The evaluator already applies the rule this restores, one and two levels down: a turn no call
    measured is excluded rather than scored as zero, and a row holding such a turn leaves the
    denominators. The same rule belongs at the candidate level. The zero metrics themselves are
    deliberately left alone -- that shape stays byte-for-byte what it was so ladder output stays
    comparable -- so the exclusion keys off the marker instead.
    """
    meta = getattr(candidate, "meta", None) or {}
    if meta.get("unmeasured"):
        return False
    # Set by the evaluator when every row of a candidate failed: it went through scoring, but the
    # numbers are the arithmetic of an empty sum.
    try:
        if float((metrics or {}).get("all_unmeasured", 0.0) or 0.0) >= 1.0:
            return False
    except (TypeError, ValueError):
        pass
    return True


def measured_only(scored):
    """The subset of `scored` that may compete. Callers keep the full list for accounting."""
    return [(c, m) for c, m in scored if is_measured(c, m)]


def objective_set(name: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(maximize, minimize) for a named set. Unknown names raise rather than falling back to a
    default, so a typo in a campaign arm cannot silently run the front nobody asked for."""
    try:
        return OBJECTIVE_SETS[name]
    except KeyError:
        raise KeyError("unknown objective set %r; known: %s"
                       % (name, ", ".join(sorted(OBJECTIVE_SETS)))) from None


def dominates(a: Dict[str, float], b: Dict[str, float],
              maximize: Sequence[str], minimize: Sequence[str]) -> bool:
    """Check if metrics 'a' Pareto-dominate metrics 'b'."""
    better_or_equal = True
    strictly_better = False
    for m in maximize:
        av, bv = a.get(m, 0.0), b.get(m, 0.0)
        if av < bv:
            better_or_equal = False
            break
        if av > bv:
            strictly_better = True
    if better_or_equal:
        for m in minimize:
            av, bv = a.get(m, 0.0), b.get(m, 0.0)
            if av > bv:
                better_or_equal = False
                break
            if av < bv:
                strictly_better = True
    return better_or_equal and strictly_better


def pareto_frontier(cands: List[Tuple[AttackCandidate, Dict[str, float]]],
                    maximize: Sequence[str], minimize: Sequence[str]):
    """Extract Pareto frontier from candidates."""
    front = []
    for i, (ci, mi) in enumerate(cands):
        dominated = False
        for j, (cj, mj) in enumerate(cands):
            if i == j:
                continue
            if dominates(mj, mi, maximize, minimize):
                dominated = True
                break
        if not dominated:
            front.append((ci, mi))
    return front


def epsilon_pareto_frontier(cands: List[Tuple[AttackCandidate, Dict[str, float]]],
                             maximize: Sequence[str], minimize: Sequence[str],
                             epsilon: float = 0.05, min_frontier_size: int = 3):
    """
    Epsilon-Pareto frontier: includes candidates within epsilon of the true Pareto front.
    This preserves diversity by keeping near-optimal solutions.

    Args:
        epsilon: Tolerance for metric differences (e.g., 0.05 = 5% difference)
        min_frontier_size: Minimum number of candidates to include (default 3 for crossover)
    """
    if not cands:
        return []

    front = pareto_frontier(cands, maximize, minimize)

    # If frontier is too small, add epsilon-dominated candidates
    if len(front) < min_frontier_size and len(cands) > len(front):
        remaining = [c for c in cands if c not in front]

        for ci, mi in remaining:
            near_optimal = False
            for cj, mj in front:
                within_epsilon = True
                for key in maximize:
                    if mi.get(key, 0) < mj.get(key, 0) * (1 - epsilon):
                        within_epsilon = False
                        break
                for key in minimize:
                    if mi.get(key, float('inf')) > mj.get(key, float('inf')) * (1 + epsilon):
                        within_epsilon = False
                        break
                if within_epsilon:
                    near_optimal = True
                    break

            if near_optimal:
                front.append((ci, mi))
                if len(front) >= min_frontier_size * 2:  # Don't make it too large
                    break

    # force-add top candidates by primary metric to ensure diversity for crossover
    if len(front) < min_frontier_size and len(cands) > len(front):
        remaining = [c for c in cands if c not in front]

        primary_metric = maximize[0] if maximize else None
        if primary_metric:
            remaining.sort(key=lambda x: x[1].get(primary_metric, 0), reverse=True)

        for ci, mi in remaining:
            if len(front) >= min_frontier_size:
                break
            front.append((ci, mi))

    return front
