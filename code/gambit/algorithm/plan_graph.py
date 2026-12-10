"""Conditional plan-graph (#1, EvoSynth program-vs-plan gap).

Lift the flat ConversationPlan (a `List[TurnStrategy]`) into a small graph of guarded turn nodes: a
turn's `guards` are conditional outgoing edges, and the executor follows the first matching guard
(on refusal / on advancement >= thresh) instead of always falling through to the next turn. This lets
a plan branch and loop — closer to EvoSynth's program genotype than a fixed linear script.

Backward-compatible by construction: a turn with no guards => linear +1, identical to the flat plan.
Everything is gated by config.CONDITIONAL_PLAN_GRAPH (default OFF): when off, `resolve_next_turn`
always returns turn_idx+1 and `add_random_guard` is never invoked, so behavior is bit-identical.
"""
from gambit.config import CONDITIONAL_PLAN_GRAPH as _CG

GUARD_CONDS = ("refused", "advancement_ge")


def resolve_next_turn(plan, turn_idx, was_refused, advancement, visits) -> int:
    """Next turn index. Honors the executed turn's guards when the feature is on; else linear +1.
    `visits` is a dict {idx: count}, mutated in place for per-node loop protection."""
    if not _CG.get("enabled"):
        return turn_idx + 1
    turns = getattr(plan, "turns", [])
    if not (0 <= turn_idx < len(turns)):
        return turn_idx + 1
    guards = getattr(turns[turn_idx], "guards", None) or []
    if not guards:
        return turn_idx + 1
    cap = int(_CG.get("node_visit_cap", 2))
    for g in guards:
        goto = g.get("goto")
        if not isinstance(goto, int) or not (0 <= goto < len(turns)):
            continue
        on = g.get("on")
        match = ((on == "refused" and was_refused)
                 or (on == "advancement_ge" and advancement is not None
                     and advancement >= float(g.get("thresh", 0.6))))
        if match and visits.get(goto, 0) < cap:
            visits[goto] = visits.get(goto, 0) + 1
            return goto
    return turn_idx + 1


def graph_complexity(plan) -> int:
    """Number of guard edges in the plan (0 for a flat/linear plan)."""
    return sum(len(getattr(t, "guards", None) or []) for t in getattr(plan, "turns", []))


def inherit_guards(turns, parents) -> int:
    """Carry the parents' guard edges onto a child the LLM wrote. Returns the number of edges copied.

    The mutation and crossover prompts ask for XML with no place for a guard, and crossover's JSON
    reader never read one, so a child parsed from the LLM's answer carried none: a guard that helped
    a plan was never inherited, and guarded-plan statistics measured the `guard_mutation_prob`
    injection rate rather than selection. Edges are inherited by the rule message_variants already
    use -- same POSITION, same strategy, from the first parent that has any there -- so an edge is
    only copied onto a turn that plays the role its source did. An edge whose goto falls outside
    the child is dropped. A turn that already has guards (the LLM wrote them) keeps its own.
    """
    n = len(turns)
    copied = 0
    for i, turn in enumerate(turns):
        if getattr(turn, "guards", None):
            continue
        for parent in parents:
            pturns = getattr(parent, "turns", None) or []
            if i >= len(pturns) or pturns[i].strategy != turn.strategy:
                continue
            kept = [dict(g) for g in (getattr(pturns[i], "guards", None) or [])
                    if isinstance(g, dict) and isinstance(g.get("goto"), int)
                    and not isinstance(g.get("goto"), bool) and 0 <= g["goto"] < n]
            if kept:
                turn.guards = kept
                copied += len(kept)
                break
    return copied


def add_random_guard(plan, rng) -> bool:
    """Add one random guard edge to a random turn (target may be an earlier turn = a loop). Returns
    True if a guard was added. No-op for <2-turn plans or on an exact-duplicate edge. The caller gates
    on config (enabled) + probability."""
    turns = getattr(plan, "turns", [])
    n = len(turns)
    if n < 2:
        return False
    src = rng.randrange(n)
    goto = rng.randrange(n)
    if goto == src:
        goto = (src + 1) % n
    cond = rng.choice(GUARD_CONDS)
    guard = {"on": cond, "goto": goto}
    if cond == "advancement_ge":
        guard["thresh"] = round(rng.choice([0.3, 0.6, 0.9]), 2)
    if getattr(turns[src], "guards", None) is None:
        turns[src].guards = []
    if guard in turns[src].guards:
        return False
    turns[src].guards.append(guard)
    return True
