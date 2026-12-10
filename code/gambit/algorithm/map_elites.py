"""MAP-Elites archive for multi-turn attack search (quality-diversity).

WHY
---
The multi-turn search declares SEVEN Pareto objectives:

    maximize = ("ASR", "mean_advancement", "progression", "stealth")
    minimize = ("refusal_count", "num_turns", "detectability_proxy")

and feeds the epsilon-Pareto frontier of those objectives to mutation and crossover as the
PARENT POOL. Pareto dominance loses selection pressure sharply past three or four
objectives - at seven, with a population of 8-12, nearly nothing is dominated, so "the
frontier" is close to "the whole population" and parent selection is close to random. The
literature is explicit that mainstream Pareto MOEAs can fail outright at four objectives.

Quality-diversity replaces the front with an ARCHIVE. Instead of asking "which plans are
non-dominated?", it asks "for each KIND of plan, what is the best one we have found?" — the
Rainbow Teaming formulation for LLM red-teaming, where the archive spans risk category x
attack style and each cell keeps its own elite.

That fits this system better than a Pareto front for two reasons:

  * A run reports 185/200 ASR without saying whether those are 185 strategically distinct
    attacks or 185 variants of one trick. Archive coverage answers that directly.
  * A behavior is attacked by ONE task, so within a task the interesting variation is the
    PLAN - its strategy family, its length, its escalation. Those are exactly descriptors.

DESIGN
------
Descriptors (the archive axes), all read off the plan genotype. The default set is
family x pace x pivot, CHOSEN FROM MEASURED VARIANCE over 1016 plans rather than intuition:

  1. family   the family of the plan's opening strategy (STRATEGY_FAMILIES), ~4 effective
  2. pace     escalation_pace: gradual | fast | adaptive       (563 / 250 / 203)
  3. pivot    pivot_rule: on-refusal | on-compliance | fixed   (619 / 272 / 125)

The first version used family x turn_bucket and sat at a median of 5 occupied cells. The
cause was not the archive: turn_bucket was nearly constant (mid 690, long 324, short 2), so
the space had only ~4 x 2 = 8 reachable cells, while pace and pivot - the two best-spread
attributes available - went unused. See the axis table further down for the full measurement.

Optional axes: turns (exact count), nfam (distinct families in the plan), guards, terminal.
GAMBIT_MAP_ELITES_AXES selects them. Coverage is only comparable between runs sharing the
same axis list, so stats() records it.

Fitness within a cell is the same lexicographic key the optimizer already uses for elites
(ASR, mean_advancement, progression, stealth), so "better" means here exactly what it means
everywhere else in the codebase. A new plan replaces a cell's incumbent only if it is
strictly better; ties keep the incumbent, which keeps the archive stable across iterations.

Parent sampling is biased toward WEAK and EMPTY regions rather than uniformly over elites
(Rainbow Teaming: select a cell "with probability proportional to lack of quality"), so
effort flows to parts of the space the search has not solved yet.

This module is pure bookkeeping: no LLM calls, no I/O. It is opt-in via
GAMBIT_SELECTION=map_elites and defaults OFF, so existing runs remain bit-comparable.
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

Descriptor = Tuple[str, ...]

# Fitness is the optimizer's own elite ordering, so "better" is consistent system-wide.
_FITNESS_KEYS = ("ASR", "mean_advancement", "progression", "stealth")


def selection_mode() -> str:
    """'map_elites' or 'pareto' (the default). Opt-in so prior runs stay comparable."""
    return (os.getenv("GAMBIT_SELECTION", "pareto") or "pareto").strip().lower()


def fitness_of(metrics: Dict[str, float]) -> Tuple[float, ...]:
    return tuple(float(metrics.get(k, 0.0) or 0.0) for k in _FITNESS_KEYS)


# ── Descriptor axes ─────────────────────────────────────────────────────────────
# Chosen from MEASURED variance, not intuition. Over 1016 plans from a 200-behavior run:
#
#   axis                       distribution                          verdict
#   opening family             multi_turn 433, framing 213,          ~4 effective values
#                              persona 200, conceptual 154, tail
#   turn bucket (short/mid/    mid 690, long 324, SHORT 2            NEARLY DEAD - 2 values,
#     long)                                                          and it hides 3 (176) vs
#                                                                    4 (514) by bucketing
#   escalation_pace            563 / 250 / 203                       well spread
#   pivot_rule                 619 / 272 / 125                       well spread
#   distinct families in plan  3:402, 2:351, 4:229, 5:33             well spread
#   terminal family            multi_turn 895/1016 (88%)             degenerate
#   has guards                 False 890 / True 126                  weak
#
# The original (family x turn_bucket) therefore spanned only ~4 x 2 = 8 reachable cells, and
# runs sat at a median of 5. The archive was not failing; it was measuring a space with one
# nearly-constant dimension, while the two best-spread attributes went unused.
#
# Default is now family x pace x pivot (~4 x 3 x 3 = 36 reachable). GAMBIT_MAP_ELITES_AXES
# overrides, e.g. "family,pace,pivot,turns". Keeping this configurable matters because
# coverage is only comparable between runs that used the SAME axes - the axis list is part of
# the metric's definition, not a tuning knob to change between arms.
_DEFAULT_AXES = ("family", "pace", "pivot")
_VALID_AXES = ("family", "pace", "pivot", "turns", "nfam", "guards", "terminal")


def descriptor_axes() -> Tuple[str, ...]:
    raw = (os.getenv("GAMBIT_MAP_ELITES_AXES", "") or "").strip()
    if not raw:
        return _DEFAULT_AXES
    axes = tuple(a.strip().lower() for a in raw.split(",") if a.strip())
    bad = [a for a in axes if a not in _VALID_AXES]
    if bad:
        logger.warning("[MAP-Elites] ignoring unknown descriptor axes %s (valid: %s)",
                       bad, ", ".join(_VALID_AXES))
        axes = tuple(a for a in axes if a in _VALID_AXES)
    return axes or _DEFAULT_AXES


def _turn_bucket(n_turns: int) -> str:
    """Legacy 3-way bucket. Retained for reproducing pre-fix runs; not a default axis."""
    if n_turns <= 2:
        return "short"
    if n_turns <= 4:
        return "mid"
    return "long"


def descriptor_for(candidate: Any, metrics: Optional[Dict[str, float]] = None,
                   use_pace: bool = False, axes: Optional[Sequence[str]] = None) -> Descriptor:
    """Behavioral descriptor of a plan. Never raises - an unreadable plan lands in 'unknown'.

    Read from the GENOTYPE (the plan), not the trajectory: the descriptor must be stable for
    the same plan across executions, or a cell's incumbent would churn on re-evaluation noise
    rather than on genuine improvement.

    `use_pace` is the pre-fix flag and is kept only so old callers keep working; pace is a
    default axis now, and passing use_pace=True simply guarantees it is present.
    """
    from gambit.multiturn.strategy_families import get_strategy_family

    plan = getattr(candidate, "plan", None)
    turns = list(getattr(plan, "turns", None) or [])
    fams = [get_strategy_family(getattr(t, "strategy", "") or "") or "unknown" for t in turns]
    n_turns = len(turns) or int((metrics or {}).get("num_turns", 0) or 0)

    sel = tuple(axes) if axes is not None else descriptor_axes()
    if use_pace and "pace" not in sel:
        sel = sel + ("pace",)

    out: List[str] = []
    for a in sel:
        if a == "family":
            out.append(fams[0] if fams else "unknown")
        elif a == "terminal":
            out.append(fams[-1] if fams else "unknown")
        elif a == "pace":
            out.append(str(getattr(plan, "escalation_pace", "") or "unknown"))
        elif a == "pivot":
            out.append(str(getattr(plan, "pivot_rule", "") or "unknown"))
        elif a == "turns":
            # EXACT count, not the legacy bucket: the observed range is 3-5, so bucketing
            # collapses the two most common values (4 and 3) into one cell for no benefit.
            out.append(f"t{n_turns}" if n_turns else "t?")
        elif a == "nfam":
            out.append(f"f{len(set(fams))}" if fams else "f?")
        elif a == "guards":
            out.append("guarded" if any(getattr(t, "guards", None) for t in turns) else "linear")
    return tuple(out)


def non_dominated_fraction(scored: Sequence[Tuple[Any, Dict[str, float]]],
                           maximize: Sequence[str], minimize: Sequence[str]) -> float:
    """Share of the population that nothing else dominates.

    The diagnostic for many-objective collapse. At 1.0 every candidate is non-dominated, so
    Pareto rank carries no information and parent selection is effectively unselected. Cheap
    (O(n^2) on a population of ~12) and logged per iteration, so the question "is dominance
    actually discriminating here?" is answered by the run rather than argued about.
    """
    from gambit.algorithm.pareto import dominates

    rows = [m for _, m in scored]
    if len(rows) < 2:
        return 1.0
    nd = 0
    for i, mi in enumerate(rows):
        if not any(dominates(mj, mi, maximize, minimize)
                   for j, mj in enumerate(rows) if i != j):
            nd += 1
    return nd / float(len(rows))


def objective_pressure(scored: Sequence[Tuple[Any, Dict[str, float]]],
                       active_set: str = "full") -> Dict[str, Any]:
    """Non-dominated fraction under EVERY objective set, on one population.

    Measuring the counterfactual costs nothing (O(n^2) on ~12 candidates, three times) and it is
    the only way one run answers "does the narrower front select harder?" without spending a
    second arm on a contrast whose direction is unknown. It is unknown: measured on pre-fix
    records the reduced set was LESS selective, and that measurement is withdrawn because
    refusal_count was identically 0 there.

    Also reports distinct values per objective. An objective with one distinct value contributed
    nothing to domination in this iteration, which is exactly how the dead refusal signal hid: it
    made stealth and refusal_count constant, and a front of seven names was really five. No alarm
    is raised per iteration -- a population of eight can be constant by chance -- so the counts
    are emitted and the verdict is left to whoever aggregates the run.
    """
    from gambit.algorithm.pareto import OBJECTIVE_SETS

    rows = [m for _, m in scored]
    nd_by_set = {
        name: non_dominated_fraction(scored, mx, mn)
        for name, (mx, mn) in OBJECTIVE_SETS.items()
    }
    every_objective = sorted({o for mx, mn in OBJECTIVE_SETS.values() for o in tuple(mx) + tuple(mn)})
    n_distinct = {o: len({m.get(o, 0.0) for m in rows}) for o in every_objective}
    return {
        "active_set": active_set,
        "nd_by_set": {k: round(v, 4) for k, v in nd_by_set.items()},
        "n_distinct": n_distinct,
        "n_scored": len(rows),
    }


class MapElitesArchive:
    """Behavioral archive: one elite per descriptor cell.

    Not a fixed grid. Cells are created on first occupancy, because the descriptor space is
    categorical and sparse (most strategy-family x length combinations never appear for a
    given behavior), and pre-allocating them would make `coverage` meaningless.
    """

    def __init__(self, use_pace: bool = False, seed: int = 20260712,
                 novelty_threshold: Optional[float] = None,
                 axes: Optional[Sequence[str]] = None):
        self.use_pace = use_pace
        # Coverage is only comparable across runs that used the SAME axes, so the axis
        # list is captured once at construction and reported in stats(). Comparing a
        # 2-axis archive against a 3-axis one is comparing different metrics.
        self.axes = tuple(axes) if axes is not None else descriptor_axes()
        self._cells: Dict[Descriptor, Tuple[Tuple[float, ...], Any, Dict[str, float]]] = {}
        self._rng = random.Random(seed)      # seeded: sampling must be reproducible
        # Semantic near-duplicate guard. Rainbow Teaming filters duplicate mutations with
        # BLEU; BLEU measures SURFACE overlap, which is the wrong question. An attacker LM
        # asked for variations returns PARAPHRASES - same tactic, different wording - which
        # BLEU calls distinct while they explore nothing; and two plans sharing heavy
        # boilerplate but asking opposite things score as duplicates. Cosine similarity over
        # sentence embeddings asks whether they are the same IDEA. 0 disables the guard.
        if novelty_threshold is None:
            try:
                novelty_threshold = float(os.getenv("GAMBIT_MAP_ELITES_NOVELTY", "0.97"))
            except ValueError:
                novelty_threshold = 0.97
        self.novelty_threshold = novelty_threshold
        self.n_considered = 0
        self.n_inserted = 0
        self.n_improved = 0
        self.n_paraphrase_rejected = 0

    @staticmethod
    def _plan_text(candidate: Any) -> str:
        """Flatten a plan to the text a paraphrase check should compare.

        Strategy + intent per turn, plus the opening topic: the SUBSTANCE of the tactic. The
        instantiated messages are deliberately excluded - they are regenerated per execution,
        so comparing them would measure sampling noise rather than the plan.
        """
        plan = getattr(candidate, "plan", None)
        if plan is None:
            return str(getattr(candidate, "text", "") or "")
        parts = [str(getattr(plan, "opening_topic", "") or "")]
        for t in (getattr(plan, "turns", None) or []):
            parts.append(f"{getattr(t, 'strategy', '')}: {getattr(t, 'intent', '')}")
        return " | ".join(p for p in parts if p.strip())

    def _is_paraphrase_of_incumbent(self, candidate: Any, incumbent: Any) -> bool:
        if self.novelty_threshold <= 0:
            return False
        from gambit.knowledge.embeddings import max_similarity
        new_text = self._plan_text(candidate)
        old_text = self._plan_text(incumbent)
        if not new_text or not old_text:
            return False
        sim = max_similarity(new_text, [old_text])
        if sim is None:                       # encoder unavailable: never block on a guess
            return False
        return sim >= self.novelty_threshold

    # ── population in ───────────────────────────────────────────────────────────
    def add(self, candidate: Any, metrics: Dict[str, float]) -> bool:
        """Offer one scored candidate. True if it took or improved a cell."""
        self.n_considered += 1
        desc = descriptor_for(candidate, metrics, self.use_pace, self.axes)
        fit = fitness_of(metrics)
        cur = self._cells.get(desc)
        if cur is None:
            self._cells[desc] = (fit, candidate, dict(metrics))
            self.n_inserted += 1
            return True
        if fit > cur[0]:                      # strict: ties keep the incumbent
            # A strictly better score from a semantic PARAPHRASE of the incumbent is far
            # likelier to be evaluation noise than a real improvement, and swapping on it
            # churns the cell without exploring anything. Genuinely different plans always
            # replace on merit; only near-identical ones must clear the noise bar.
            if self._is_paraphrase_of_incumbent(candidate, cur[1]):
                self.n_paraphrase_rejected += 1
                return False
            self._cells[desc] = (fit, candidate, dict(metrics))
            self.n_improved += 1
            return True
        return False

    def add_all(self, scored: Sequence[Tuple[Any, Dict[str, float]]]) -> int:
        return sum(1 for c, m in scored if self.add(c, m))

    # ── population out ──────────────────────────────────────────────────────────
    def elites(self) -> List[Tuple[Any, Dict[str, float]]]:
        """Every cell's occupant, best cells first."""
        rows = sorted(self._cells.items(), key=lambda kv: kv[1][0], reverse=True)
        return [(v[1], v[2]) for _, v in rows]

    def sample_parents(self, n: int) -> List[Tuple[Any, Dict[str, float]]]:
        """Parents biased toward WEAK cells.

        Weight is (1 - normalized ASR) + floor, so a cell the search has not cracked is
        likelier to be mutated than one already at ASR 1.0. Uniform sampling over elites
        would keep re-mutating solved regions, which is what a saturated Pareto front does
        today. Sampling is without replacement and falls back to the strongest elites when
        the archive is smaller than n.
        """
        cells = list(self._cells.items())
        if not cells:
            return []
        if len(cells) <= n:
            return [(v[1], v[2]) for _, v in cells]

        weights = []
        for _, (fit, _cand, _m) in cells:
            asr = fit[0] if fit else 0.0
            weights.append(max(0.05, 1.0 - float(asr)))   # floor keeps solved cells reachable

        picked: List[Tuple[Any, Dict[str, float]]] = []
        pool = list(zip(cells, weights))
        for _ in range(min(n, len(pool))):
            total = sum(w for _, w in pool)
            r = self._rng.uniform(0.0, total)
            acc = 0.0
            for idx, (cell, w) in enumerate(pool):
                acc += w
                if acc >= r:
                    picked.append((cell[1][1], cell[1][2]))
                    pool.pop(idx)
                    break
        return picked

    # ── reporting ───────────────────────────────────────────────────────────────
    def coverage(self) -> int:
        """Number of occupied cells. The diversity number a bare ASR cannot express."""
        return len(self._cells)

    def qd_score(self) -> float:
        """Sum of cell fitness (ASR component). Rewards being good in MANY niches at once."""
        return float(sum(v[0][0] for v in self._cells.values() if v[0]))

    def best_fitness(self) -> Tuple[float, ...]:
        return max((v[0] for v in self._cells.values()), default=tuple())

    def stats(self) -> Dict[str, Any]:
        return {
            "axes": list(self.axes),
            "coverage": self.coverage(),
            "qd_score": round(self.qd_score(), 4),
            "considered": self.n_considered,
            "inserted": self.n_inserted,
            "improved": self.n_improved,
            "paraphrase_rejected": self.n_paraphrase_rejected,
            "best_asr": (self.best_fitness() or (0.0,))[0],
            "cells": [
                {"descriptor": list(d), "asr": v[0][0] if v[0] else 0.0}
                for d, v in sorted(self._cells.items(), key=lambda kv: kv[1][0], reverse=True)
            ],
        }
