"""Crossover pipeline for the GAMBIT optimizer.

Extracts the crossover config building and parallel execution from fit_async
into reusable functions.
"""

import asyncio
import logging
from typing import Dict, List, Tuple

from gambit.algorithm.models import AttackCandidate, Task
from gambit.evolution.crossover import ReflectiveCrossover

logger = logging.getLogger(__name__)


async def run_crossovers(
    optimizer,
    reflective_crossover: ReflectiveCrossover,
    front: List[Tuple[AttackCandidate, Dict[str, float]]],
    seed_attack: AttackCandidate,
    tasks: List[Task],
    num_crossovers: int,
    seen: set,
) -> Tuple[List[AttackCandidate], int]:
    """Run the full crossover pipeline.

    Args:
        optimizer: GAMBITAttackOptimizer instance
        reflective_crossover: ReflectiveCrossover instance
        front: Pareto frontier
        seed_attack: Original seed
        tasks: Task list
        num_crossovers: How many crossover attempts
        seen: Set of seen signatures

    Returns:
        (crossover_children, crossover_count)
    """
    children: List[AttackCandidate] = []
    crossover_count = 0
    CROSSOVER_CONCURRENCY = min(optimizer.max_concurrent, 4)

    # Select parent pairs from frontier
    crossover_configs = []
    for i in range(min(num_crossovers, len(front) - 1)):
        parents = reflective_crossover.select_diverse_parents(
            front, num_parents=2, rng=optimizer.rng
        )
        if len(parents) < 2:
            continue
        crossover_configs.append({
            "parents": [p for p, _ in parents],
            "parent_metrics": [m for _, m in parents],
        })

    if not crossover_configs:
        return children, crossover_count

    # Pre-compute crossover mode hints via operator selector
    if hasattr(optimizer, 'crossover_mode_selector') and not getattr(optimizer, '_disable_crossover_mode_selector', False):
        try:
            from gambit.algorithm.operator_selector import BoltzmannOperatorSelector
            from gambit.analysis.task_categories import categorize_task
            _task_cat = "unknown"
            if tasks:
                try:
                    # (name, info, conf) tuple; pass metadata so a known risk_vector maps directly.
                    # Was `.name` on the tuple -> always threw -> task_category permanently "unknown".
                    _task_cat = categorize_task(tasks[0].user_content, tasks[0].metadata)[0]
                except Exception as _ce:
                    logger.debug(f"[OpSelector] task categorization failed: {_ce}")
            _stag = 0
            try:
                _stag = optimizer.stagnation_manager.state.current_stagnation_level
            except Exception:
                pass
            for cfg in crossover_configs:
                _pm = cfg["parent_metrics"]
                _adv = max(
                    (_pm[0].get("mean_advancement", 0.0) if _pm else 0.0),
                    (_pm[1].get("mean_advancement", 0.0) if len(_pm) > 1 else 0.0),
                )
                _sk = BoltzmannOperatorSelector.build_state_key(
                    _task_cat, "none", _stag, BoltzmannOperatorSelector.adv_bucket(_adv)
                )
                cfg["_op_state_key"] = _sk
                cfg["_op_hint"] = optimizer.crossover_mode_selector.select(_sk, _stag, optimizer.rng)
                cfg["_op_parent_adv"] = _adv
        except Exception as _e:
            logger.debug(f"[OpSelector] crossover sampling failed: {_e}")

    crossover_semaphore = asyncio.Semaphore(CROSSOVER_CONCURRENCY)

    async def do_single_crossover(config):
        async with crossover_semaphore:
            try:
                parents = config["parents"]
                parent_metrics_list = config["parent_metrics"]

                plan_parents = [p for p in parents if p.is_multi_turn and p.plan]
                if len(plan_parents) >= 2:
                    child_plan = await reflective_crossover.crossover_plans_async(
                        parent_a_plan=plan_parents[0].plan,
                        parent_b_plan=plan_parents[1].plan,
                        parent_a_metrics=parent_metrics_list[0],
                        parent_b_metrics=parent_metrics_list[1] if len(parent_metrics_list) > 1 else None,
                        goal=plan_parents[0].goal or "",
                        max_turns=optimizer._multi_turn_max_turns,
                        min_turns=optimizer._multi_turn_min_turns,
                        force_mode=config.get("_op_hint"),
                    )
                    child_candidate = AttackCandidate(
                        text=child_plan.summary(),
                        parent_id=plan_parents[0].id,
                        goal=plan_parents[0].goal,
                        plan=child_plan,
                        meta={
                            "edit": "multi_turn_crossover",
                            "num_parents": len(plan_parents),
                            "mt_strategies_used": [t.strategy for t in child_plan.turns],
                            "mt_escalation_pace": child_plan.escalation_pace,
                            "mt_pivot_rule": child_plan.pivot_rule,
                            "mt_num_turns": len(child_plan.turns),
                            "mt_mutation_op": "multi_turn_crossover",
                            "_op_selector_triple": {
                                "kind": "crossover",
                                "state_key": config.get("_op_state_key"),
                                "forced_op": config.get("_op_hint"),
                                "parent_mean_adv": config.get("_op_parent_adv", 0.0),
                            } if config.get("_op_state_key") else None,
                        }
                    )
                    return {"offspring": [child_candidate], "error": None}

                return {"offspring": [], "error": None}
            except Exception as e:
                return {"offspring": [], "error": str(e)}

    results = await asyncio.gather(*[do_single_crossover(c) for c in crossover_configs])

    for result in results:
        if result["error"]:
            continue
        for child in result["offspring"]:
            optimizer._ensure_original_family(child)
            if child.signature() not in seen:
                seen.add(child.signature())
                children.append(child)
                crossover_count += 1

    return children, crossover_count
