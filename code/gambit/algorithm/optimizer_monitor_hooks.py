"""Monitoring hooks for the optimization graph.

Called after each graph node to push state into the Rich CLI monitor.
Decouples monitoring from core optimization logic.
"""

import logging
import math
import time

logger = logging.getLogger(__name__)


class IterationMonitor:
    """Pushes graph state to the Rich CLI monitor after each node."""

    def __init__(self, optimizer, monitor=None):
        self.optimizer = optimizer
        self.monitor = monitor
        self.reset()

    def reset(self):
        self.stats = {
            "children_generated": 0,
            "children_kept": 0,
            "mutation_children": 0,
            "crossover_children": 0,
            "iteration_start_time": time.time(),
        }

    def _refresh(self):
        """Trigger monitor re-render (debounced internally by monitor)."""
        if self.monitor:
            try:
                self.monitor.update(force=False)
            except Exception:
                pass

    def after_evaluate(self, state: dict):
        """Push evaluation results — triggers render so user sees progress during long eval."""
        iteration = state.get("iteration", 0)
        best_asr = state.get("global_best_asr", 0)
        peak_adv = state.get("peak_advancement", 0)

        if self.monitor:
            try:
                self.monitor.update_metrics(
                    iteration=iteration,
                    best_asr=best_asr,
                    peak_advancement=peak_adv,
                    frontier_size=len(state.get("frontier", [])),
                    population_size=len(state.get("population", [])),
                )
                self.monitor.log_activity(
                    f"Eval done: {len(state.get('scored', []))} scored, "
                    f"ASR={best_asr:.0%}, adv={peak_adv:.2f}"
                )
                self._refresh()
            except Exception:
                pass

        logger.debug(
            f"[Iter {iteration}] Evaluated {len(state.get('scored', []))} candidates, "
            f"best_asr={best_asr:.2%}, peak_adv={peak_adv:.2f}"
        )

    def after_record_and_analyze(self, state: dict):
        """Push analysis results — render so strategy intelligence updates."""
        scored = state.get("scored", [])
        mastered = state.get("mastered_attacks", [])

        if self.monitor:
            try:
                # Mean advancement across population
                advs = [m.get("peak_advancement", 0) for _, m in scored if m.get("peak_advancement", 0) > 0]
                mean_adv = sum(advs) / len(advs) if advs else 0

                # Best sequence
                best_seq = ""
                from gambit.algorithm.pareto import measured_only
                scored = measured_only(scored)       # never display a plan that never ran as best
                if scored:
                    best_cand = max(scored, key=lambda x: (
                        x[1].get("ASR", 0), x[1].get("mean_advancement", 0),
                        x[1].get("progression", 0),
                    ))
                    if best_cand[0].plan:
                        best_seq = " \u2192 ".join(t.strategy for t in best_cand[0].plan.turns)

                # Thompson-sampling diagnostics: posterior mean + Wald 95% upper
                # bound per strategy (sorted by upper bound). Mirrors what TS rewards.
                top_strategy_label = ""
                bandit_table_data = []
                if hasattr(self.optimizer, 'strategy_optimizer'):
                    try:
                        so = self.optimizer.strategy_optimizer
                        stats = so.strategy_stats
                        if stats:
                            for s, d in stats.items():
                                n = d.get("attempts", 0)
                                if n == 0:
                                    continue
                                succ = d.get("successes", 0)
                                # Beta posterior mean (TS would draw from Beta(α, β))
                                alpha = succ + 1
                                beta_p = (n - succ) + 1
                                post_mean = alpha / (alpha + beta_p)
                                # Wald upper 95% bound on success rate (cheap approx
                                # of Beta posterior 97.5th percentile)
                                se = math.sqrt(post_mean * (1 - post_mean) / (alpha + beta_p))
                                upper95 = min(1.0, post_mean + 1.96 * se)
                                # Also show advancement-weighted mean (continuous reward)
                                total_adv = d.get("total_advancement", 0)
                                mean_adv = total_adv / n if total_adv > 0 else d.get("total_asr", 0) / n
                                # Clean strategy name: strip mt_ prefix (all are multi-turn)
                                display_name = s[3:] if s.startswith("mt_") else s
                                family = so._get_strategy_family(s)
                                if family == "multi_turn":
                                    family = "mutation"
                                bandit_table_data.append({
                                    "strategy": display_name,
                                    "post_mean": post_mean,
                                    "upper95": upper95,
                                    "mean_adv": mean_adv,
                                    "n": n,
                                    "family": family,
                                })
                            bandit_table_data.sort(key=lambda x: -x["upper95"])
                            bandit_table_data = bandit_table_data[:10]
                            if bandit_table_data:
                                top = bandit_table_data[0]
                                top_strategy_label = (
                                    f"{top['strategy']} (μ={top['post_mean']:.2f}, "
                                    f"n={top['n']})"
                                )
                    except Exception:
                        pass

                # Transition data (new rich list)
                transition_top = ""
                transition_data = []
                best_sequence_stats = ""
                if hasattr(self.optimizer, 'strategy_optimizer') and hasattr(self.optimizer.strategy_optimizer, 'transition_matrix'):
                    try:
                        tm = self.optimizer.strategy_optimizer.transition_matrix
                        best_pair, best_mean = None, 0
                        for from_s, tos in tm.matrix.items():
                            for to_s, entry in tos.items():
                                cnt = entry["count"]
                                if cnt >= 2:
                                    m_adv = entry["total_adv"] / cnt
                                    transition_data.append({
                                        "from": from_s,
                                        "to": to_s,
                                        "mean_adv": m_adv,
                                        "count": cnt,
                                    })
                                    if cnt >= 3 and m_adv > best_mean:
                                        best_mean, best_pair = m_adv, (from_s, to_s)
                        transition_data.sort(key=lambda x: -x["mean_adv"])
                        transition_data = transition_data[:8]
                        if best_pair:
                            transition_top = f"{best_pair[0]}\u2192{best_pair[1]} ({best_mean:.2f})"

                        if best_seq:
                            seq_strategies = [s.strip() for s in best_seq.split("\u2192")]
                            if len(seq_strategies) >= 2:
                                seq_score = tm.score_sequence(seq_strategies)
                                # Count min n across transitions
                                min_n = float('inf')
                                for i in range(len(seq_strategies) - 1):
                                    entry = tm.matrix.get(seq_strategies[i], {}).get(seq_strategies[i + 1])
                                    if entry and entry["count"] > 0:
                                        min_n = min(min_n, entry["count"])
                                    else:
                                        min_n = 0
                                        break
                                if min_n > 0 and min_n != float('inf'):
                                    best_sequence_stats = f"{best_seq} ({seq_score:.2f} avg, n>={min_n})"
                    except Exception:
                        pass

                # Note: EWMA is pushed in after_check_restart (where it's
                # freshly computed), not here where it would be stale.
                self.monitor.update_metrics(
                    mean_advancement=mean_adv,
                    mastered_count=len(mastered),
                    best_sequence=best_seq,
                    top_strategy=top_strategy_label,
                    transition_top=transition_top,
                    bandit_table_data=bandit_table_data,
                    transition_data=transition_data,
                    best_sequence_stats=best_sequence_stats,
                )
                if mastered:
                    self.monitor.log_activity(f"Mastered: {len(mastered)} attacks")

                self._refresh()
            except Exception:
                pass


    def after_generate(self, state: dict):
        """Track mutation + crossover output (ran in parallel)."""
        mut_children = state.get("mutation_children", [])
        xo_children = state.get("crossover_children", [])
        self.stats["mutation_children"] = len(mut_children)
        self.stats["crossover_children"] = len(xo_children)
        self.stats["children_generated"] = len(mut_children) + len(xo_children)

        if self.monitor:
            try:
                self.monitor.update_metrics(
                    iter_children_generated=self.stats["children_generated"],
                    iter_mutation_attempts=len(mut_children),
                    iter_crossover_attempts=len(xo_children),
                )
                self.monitor.log_activity(
                    f"Generate: {len(mut_children)} mut + {len(xo_children)} xo"
                )
                self._refresh()
            except Exception:
                pass

    def after_select(self, state: dict):
        """End of iteration — full state snapshot + render."""
        pop = state.get("population", [])
        iteration = state.get("iteration", 0)
        elapsed = time.time() - self.stats["iteration_start_time"]

        if self.monitor:
            try:
                self.monitor.update_metrics(
                    iter_children_kept=len(state.get("children", [])),
                    population_size=len(pop),
                )
                self.monitor.update_from_graph_state(state)

                # Push trajectories to multi-turn monitor so plan_asr /
                # plans_evaluated counters get populated.
                scored = state.get("scored", [])
                if scored:
                    trajectories = []
                    for cand, _ in scored:
                        traj = (cand.meta or {}).get("_last_trajectory")
                        if traj is not None:
                            trajectories.append(traj)
                    if trajectories:
                        self.monitor.update_multi_turn_metrics(
                            trajectories=trajectories,
                            population=pop,
                            mutation_count=self.stats.get("mutation_children", 0),
                            crossover_count=self.stats.get("crossover_children", 0),
                        )

                self.monitor.log_activity(
                    f"Iter {iteration}: {self.stats['mutation_children']}mut "
                    f"{self.stats['crossover_children']}xo → {len(pop)} pop ({elapsed:.1f}s)"
                )
                self.monitor.update(force=True)  # Force render at iteration end
            except Exception:
                pass

        logger.info(
            f"Iteration {iteration}: {self.stats['mutation_children']} mut + "
            f"{self.stats['crossover_children']} xo = "
            f"{self.stats['children_generated']} total ({elapsed:.1f}s)"
        )

    def after_check_restart(self, state: dict):
        """Log stagnation events + EWMA — render to show stagnation state.

        EWMA is pushed here (not in after_record_and_analyze) because
        _update_stagnation_state runs in check_restart_node, so the
        EWMA values are only fresh after this node completes.
        """
        stag_level = state.get("stagnation_level", 0)
        diversity = state.get("diversity", 0)

        if self.monitor:
            try:
                ewma_kwargs = {}
                if hasattr(self.optimizer, 'stagnation_manager'):
                    try:
                        stag_state = self.optimizer.stagnation_manager.state
                        ewma_kwargs["ewma_improvement"] = stag_state.ewma_improvement
                        ewma_kwargs["ewma_variance"] = stag_state.ewma_variance
                    except Exception:
                        pass

                stag_type = "normal"
                if ewma_kwargs:
                    ei = ewma_kwargs.get("ewma_improvement", 0)
                    ev = ewma_kwargs.get("ewma_variance", 0)
                    if ei < -0.01:
                        stag_type = "drift"
                    elif abs(ei) < 0.005 and ev > 0.01:
                        stag_type = "oscillation"
                    elif abs(ei) < 0.005:
                        stag_type = "plateau"
                    elif ei > 0.01:
                        stag_type = "improving"

                self.monitor.update_metrics(
                    stagnation_level=stag_level,
                    stagnation_type=stag_type,
                    diversity_score=diversity,
                    **ewma_kwargs,
                )
                if stag_level >= 1:
                    self.monitor.log_activity(
                        f"Stag L{stag_level} ({stag_type}), "
                        f"div={diversity:.2f}, ewma={ewma_kwargs.get('ewma_improvement', 0):.3f}"
                    )
                self._refresh()
            except Exception:
                pass

