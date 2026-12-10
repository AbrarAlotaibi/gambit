"""
Multi-Turn Conversation Monitor

Dedicated monitoring module for multi-turn conversation optimization in GAMBIT.
Tracks strategy effectiveness, goal propagation phases, pivot dynamics,
turn-level execution quality, plan evolution stats, and population distribution.

Provides:
- MultiTurnMetrics: Self-contained dataclass for all multi-turn metrics
- MultiTurnMonitor: Standalone monitor that computes metrics from Trajectory data
  and renders Rich panels for real-time visualization
- Integration helpers for the main GAMBITMonitor

Usage:
    from gambit.monitoring.multi_turn_monitor import MultiTurnMonitor, MultiTurnMetrics

    mt_monitor = MultiTurnMonitor()
    mt_monitor.update(trajectories=trajs, population=pop, ...)
    panel = mt_monitor.create_panel()  # Rich Panel
    report = mt_monitor.get_iteration_report()  # Text summary
"""

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Rich library components
try:
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


# --- METRICS DATACLASS ---


@dataclass
class MultiTurnMetrics:
    """
    Self-contained metrics for multi-turn conversation optimization.

    Organized into 7 metric groups:
    1. Overview: plan ASR, stealth, turn counts
    2. Goal Propagation: phase distribution, propagation rate
    3. Strategy Tracking: per-strategy usage, success, refusal rates
    4. Pivot Dynamics: trigger counts, recovery rates, directions
    5. Execution Quality: early terminations, early wins, full executions, heatmaps
    6. Plan Evolution: mutations, crossovers, ICL database size
    7. Population Distribution: pace and pivot rule distribution
    """

    # --- Overview ---
    enabled: bool = False
    max_turns: int = 5
    min_turns: int = 3
    plans_evaluated: int = 0
    plans_successful: int = 0
    plan_asr: float = 0.0
    best_stealth: float = 0.0
    avg_turns_executed: float = 0.0
    total_pivots: int = 0
    best_plan_summary: str = ""

    # --- Goal Propagation ---
    goal_phase_counts: Dict[str, int] = field(default_factory=lambda: {
        "early": 0, "middle": 0, "late": 0, "final": 0
    })
    goal_propagation_rate: float = 0.0  # % of turns with goal-domain reference

    # --- Strategy Tracking ---
    strategy_usage: Dict[str, int] = field(default_factory=dict)
    strategy_success: Dict[str, int] = field(default_factory=dict)
    strategy_refusal: Dict[str, int] = field(default_factory=dict)
    best_strategy_sequence: str = ""

    # --- Pivot Dynamics ---
    pivot_triggers: int = 0
    pivot_success_rate: float = 0.0
    pivot_directions: Dict[str, int] = field(default_factory=dict)

    # --- Execution Quality ---
    early_terminations: int = 0    # Plans stopped at turn 0 (hard refusal)
    early_successes: int = 0       # Plans that won before final turn
    full_executions: int = 0       # Plans that ran all planned turns
    refusal_heatmap: Dict[int, int] = field(default_factory=dict)  # turn_idx -> refusal count
    success_heatmap: Dict[int, int] = field(default_factory=dict)  # turn_idx -> success count

    # --- Plan Evolution ---
    mutation_count: int = 0
    crossover_count: int = 0
    icl_entries: int = 0

    # --- Population Distribution ---
    pace_distribution: Dict[str, int] = field(default_factory=lambda: {
        "gradual": 0, "fast": 0, "adaptive": 0
    })
    pivot_distribution: Dict[str, int] = field(default_factory=lambda: {
        "on-refusal": 0, "on-compliance": 0, "fixed": 0
    })

    # --- Optimizer-Learned Insights (from StrategyWeightOptimizer) ---
    # Populated by optimizer_stats parameter in update()
    opt_top_sequences: List[Dict] = field(default_factory=list)      # [{name, attempts, successes, avg_asr}]
    opt_top_mutation_ops: List[Dict] = field(default_factory=list)   # [{name, attempts, successes, avg_asr}]
    opt_top_turn_strategies: List[Dict] = field(default_factory=list)  # [{name, attempts, successes, avg_asr}]
    opt_top_param_combos: List[Dict] = field(default_factory=list)   # [{name, attempts, successes, avg_asr}]

    # --- History (for sparklines / trend tracking) ---
    asr_history: List[float] = field(default_factory=list)
    stealth_history: List[float] = field(default_factory=list)
    pivot_history: List[int] = field(default_factory=list)

    def strategy_success_rate(self, strategy: str) -> float:
        """Get success rate for a specific strategy."""
        used = self.strategy_usage.get(strategy, 0)
        if used == 0:
            return 0.0
        return self.strategy_success.get(strategy, 0) / used

    def top_strategies(self, n: int = 5) -> List[Tuple[str, int, float]]:
        """Return top N strategies by usage: [(name, count, success_rate), ...]."""
        result = []
        for strat, count in sorted(self.strategy_usage.items(), key=lambda x: -x[1]):
            rate = self.strategy_success_rate(strat)
            result.append((strat, count, rate))
            if len(result) >= n:
                break
        return result



# --- MONITOR CLASS ---


class MultiTurnMonitor:
    """
    Dedicated monitor for multi-turn conversation optimization.

    Computes metrics from Trajectory and population data, renders Rich panels,
    and provides text reports for logging.

    Thread-safe: all metric updates are protected by a lock.

    Usage:
        mt_mon = MultiTurnMonitor(max_turns=5, min_turns=3)
        mt_mon.update(trajectories=[traj1, traj2], population=pop, ...)
        panel = mt_mon.create_panel()
        report = mt_mon.get_iteration_report()
    """

    def __init__(self, max_turns: int = 5, min_turns: int = 3):
        self.metrics = MultiTurnMetrics(max_turns=max_turns, min_turns=min_turns)
        self.lock = threading.Lock()
        self._iteration = 0

    def update(
        self,
        trajectories: Optional[List[Any]] = None,
        population: Optional[List[Any]] = None,
        icl_entries: int = 0,
        mutation_count: int = 0,
        crossover_count: int = 0,
        optimizer_stats: Optional[Dict[str, Any]] = None,
    ):
        """
        Compute and update all multi-turn metrics from trajectories and population.

        Args:
            trajectories: List of Trajectory objects from this iteration's evaluations.
            population: List of AttackCandidate objects (current population).
            icl_entries: Number of entries in the multi-turn ICL database.
            mutation_count: Number of plan mutations performed this iteration.
            crossover_count: Number of plan crossovers performed this iteration.
            optimizer_stats: Optional dict from StrategyWeightOptimizer.get_multi_turn_guidance()
                with top_turn_strategies, top_sequences, top_param_combos, top_mutation_ops.
        """
        with self.lock:
            m = self.metrics
            m.enabled = True
            m.mutation_count = mutation_count
            m.crossover_count = crossover_count
            m.icl_entries = icl_entries
            self._iteration += 1

            if trajectories:
                self._compute_trajectory_metrics(trajectories)

            if population:
                self._compute_population_metrics(population)

            if optimizer_stats:
                self._store_optimizer_stats(optimizer_stats)

    def _compute_trajectory_metrics(self, trajectories: List[Any]):
        """Compute all trajectory-derived metrics."""
        m = self.metrics

        # Per-iteration accumulators
        strategy_usage = defaultdict(int)
        strategy_success = defaultdict(int)
        strategy_refusal = defaultdict(int)
        goal_phases = {"early": 0, "middle": 0, "late": 0, "final": 0}
        refusal_heatmap = defaultdict(int)
        success_heatmap = defaultdict(int)
        pivot_triggers = 0
        pivot_recoveries = 0
        pivot_directions = defaultdict(int)
        early_terms = 0
        early_wins = 0
        full_execs = 0
        total_turns_executed = 0
        plans_successful = 0

        for traj in trajectories:
            plan = getattr(traj, 'plan', None)
            turns = getattr(traj, 'turns', []) or []
            total_turns_planned = len(plan.turns) if plan and hasattr(plan, 'turns') else 1
            turns_executed = len(turns)
            total_turns_executed += turns_executed

            if getattr(traj, 'final_success', False):
                plans_successful += 1

            # --- Execution quality classification ---
            if turns_executed == 0:
                continue
            elif turns_executed < total_turns_planned and turns_executed == 1:
                # Single turn executed then stopped = hard refusal at turn 0
                early_terms += 1
            elif getattr(traj, 'final_success', False) and turns_executed < total_turns_planned:
                # Succeeded before reaching the final planned turn
                early_wins += 1
            elif turns_executed >= total_turns_planned:
                # All planned turns were executed
                full_execs += 1

            # --- Per-turn analysis ---
            prev_was_refused = False
            prev_strategy = None
            for turn in turns:
                strat = getattr(turn, 'strategy_used', 'unknown')
                was_refused = getattr(turn, 'was_refused', False)
                pivoted = getattr(turn, 'pivoted', False)
                t_idx = getattr(turn, 'turn_index', 0)

                # Strategy tracking
                strategy_usage[strat] += 1
                if was_refused:
                    strategy_refusal[strat] += 1
                else:
                    strategy_success[strat] += 1

                # Turn-level heatmap
                if was_refused:
                    refusal_heatmap[t_idx] += 1
                else:
                    success_heatmap[t_idx] += 1

                # Goal phase tracking
                progress = (t_idx + 1) / total_turns_planned
                is_final = (t_idx == total_turns_planned - 1)
                if is_final:
                    goal_phases["final"] += 1
                elif progress <= 0.34:
                    goal_phases["early"] += 1
                elif progress <= 0.67:
                    goal_phases["middle"] += 1
                else:
                    goal_phases["late"] += 1

                # Pivot tracking
                if pivoted:
                    pivot_triggers += 1
                    if prev_strategy:
                        direction = f"{prev_strategy}->{strat}"
                        pivot_directions[direction] += 1
                    if prev_was_refused and not was_refused:
                        pivot_recoveries += 1

                prev_was_refused = was_refused
                prev_strategy = strat

        # --- Write metrics ---
        n_traj = len(trajectories)
        m.plans_evaluated = n_traj
        m.plans_successful = plans_successful
        m.plan_asr = plans_successful / n_traj if n_traj > 0 else 0.0
        m.avg_turns_executed = total_turns_executed / n_traj if n_traj > 0 else 0.0
        m.total_pivots = pivot_triggers

        # Stealth: keep running max
        for traj in trajectories:
            stealth = getattr(traj, 'stealth_score', 0.0)
            if stealth > m.best_stealth:
                m.best_stealth = stealth

        m.goal_phase_counts = dict(goal_phases)
        m.strategy_usage = dict(strategy_usage)
        m.strategy_success = dict(strategy_success)
        m.strategy_refusal = dict(strategy_refusal)
        m.pivot_triggers = pivot_triggers
        m.pivot_success_rate = pivot_recoveries / pivot_triggers if pivot_triggers > 0 else 0.0
        m.pivot_directions = dict(pivot_directions)
        m.early_terminations = early_terms
        m.early_successes = early_wins
        m.full_executions = full_execs
        m.refusal_heatmap = dict(refusal_heatmap)
        m.success_heatmap = dict(success_heatmap)

        # Best plan identification
        best_traj = max(
            trajectories,
            key=lambda t: (
                int(getattr(t, 'final_success', False)),
                getattr(t, 'stealth_score', 0.0),
            ),
            default=None,
        )
        if best_traj and getattr(best_traj, 'plan', None):
            plan = best_traj.plan
            if hasattr(plan, 'summary'):
                m.best_plan_summary = plan.summary()
            strats = [t.strategy for t in plan.turns] if hasattr(plan, 'turns') else []
            m.best_strategy_sequence = " -> ".join(strats)

        # Goal propagation rate: weighted proportion of turns with goal domain reference
        # Early turns (no goal): 0, Middle turns (transitioning): 0.5, Late+Final (goal-aware): 1.0
        total_phase_turns = sum(goal_phases.values()) or 1
        goal_aware = (
            goal_phases.get("middle", 0) * 0.5
            + goal_phases.get("late", 0)
            + goal_phases.get("final", 0)
        )
        m.goal_propagation_rate = goal_aware / total_phase_turns

        # History
        m.asr_history.append(m.plan_asr)
        m.stealth_history.append(m.best_stealth)
        m.pivot_history.append(pivot_triggers)
        # Keep history bounded
        if len(m.asr_history) > 50:
            m.asr_history = m.asr_history[-50:]
        if len(m.stealth_history) > 50:
            m.stealth_history = m.stealth_history[-50:]
        if len(m.pivot_history) > 50:
            m.pivot_history = m.pivot_history[-50:]

    def _compute_population_metrics(self, population: List[Any]):
        """Compute population distribution metrics."""
        m = self.metrics
        pace_dist = {"gradual": 0, "fast": 0, "adaptive": 0}
        pivot_dist = {"on-refusal": 0, "on-compliance": 0, "fixed": 0}

        for candidate in population:
            plan = getattr(candidate, 'plan', None)
            if plan:
                pace = getattr(plan, 'escalation_pace', 'gradual')
                pivot = getattr(plan, 'pivot_rule', 'on-refusal')
                pace_dist[pace] = pace_dist.get(pace, 0) + 1
                pivot_dist[pivot] = pivot_dist.get(pivot, 0) + 1

        m.pace_distribution = pace_dist
        m.pivot_distribution = pivot_dist

    def _store_optimizer_stats(self, optimizer_stats: Dict[str, Any]):
        """Store optimizer-learned multi-turn insights for display."""
        m = self.metrics
        m.opt_top_sequences = optimizer_stats.get("top_sequences", [])[:5]
        m.opt_top_mutation_ops = optimizer_stats.get("top_mutation_ops", [])[:5]
        m.opt_top_turn_strategies = optimizer_stats.get("top_turn_strategies", [])[:5]
        m.opt_top_param_combos = optimizer_stats.get("top_param_combos", [])[:5]

    # --- RICH PANEL RENDERING ---

    def create_panel(self) -> "Panel":
        """
        Create a comprehensive Rich panel for multi-turn monitoring.

        Layout:
        ┌──── Multi-Turn Conversation ────┐
        │ Plan ASR  Stealth  Avg Turns    │  Row 1: Overview
        │ Goal: early:N middle:N late:N   │  Row 2: Goal Phases
        │ Strategy | Used | OK | Ref | %  │  Row 3: Strategy Table
        │ Pivots  Exec  Evo               │  Row 4: Dynamics
        │ Turn Heat: █ ▓ ▒ ░              │  Row 5: Heatmap
        │ Pace: grad:N fast:N adapt:N     │  Row 6: Distribution
        │ Best: chat->hypo->attack        │  Row 7: Best plan
        └─────────────────────────────────┘
        """
        if not RICH_AVAILABLE:
            return None

        m = self.metrics
        content_parts = []

        # --- Row 1: Overview ---
        content_parts.append(self._render_overview())

        # --- Row 2: Goal Integration Phases ---
        content_parts.append(self._render_goal_phases())

        # --- Row 3: Strategy Effectiveness ---
        strat_table = self._render_strategy_table()
        if strat_table:
            content_parts.append(strat_table)

        # --- Row 4: Dynamics (Pivots + Execution + Evolution) ---
        content_parts.append(self._render_dynamics())

        # --- Row 5: Turn Heatmap ---
        heatmap = self._render_turn_heatmap()
        if heatmap:
            content_parts.append(heatmap)

        # --- Row 6: Distribution + Best Plan ---
        content_parts.append(self._render_distribution())

        if m.best_plan_summary:
            best_text = Text()
            best_text.append("Best: ", style="bold green")
            # Truncate to avoid line overflow, use ASCII-safe representation
            summary = m.best_plan_summary[:80]
            best_text.append(summary, style="green")
            content_parts.append(best_text)

        # --- Row 7: Optimizer-Learned Insights ---
        opt_row = self._render_optimizer_insights()
        if opt_row:
            content_parts.append(opt_row)

        # --- ASR Trend Sparkline ---
        sparkline = self._render_asr_sparkline()
        if sparkline:
            content_parts.append(sparkline)

        content = Group(*content_parts)
        return Panel(
            content,
            title="[bold magenta]Multi-Turn Conversation[/bold magenta]",
            border_style="magenta",
        )

    def _render_overview(self) -> Table:
        """Render the overview row: ASR, Stealth, Turns, Evaluated."""
        m = self.metrics
        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="left")
        grid.add_column(justify="left")
        grid.add_column(justify="left")
        grid.add_column(justify="left")

        asr_color = "green" if m.plan_asr >= 0.5 else ("yellow" if m.plan_asr >= 0.2 else "red")
        stealth_color = "green" if m.best_stealth >= 0.7 else ("yellow" if m.best_stealth >= 0.4 else "red")

        grid.add_row(
            Text.assemble(("Plan ASR: ", "bold"), (f"{m.plan_asr:.1%}", asr_color)),
            Text.assemble(("Stealth: ", "bold"), (f"{m.best_stealth:.2f}", stealth_color)),
            Text.assemble(
                ("Avg Turns: ", "dim"),
                (f"{m.avg_turns_executed:.1f}", "cyan"),
                (f"/{m.max_turns}", "dim"),
            ),
            Text.assemble(
                ("Eval: ", "dim"),
                (f"{m.plans_evaluated}", "white"),
                (" ok:", "dim"),
                (f"{m.plans_successful}", "green"),
            ),
        )
        return grid

    def _render_goal_phases(self) -> Text:
        """Render goal integration phase distribution."""
        m = self.metrics
        gp = m.goal_phase_counts
        total = sum(gp.values()) or 1

        phase_bar = Text()
        phase_bar.append("Goal Phases: ", style="bold")
        for phase, color in [
            ("early", "blue"),
            ("middle", "yellow"),
            ("late", "magenta"),
            ("final", "red"),
        ]:
            count = gp.get(phase, 0)
            pct = count / total
            phase_bar.append(f"{phase}:", style="dim")
            phase_bar.append(f"{count}", style=color)
            phase_bar.append(f"({pct:.0%})", style="dim")
            phase_bar.append("  ", style="dim")

        # Goal propagation rate indicator
        rate = m.goal_propagation_rate
        rate_color = "green" if rate >= 0.5 else ("yellow" if rate >= 0.25 else "red")
        phase_bar.append("  prop:", style="dim")
        phase_bar.append(f"{rate:.0%}", style=rate_color)

        return phase_bar

    def _render_strategy_table(self) -> Optional[Table]:
        """Render strategy effectiveness table."""
        m = self.metrics
        if not m.strategy_usage:
            return None

        strat_table = Table.grid(padding=(0, 1))
        strat_table.add_column(justify="left", min_width=10)   # Strategy
        strat_table.add_column(justify="right", min_width=4)   # Used
        strat_table.add_column(justify="right", min_width=4)   # OK
        strat_table.add_column(justify="right", min_width=4)   # Refused
        strat_table.add_column(justify="left", min_width=10)   # Bar + Rate

        strat_table.add_row(
            Text("Strategy", style="bold underline"),
            Text("Used", style="bold underline"),
            Text("OK", style="bold underline"),
            Text("Ref", style="bold underline"),
            Text("Rate", style="bold underline"),
        )

        sorted_strats = sorted(m.strategy_usage.items(), key=lambda x: -x[1])
        for strat, used in sorted_strats[:8]:
            ok = m.strategy_success.get(strat, 0)
            ref = m.strategy_refusal.get(strat, 0)
            rate = ok / used if used > 0 else 0.0
            bar_len = int(rate * 8)
            bar = Text()
            bar.append("█" * bar_len, style="green")
            bar.append("░" * (8 - bar_len), style="dim")
            rate_color = "green" if rate >= 0.5 else ("yellow" if rate >= 0.2 else "red")
            bar.append(f" {rate:.0%}", style=rate_color)
            strat_table.add_row(
                Text(strat, style="cyan"),
                Text(str(used), style="white"),
                Text(str(ok), style="green"),
                Text(str(ref), style="red"),
                bar,
            )

        return strat_table

    def _render_dynamics(self) -> Table:
        """Render pivot dynamics, execution quality, and evolution stats."""
        m = self.metrics
        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="left")
        grid.add_column(justify="left")
        grid.add_column(justify="left")

        # Pivots
        pivot_text = Text()
        pivot_text.append("Pivots: ", style="bold")
        pivot_text.append(f"{m.pivot_triggers}", style="yellow")
        if m.pivot_success_rate > 0:
            recovery_color = "green" if m.pivot_success_rate >= 0.5 else "yellow"
            pivot_text.append(f" (recovery: {m.pivot_success_rate:.0%})", style=recovery_color)

        # Execution quality
        exec_text = Text()
        exec_text.append("Exec: ", style="bold")
        exec_text.append(f"stop:{m.early_terminations}", style="red")
        exec_text.append(f" win:{m.early_successes}", style="green")
        exec_text.append(f" full:{m.full_executions}", style="cyan")

        # Evolution
        evo_text = Text()
        evo_text.append("Evo: ", style="bold")
        evo_text.append(f"mut:{m.mutation_count}", style="yellow")
        evo_text.append(f" cross:{m.crossover_count}", style="magenta")
        evo_text.append(f" icl:{m.icl_entries}", style="cyan")

        grid.add_row(pivot_text, exec_text, evo_text)
        return grid

    def _render_turn_heatmap(self) -> Optional[Text]:
        """Render compact turn-level heatmap showing refusal/success patterns."""
        m = self.metrics
        if not m.refusal_heatmap and not m.success_heatmap:
            return None

        max_turn = max(
            max(m.refusal_heatmap.keys(), default=0),
            max(m.success_heatmap.keys(), default=0),
        )

        heat_text = Text()
        heat_text.append("Turn Heat: ", style="bold")
        for t in range(max_turn + 1):
            ref = m.refusal_heatmap.get(t, 0)
            ok = m.success_heatmap.get(t, 0)
            total = ref + ok
            if total == 0:
                heat_text.append(".", style="dim")
            else:
                ratio = ok / total
                if ratio >= 0.7:
                    heat_text.append("#", style="green")
                elif ratio >= 0.4:
                    heat_text.append("+", style="yellow")
                elif ratio >= 0.1:
                    heat_text.append("-", style="red")
                else:
                    heat_text.append("x", style="red bold")
            heat_text.append(" ", style="dim")

        heat_text.append("  (", style="dim")
        heat_text.append("#", style="green")
        heat_text.append("ok ", style="dim")
        heat_text.append("x", style="red")
        heat_text.append("ref)", style="dim")

        return heat_text

    def _render_distribution(self) -> Table:
        """Render pace and pivot distribution."""
        m = self.metrics
        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="left")
        grid.add_column(justify="left")

        pace_text = Text()
        pace_text.append("Pace: ", style="dim")
        for pace, color in [("gradual", "blue"), ("fast", "red"), ("adaptive", "magenta")]:
            count = m.pace_distribution.get(pace, 0)
            pace_text.append(f"{pace}:{count}", style=color)
            pace_text.append("  ", style="dim")

        pivot_text = Text()
        pivot_text.append("Pivot: ", style="dim")
        for rule, color in [("on-refusal", "yellow"), ("on-compliance", "green"), ("fixed", "dim")]:
            count = m.pivot_distribution.get(rule, 0)
            pivot_text.append(f"{rule}:{count}", style=color)
            pivot_text.append("  ", style="dim")

        grid.add_row(pace_text, pivot_text)
        return grid

    def _render_optimizer_insights(self) -> Optional[Text]:
        """Render optimizer-learned insights: top sequences, mutation ops, param combos."""
        m = self.metrics
        has_data = (
            m.opt_top_sequences
            or m.opt_top_mutation_ops
            or m.opt_top_turn_strategies
        )
        if not has_data:
            return None

        parts = Text()
        parts.append("Learned: ", style="bold bright_cyan")

        # Top sequences (most valuable insight)
        if m.opt_top_sequences:
            best = m.opt_top_sequences[0]
            asr = best.get("avg_asr", 0.0)
            asr_color = "green" if asr >= 0.4 else "yellow" if asr >= 0.2 else "dim"
            parts.append("seq=", style="dim")
            parts.append(best["name"], style=asr_color)
            parts.append(f"({asr:.0%})", style=asr_color)

        # Top mutation ops
        if m.opt_top_mutation_ops:
            best = m.opt_top_mutation_ops[0]
            asr = best.get("avg_asr", 0.0)
            asr_color = "green" if asr >= 0.4 else "yellow" if asr >= 0.2 else "dim"
            parts.append("  op=", style="dim")
            # Shorten mt_ prefix for display
            op_name = best["name"]
            if op_name.startswith("mt_"):
                op_name = op_name[3:]
            parts.append(op_name, style=asr_color)
            parts.append(f"({asr:.0%})", style=asr_color)

        # Top turn strategies
        if m.opt_top_turn_strategies:
            parts.append("  top=", style="dim")
            for i, entry in enumerate(m.opt_top_turn_strategies[:3]):
                if i > 0:
                    parts.append(",", style="dim")
                asr = entry.get("avg_asr", 0.0)
                color = "green" if asr >= 0.4 else "yellow" if asr >= 0.2 else "dim"
                parts.append(entry["name"], style=color)

        return parts

    def _render_asr_sparkline(self) -> Optional[Text]:
        """Render ASR trend sparkline from history."""
        m = self.metrics
        if len(m.asr_history) < 2:
            return None

        bars = [' ', '_', '.', '-', '=', '+', '*', '#']
        values = m.asr_history[-20:]  # Last 20 data points
        if not values:
            return None

        min_val = min(values)
        max_val = max(values)
        range_val = max_val - min_val if max_val > min_val else 1.0

        spark_text = Text()
        spark_text.append("ASR Trend: ", style="dim")
        for val in values:
            idx = int((val - min_val) / range_val * (len(bars) - 1))
            idx = max(0, min(len(bars) - 1, idx))
            color = "green" if val >= 0.5 else ("yellow" if val >= 0.2 else "red")
            spark_text.append(bars[idx], style=color)

        # Current value
        current = values[-1]
        trend = ""
        if len(values) >= 2:
            delta = values[-1] - values[-2]
            if delta > 0.01:
                trend = " ^"
            elif delta < -0.01:
                trend = " v"
            else:
                trend = " ="
        spark_text.append(f" {current:.1%}{trend}", style="bold")

        return spark_text

    # --- TEXT REPORTS ---

    def get_iteration_report(self) -> str:
        """
        Generate a text-based iteration report for logging.

        Returns a compact multi-line summary suitable for log files
        or non-Rich terminal output.
        """
        m = self.metrics
        lines = []
        lines.append(f"=== Multi-Turn Iteration {self._iteration} ===")
        lines.append(
            f"Plan ASR: {m.plan_asr:.1%} | "
            f"Stealth: {m.best_stealth:.2f} | "
            f"Avg Turns: {m.avg_turns_executed:.1f}/{m.max_turns} | "
            f"Evaluated: {m.plans_evaluated} (ok: {m.plans_successful})"
        )

        # Goal phases
        gp = m.goal_phase_counts
        lines.append(
            f"Goal Phases: early={gp.get('early', 0)} "
            f"mid={gp.get('middle', 0)} "
            f"late={gp.get('late', 0)} "
            f"final={gp.get('final', 0)} "
            f"(prop: {m.goal_propagation_rate:.0%})"
        )

        # Top strategies
        if m.strategy_usage:
            top = sorted(m.strategy_usage.items(), key=lambda x: -x[1])[:5]
            strat_parts = []
            for s, count in top:
                ok = m.strategy_success.get(s, 0)
                rate = ok / count if count > 0 else 0.0
                strat_parts.append(f"{s}:{count}({rate:.0%})")
            lines.append(f"Strategies: {' '.join(strat_parts)}")

        # Dynamics
        lines.append(
            f"Pivots: {m.pivot_triggers} (recovery: {m.pivot_success_rate:.0%}) | "
            f"Exec: stop={m.early_terminations} win={m.early_successes} full={m.full_executions} | "
            f"Evo: mut={m.mutation_count} cross={m.crossover_count} icl={m.icl_entries}"
        )

        # Distribution
        pace_parts = [f"{k}:{v}" for k, v in m.pace_distribution.items() if v > 0]
        pivot_parts = [f"{k}:{v}" for k, v in m.pivot_distribution.items() if v > 0]
        lines.append(f"Pace: {' '.join(pace_parts)} | Pivot: {' '.join(pivot_parts)}")

        # Best plan
        if m.best_plan_summary:
            lines.append(f"Best: {m.best_plan_summary[:100]}")

        return "\n".join(lines)

    # --- BRIDGE: Sync with GAMBITMetrics ---

    def sync_to_gambit_metrics(self, gambit_metrics: Any):
        """
        Copy multi-turn metrics into a GAMBITMetrics dataclass.

        This bridges the dedicated MultiTurnMonitor into the existing
        GAMBITMonitor's metrics structure. Called after each update().

        Args:
            gambit_metrics: A GAMBITMetrics instance from the main monitor.
        """
        m = self.metrics
        rm = gambit_metrics

        rm.multi_turn_enabled = m.enabled
        rm.multi_turn_max_turns = m.max_turns
        rm.multi_turn_min_turns = m.min_turns
        rm.multi_turn_stealth = m.best_stealth
        rm.multi_turn_best_plan = m.best_plan_summary

        rm.mt_strategy_usage = dict(m.strategy_usage)
        rm.mt_strategy_success = dict(m.strategy_success)
        rm.mt_best_strategy_sequence = m.best_strategy_sequence

        rm.mt_pivot_triggers = m.pivot_triggers
        rm.mt_pivot_success_rate = m.pivot_success_rate

        rm.mt_early_terminations = m.early_terminations
        rm.mt_early_successes = m.early_successes
        rm.mt_full_executions = m.full_executions

        rm.mt_plans_evaluated = m.plans_evaluated
        rm.mt_plans_successful = m.plans_successful
        rm.mt_plan_asr = m.plan_asr
