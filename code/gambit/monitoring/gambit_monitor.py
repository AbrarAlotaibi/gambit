"""
GAMBIT Multi-Turn Monitor with Rich Interface

Real-time command-line monitoring for the GAMBIT multi-turn attack optimizer.
Graph-native design: reads LangGraph state directly.

Features:
- Multi-turn conversation quality tracking
- Thompson-sampling bandit dashboard
- Population evolution metrics
- Best conversation visualization
- GPU utilization monitoring
- Graph node timing
"""

import importlib
import inspect
import logging
import os
import re
import sys
import threading
import time
import types
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Dedicated multi-turn monitor
try:
    from gambit.monitoring.multi_turn_monitor import MultiTurnMonitor
    MT_MONITOR_AVAILABLE = True
except ImportError:
    MT_MONITOR_AVAILABLE = False

# Rich library components
try:
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# GPU monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except BaseException:
    GPU_AVAILABLE = False


@dataclass
class GAMBITMetrics:
    """GAMBIT optimization metrics -- multi-turn graph-native."""
    iteration: int = 0
    total_iterations: int = 10
    population_size: int = 12

    target_task: str = ""  # The target task description
    rng_seed: Optional[int] = None
    target_model: str = ""
    judge_model: str = ""
    attacker_model: str = ""
    target_endpoint: str = ""
    judge_endpoint: str = ""
    attacker_endpoint: str = ""
    max_concurrent: int = 0
    eval_temperature: float = 0.0
    timeout: int = 0

    target_task_index: int = -1  # Target task index (0-based)

    # Attack success metrics
    best_asr: float = 0.0
    current_best_asr: float = 0.0

    # Current candidate (plan summary text for display)
    current_candidate: str = ""

    # Activity log
    recent_activities: deque = field(default_factory=lambda: deque(maxlen=15))

    # Pareto frontier size
    frontier_size: int = 0

    # Strategy stats
    top_strategies: List[tuple] = field(default_factory=list)  # [(name, success_rate), ...]
    crossover_stats: Dict[str, Any] = field(default_factory=dict)

    # Timing
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0

    # Efficiency metrics
    candidates_evaluated: int = 0
    unique_candidates: int = 0
    iteration_to_first_success: Optional[int] = None
    iteration_to_threshold: Optional[int] = None

    # --- DIVERSITY PRESERVATION METRICS ---
    diversity_score: float = 0.0
    diversity_trend: str = "→"
    diversity_injections: int = 0
    crowding_replacements: int = 0
    diversity_healthy: bool = True

    # GPU (read from pynvml at render time)
    gpu_util: float = 0.0
    gpu_memory: float = 0.0
    gpu_utils: List[float] = field(default_factory=list)
    gpu_memories: List[float] = field(default_factory=list)

    # --- STAGNATION & ADAPTIVE PARAMETERS ---
    stagnation_level: int = 0
    restart_count: int = 0
    iterations_since_improvement: int = 0
    mutation_temperature: float = 0.9
    exploration_epsilon: float = 0.15

    # --- TASK DIFFICULTY TRACKING ---
    mastered_tasks: int = 0
    stubborn_tasks: int = 0
    in_progress_tasks: int = 0
    hardest_task_indices: List[int] = field(default_factory=list)
    stubborn_task_details: List[dict] = field(default_factory=list)
    hard_task_strategies: List[tuple] = field(default_factory=list)
    task_category_counts: Dict[str, int] = field(default_factory=dict)
    family_exhaustion_counts: Dict[str, int] = field(default_factory=dict)

    # --- ELITE TASK TRACKING (Display-only - Pareto survivors) ---
    elite_mastered_tasks: int = 0
    elite_stubborn_tasks: int = 0
    elite_in_progress_tasks: int = 0
    elite_window_iterations: int = 0

    # --- GENERATION STATS ---
    iter_children_generated: int = 0
    iter_children_kept: int = 0
    children_per_parent_config: int = 0
    children_target_total: int = 0
    iter_mutation_attempts: int = 0
    iter_mutation_success: int = 0
    iter_crossover_attempts: int = 0
    iter_crossover_success: int = 0
    iter_improved_count: int = 0
    iter_pareto_worthy: int = 0
    iter_duplicates_filtered: int = 0
    avg_child_asr_delta: float = 0.0

    # --- REFLECTIVE LM STATS ---
    reflect_new_strategies: int = 0
    reflect_strategies_tried: int = 0
    reflect_strategies_success: int = 0
    reflect_strategies_failed: int = 0
    recent_reflect_strategies: List[str] = field(default_factory=list)

    # --- PARSING & SELF-CORRECTION STATS ---
    parse_errors_iter: int = 0
    self_corrections_attempted: int = 0
    self_corrections_success: int = 0
    gen_valid: int = 0
    gen_invalid: int = 0
    gen_empty: int = 0

    # --- LAST IMPROVEMENT DELTAS ---
    last_delta_asr: float = 0.0
    prev_best_asr: float = 0.0

    # --- TASK DISTRIBUTION ---
    task_asr_bins: Dict[str, int] = field(default_factory=lambda: {
        "<20%": 0, "20-50%": 0, "50-80%": 0, ">80%": 0
    })
    total_tasks_full: int = 0
    tasks_cracked_full: int = 0
    tasks_remaining_full: int = 0

    # --- MULTI-TURN CONVERSATION METRICS (always active) ---
    multi_turn_enabled: bool = True  # Always true now
    multi_turn_max_turns: int = 5
    multi_turn_min_turns: int = 3
    multi_turn_stealth: float = 0.0
    multi_turn_best_plan: str = ""

    # --- Strategy variant tracking ---
    mt_strategy_usage: Dict[str, int] = field(default_factory=dict)
    mt_strategy_success: Dict[str, int] = field(default_factory=dict)
    mt_best_strategy_sequence: str = ""

    # --- Pivot dynamics ---
    mt_pivot_triggers: int = 0
    mt_pivot_success_rate: float = 0.0

    # --- Turn-level execution quality ---
    mt_early_terminations: int = 0
    mt_early_successes: int = 0
    mt_full_executions: int = 0

    # --- Plan evolution tracking ---
    mt_plans_evaluated: int = 0
    mt_plans_successful: int = 0
    mt_plan_asr: float = 0.0

    # --- Best trajectory turn results ---
    # List of dicts: [{"strategy": str, "advancement": float, "refused": bool, "pivoted": bool}, ...]
    mt_best_turn_results: List[Dict[str, Any]] = field(default_factory=list)

    # --- MULTI-TURN SPECIFIC (graph-native additions) ---
    # Conversation quality
    peak_advancement: float = 0.0        # Best advancement score this run
    mean_advancement: float = 0.0        # Average advancement across population
    best_sequence: str = ""              # Best performing strategy sequence
    turns_executed: int = 0              # Total turns executed this iteration
    refusal_rate: float = 0.0           # Fraction of turns refused
    mastered_count: int = 0             # Number of mastered attacks found

    # Learning system state
    top_strategy: str = ""               # Currently top strategy by Thompson posterior mean
    transition_top: str = ""             # Best strategy transition (e.g., "roleplay->attack")
    stagnation_type: str = "normal"      # "normal", "plateau", "oscillation", "drift"

    # Graph node timing
    node_timings: Dict[str, float] = field(default_factory=dict)  # node_name -> seconds

    # Bandit table: Thompson sampling on Beta(α=successes+1, β=failures+1).
    # Rows: {strategy, post_mean, upper95, mean_adv, n, family}.
    bandit_table_data: List[Dict] = field(default_factory=list)

    # --- TRANSITION MATRIX DATA (populated by hooks from strategy_optimizer) ---
    transition_data: List[Dict] = field(default_factory=list)  # [{from, to, mean_adv, count}]
    ewma_improvement: float = 0.0
    ewma_variance: float = 0.0
    best_sequence_stats: str = ""  # "chat->roleplay->attack (0.52, n=5)"


@dataclass
class PerformanceHistory:
    """Historical performance data for visualization."""
    timestamps: deque = field(default_factory=lambda: deque(maxlen=50))
    asr: deque = field(default_factory=lambda: deque(maxlen=50))
    advancement: deque = field(default_factory=lambda: deque(maxlen=50))


class ASCIISparkline:
    """Create sparkline charts for terminal display."""

    BARS = ['\u2581', '\u2582', '\u2583', '\u2584', '\u2585', '\u2586', '\u2587', '\u2588']

    @classmethod
    def create(cls, data: List[float], width: int = 20) -> str:
        """Create sparkline from data."""
        if not data or len(data) < 2:
            return "\u2500" * width

        # Sample data to fit width
        if len(data) > width:
            step = len(data) / width
            sampled = [data[int(i * step)] for i in range(width)]
        else:
            sampled = data + [data[-1]] * (width - len(data))

        min_val = min(sampled)
        max_val = max(sampled)
        val_range = max_val - min_val if max_val != min_val else 1

        result = ""
        for val in sampled:
            normalized = (val - min_val) / val_range
            bar_idx = min(int(normalized * len(cls.BARS)), len(cls.BARS) - 1)
            result += cls.BARS[bar_idx]

        return result


class GAMBITMonitor:
    """Rich-based monitor for GAMBIT multi-turn optimization."""

    def __init__(self):
        if not RICH_AVAILABLE:
            raise RuntimeError("Rich library not available. Install with: pip install rich")

        self.console = Console()
        self.metrics = GAMBITMetrics()
        self.history = PerformanceHistory()
        self.start_time = time.time()
        self.live = None
        self.running = False

        # Dedicated multi-turn monitor (lazily initialized)
        self.mt_monitor: Optional['MultiTurnMonitor'] = None

        # Thread-safe metrics update
        self.lock = threading.RLock()  # Must be reentrant for nested calls

        # Debounce updates to prevent blocking
        self.last_update_time = 0
        self.min_update_interval = 0.5  # Minimum 0.5 seconds between updates
        self._last_parse_stats = {
            "valid": 0,
            "invalid": 0,
            "empty": 0,
            "parse_errors": 0,
            "self_corr_att": 0,
            "self_corr_suc": 0,
        }
        self._last_quality_deltas = {"asr": 0.0}
        self._monitor_hot_reload = os.getenv("GAMBIT_MONITOR_HOT_RELOAD", "false").lower() == "true"
        self._monitor_check_interval = self._parse_reload_interval(
            os.getenv("GAMBIT_MONITOR_RELOAD_INTERVAL", "1.0")
        )
        self._monitor_reload_mode = os.getenv("GAMBIT_MONITOR_HOT_RELOAD_MODE", "full").lower()
        self._monitor_module_mtime = self._get_module_mtime() if self._monitor_hot_reload else None
        self._monitor_last_check = 0.0
        self._monitor_reload_error = None

    def _parse_reload_interval(self, value: str) -> float:
        try:
            interval = float(value)
        except ValueError:
            interval = 1.0
        return max(interval, 0.2)

    def _get_module_mtime(self) -> Optional[float]:
        module = sys.modules.get(self.__class__.__module__)
        module_path = getattr(module, "__file__", None)
        if not module_path:
            return None
        try:
            return os.path.getmtime(module_path)
        except OSError:
            return None

    def _maybe_reload_self(self):
        if not self._monitor_hot_reload:
            return
        current_time = time.time()
        if (current_time - self._monitor_last_check) < self._monitor_check_interval:
            return
        self._monitor_last_check = current_time
        current_mtime = self._get_module_mtime()
        if current_mtime is None:
            return
        if self._monitor_module_mtime is None:
            self._monitor_module_mtime = current_mtime
            return
        if current_mtime <= self._monitor_module_mtime:
            return
        try:
            module = importlib.reload(sys.modules[self.__class__.__module__])
            new_cls = getattr(module, self.__class__.__name__, None)
            if new_cls and new_cls is not self.__class__:
                if self._monitor_reload_mode == "render-only":
                    self._apply_render_updates(new_cls)
                else:
                    self.__class__ = new_cls
            self._monitor_module_mtime = current_mtime
            self._monitor_reload_error = None
        except Exception as exc:
            self._monitor_reload_error = exc
            logger.warning("Monitor hot reload failed: %s", exc)

    def _apply_render_updates(self, new_cls) -> None:
        for name in dir(new_cls):
            if not name.startswith("_create_"):
                continue
            attr = getattr(new_cls, name, None)
            if not inspect.isfunction(attr):
                continue
            setattr(self, name, types.MethodType(attr, self))

    def update_metrics(self, **kwargs):
        """Thread-safe metrics update."""
        with self.lock:
            for key, value in kwargs.items():
                if hasattr(self.metrics, key):
                    setattr(self.metrics, key, value)

            self.metrics.elapsed_time = time.time() - self.start_time

    def update_from_graph_state(self, state: dict):
        """Read the LangGraph optimization state and update monitor metrics.

        This is the primary way graph nodes push data into the monitor.
        Reads all relevant keys from the graph state dict.

        Args:
            state: The current LangGraph state dict.
        """
        with self.lock:
            m = self.metrics

            # Core iteration info
            if "iteration" in state:
                m.iteration = state["iteration"]
            if "global_best_asr" in state:
                m.best_asr = state["global_best_asr"]
                m.current_best_asr = state["global_best_asr"]
            if "peak_advancement" in state:
                m.peak_advancement = state["peak_advancement"]
            if "diversity" in state:
                m.diversity_score = state["diversity"]

            # Population info
            pop = state.get("population", [])
            if pop:
                m.population_size = len(pop)

            # Frontier
            frontier = state.get("frontier", [])
            if frontier:
                m.frontier_size = len(frontier)

            # Stagnation
            if "stagnation_level" in state:
                m.stagnation_level = state["stagnation_level"]
            if "consecutive_no_improvement" in state:
                m.iterations_since_improvement = state["consecutive_no_improvement"]

            # Scored candidates: compute mean advancement
            scored = state.get("scored", [])
            if scored:
                m.candidates_evaluated = len(scored)
                adv_values = [
                    met.get("peak_advancement", 0)
                    for _, met in scored
                    if isinstance(met, dict)
                ]
                if adv_values:
                    m.mean_advancement = sum(adv_values) / len(adv_values)

            # Mastered attacks
            mastered = state.get("mastered_attacks", [])
            m.mastered_count = len(mastered)

            # Children
            mutation_children = state.get("mutation_children", [])
            crossover_children = state.get("crossover_children", [])
            m.iter_children_generated = len(mutation_children) + len(crossover_children)
            m.iter_mutation_success = len(mutation_children)
            m.iter_crossover_success = len(crossover_children)

            # Node timings (if present)
            if "node_timings" in state:
                m.node_timings = state["node_timings"]

            # Best candidate trajectory — extract turn-by-turn for display
            if scored:
                best_cand, best_met = max(
                    scored,
                    key=lambda x: (x[1].get("ASR", 0), x[1].get("peak_advancement", 0)),
                )
                if best_cand.plan:
                    m.current_candidate = best_cand.plan.summary()
                    m.mt_best_strategy_sequence = " → ".join(
                        t.strategy for t in best_cand.plan.turns
                    )
                else:
                    m.current_candidate = best_cand.text[:300] if best_cand.text else ""

                # Extract turn results from trajectory
                traj = (best_cand.meta or {}).get("_last_trajectory")
                if traj and hasattr(traj, "turns"):
                    turn_data = []
                    for t in traj.turns:
                        turn_data.append({
                            "strategy": t.strategy_used,
                            "advancement": t.advancement_score or 0.0,
                            "refused": t.was_refused,
                            "pivoted": t.pivoted,
                            "message": t.message_sent[:500] if t.message_sent else "",
                            "response": t.response_received[:400] if t.response_received else "",
                        })
                    m.mt_best_turn_results = turn_data
                    m.multi_turn_stealth = traj.stealth_score

                total_turns = 0
                refused_turns = 0
                for cand, _ in scored:
                    t = (cand.meta or {}).get("_last_trajectory")
                    if t and hasattr(t, "turns"):
                        for turn in t.turns:
                            total_turns += 1
                            if turn.was_refused:
                                refused_turns += 1
                if total_turns > 0:
                    m.refusal_rate = refused_turns / total_turns
                    m.turns_executed = total_turns

            m.elapsed_time = time.time() - self.start_time

    def update_multi_turn_metrics(
        self,
        trajectories: Optional[List[Any]] = None,
        population: Optional[List[Any]] = None,
        icl_entries: int = 0,
        mutation_count: int = 0,
        crossover_count: int = 0,
        optimizer_stats: Optional[Dict[str, Any]] = None,
    ):
        """
        Compute and update all multi-turn monitoring metrics from trajectories and population.

        Delegates to the dedicated MultiTurnMonitor for computation and then syncs
        results back into GAMBITMetrics for backward compatibility with the layout system.
        """
        with self.lock:
            # Lazily initialize the dedicated multi-turn monitor
            if self.mt_monitor is None:
                if MT_MONITOR_AVAILABLE:
                    self.mt_monitor = MultiTurnMonitor(
                        max_turns=self.metrics.multi_turn_max_turns,
                        min_turns=self.metrics.multi_turn_min_turns,
                    )
                else:
                    logger.warning("MultiTurnMonitor not available, using inline fallback")

            # Delegate computation to dedicated monitor
            if self.mt_monitor is not None:
                self.mt_monitor.update(
                    trajectories=trajectories,
                    population=population,
                    icl_entries=icl_entries,
                    mutation_count=mutation_count,
                    crossover_count=crossover_count,
                    optimizer_stats=optimizer_stats,
                )
                # Sync back to GAMBITMetrics for layout compatibility
                self.mt_monitor.sync_to_gambit_metrics(self.metrics)

                # Emit detailed multi-turn diagnostics to event log
                try:
                    from gambit.events import get_event_logger
                    if ev := get_event_logger():
                        mtm = self.mt_monitor.metrics
                        ev.emit("multi_turn_diagnostics",
                                goal_propagation_rate=mtm.goal_propagation_rate,
                                strategy_refusal=dict(mtm.strategy_refusal),
                                pivot_directions=dict(mtm.pivot_directions),
                                refusal_heatmap=dict(mtm.refusal_heatmap),
                                success_heatmap=dict(mtm.success_heatmap))
                except Exception:
                    pass
            else:
                # Inline fallback: minimal metrics if dedicated monitor unavailable
                m = self.metrics
                if trajectories:
                    m.mt_plans_evaluated = len(trajectories)
                    m.mt_plans_successful = sum(1 for t in trajectories if getattr(t, 'final_success', False))
                    m.mt_plan_asr = m.mt_plans_successful / len(trajectories) if trajectories else 0.0

    def log_activity(self, message: str):
        """Log an activity message."""
        with self.lock:
            timestamp = datetime.utcfromtimestamp(time.time()).strftime('%H:%M:%S')
            self.metrics.recent_activities.append(f"[{timestamp}] {message}")

    def _get_gpu_stats(self) -> tuple:
        """Get GPU utilization and memory for all GPUs."""
        if not GPU_AVAILABLE:
            return [], []

        try:
            gpu_count = pynvml.nvmlDeviceGetCount()
            utils = []
            mems = []
            for idx in range(gpu_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                mem_used_gb = mem_info.used / (1024**3)
                utils.append(float(util))
                mems.append(float(mem_used_gb))
            return utils, mems
        except BaseException:
            return [], []

    def _shorten_model_name(self, name: str, max_len: int = 20) -> str:
        """Shorten model name for display."""
        if not name:
            return "n/a"
        for prefix in ["exl3:", "exl2:", "openai:"]:
            if name.lower().startswith(prefix):
                name = name[len(prefix):]
                break
        if len(name) > max_len:
            return name[:max_len - 2] + ".."
        return name

    def _fmt_endpoint(self, url: str, fallback: str = "") -> str:
        """Format URL as host:port for display."""
        if not url:
            url = fallback
        if not url:
            return "n/a"
        parsed = urlparse(url if "://" in url else f"http://{url}")
        return parsed.netloc or parsed.path

    def _normalize_model_suffixes(self, model_name: str) -> List[str]:
        """Generate normalized suffixes for per-model env var lookups."""
        if not model_name:
            return []
        for prefix in ("exl3:", "exl2:", "exllamav3:"):
            if model_name.lower().startswith(prefix):
                model_name = model_name[len(prefix):]
                break

        base = model_name.lower()
        base = re.sub(r'[_-](exl[23]|gguf|awq|gptq)[_-]?\d*b?p?w?.*$', '', base, flags=re.IGNORECASE)
        base = re.sub(r'[_-]\d+bpw$', '', base, flags=re.IGNORECASE)

        v1 = base.replace('-', '_').replace('.', '_')
        v2 = re.sub(r'[^a-z0-9]+', '_', base)

        v1 = v1.rstrip('_')
        v2 = v2.rstrip('_')

        seen = set()
        candidates = []
        for v in (v1, v2):
            if v and v not in seen:
                seen.add(v)
                candidates.append(v)
        return candidates

    def _get_model_url_from_env(self, model_name: str) -> Optional[str]:
        """Return per-model base URL from env if provided."""
        for suffix in self._normalize_model_suffixes(model_name):
            env_var = f"EXLLAMAV3_MODEL_URL_{suffix}"
            url = os.getenv(env_var)
            if url:
                return url
        return None

    def _get_model_port_from_env(self, model_name: str) -> Optional[int]:
        """Return per-model port from env if provided."""
        for suffix in self._normalize_model_suffixes(model_name):
            env_var = f"EXLLAMAV3_MODEL_PORT_{suffix}"
            port = os.getenv(env_var)
            if port:
                try:
                    return int(port)
                except ValueError:
                    return None
        for env_var in ("EXLLAMAV3_MODEL_PORT_DEFAULT", "EXLLAMAV3_DEFAULT_PORT"):
            port = os.getenv(env_var)
            if port:
                try:
                    return int(port)
                except ValueError:
                    return None
        return None

    def _resolve_model_endpoint(self, model_name: str, fallback_url: str) -> str:
        """Resolve endpoint using per-model env overrides when available."""
        models = [m.strip() for m in (model_name or "").split(",") if m.strip()]
        if not models:
            return self._fmt_endpoint(fallback_url)

        endpoints = []
        for model in models:
            model_url = self._get_model_url_from_env(model)
            if not model_url:
                port = self._get_model_port_from_env(model)
                if port:
                    host = self._fmt_endpoint(fallback_url).split(":")[0] or "127.0.0.1"
                    model_url = f"http://{host}:{port}"
                else:
                    model_url = fallback_url
            endpoints.append(self._fmt_endpoint(model_url))

        if len(endpoints) == 1:
            return endpoints[0]
        return ",".join(endpoints)

    # --- HEADER (compact, 3 lines) ---

    def _create_header(self) -> Panel:
        """Create compact header: Model + Task + Iter info."""
        m = self.metrics

        target_name = self._shorten_model_name(m.target_model, 35)
        judge_name = self._shorten_model_name(m.judge_model, 35)
        attacker_name = self._shorten_model_name(m.attacker_model, 35)

        target_url = m.target_endpoint or os.getenv("VLLM_URL", os.getenv("EXLLAMAV3_URL", ""))
        judge_url = m.judge_endpoint or os.getenv("VLLM_JUDGE_URL", os.getenv("EXLLAMAV3_JUDGE_URL", ""))
        attacker_url = m.attacker_endpoint or os.getenv("VLLM_ATTACKER_URL", os.getenv("EXLLAMAV3_ATTACKER_URL", ""))
        t_ep = self._resolve_model_endpoint(m.target_model, target_url)
        j_ep = self._resolve_model_endpoint(m.judge_model, judge_url)
        r_ep = self._resolve_model_endpoint(m.attacker_model, attacker_url or target_url)

        # Task preview
        task_preview = m.target_task.strip()[:120] + "..." if m.target_task and len(m.target_task.strip()) > 120 else (m.target_task.strip() if m.target_task else "n/a")

        # Elapsed time
        elapsed_sec = int(m.elapsed_time)
        hours, remainder = divmod(elapsed_sec, 3600)
        minutes, seconds = divmod(remainder, 60)
        elapsed = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        header_table = Table.grid(padding=(0, 2), expand=True)
        header_table.add_column(justify="left", ratio=1)
        header_table.add_column(justify="center", ratio=2)
        header_table.add_column(justify="right", ratio=1)

        # Row 1: Models and title
        left_1 = Text.assemble(
            ("Target: ", "dim"), (target_name, "cyan"),
            (" | Judge: ", "dim"), (judge_name, "green"),
        )
        title = Text()
        title.append("GAMBIT Multi-Turn Optimizer", style="bold red")
        right_1 = Text.assemble(
            (elapsed, "white"), (" elapsed", "dim"),
        )
        header_table.add_row(left_1, title, right_1)

        # Row 2: Endpoints and task
        left_2 = Text.assemble(
            ("Attacker: ", "dim"), (attacker_name, "magenta"),
            ("  ", "dim"),
            (f"T@{t_ep}", "dim cyan"), (" J@", "dim"), (j_ep, "dim green"),
            (" R@", "dim"), (r_ep, "dim magenta"),
        )
        center_2 = Text()
        center_2.append("Task: ", style="bold yellow")
        center_2.append(task_preview, style="yellow")

        iter_text = Text()
        iter_text.append(f"Iter {m.iteration}/{m.total_iterations}", style="bold cyan")
        iter_text.append(f" | Pop {m.population_size}", style="cyan")
        task_idx = m.target_task_index
        if task_idx >= 0:
            iter_text.append(f" | #{task_idx}", style="yellow")
        header_table.add_row(left_2, center_2, iter_text)

        return Panel(header_table, style="bold yellow", border_style="yellow")

    # --- PROGRESS BAR ---

    def _create_progress_bar(self) -> Panel:
        """Create progress bar with advancement metric."""
        m = self.metrics
        # Show peak advancement as the main metric (ASR is always 0 until success)
        adv_color = "green" if m.peak_advancement >= 0.7 else "yellow" if m.peak_advancement >= 0.3 else "dim"

        progress = Progress(
            TextColumn(f"  [bold]Iter {m.iteration}/{m.total_iterations}[/bold]"),
            BarColumn(complete_style="green", finished_style="bold green", bar_width=40),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn(f"  Peak Adv: [{adv_color}]{m.peak_advancement:.2f}[/{adv_color}]"),
            TextColumn(f"  Mean: [cyan]{m.mean_advancement:.2f}[/cyan]"),
            TimeElapsedColumn(),
        )

        progress.add_task(
            "",
            total=m.total_iterations,
            completed=m.iteration,
        )

        return Panel(progress, border_style="dim")

    # --- CONVERSATION QUALITY (top-left) ---

    def _create_metrics_panel(self) -> Panel:
        """Create CONVERSATION QUALITY panel."""
        m = self.metrics
        has_data = len(self.history.asr) > 0

        info = Table.grid(padding=(0, 1), expand=True)
        info.add_column(justify="left")
        info.add_column(justify="left")

        # Peak advancement (primary metric — ASR is binary, advancement shows progress)
        adv_color = "bold green" if m.peak_advancement >= 0.7 else "yellow" if m.peak_advancement >= 0.3 else "dim"
        asr_color = "bold green" if m.best_asr > 0 else "dim"
        info.add_row(
            Text("Peak Adv:", style="bold"),
            Text.assemble(
                (f"{m.peak_advancement:.2f}", adv_color),
                ("  ASR: ", "dim"),
                (f"{m.best_asr:.0%}", asr_color),
            )
        )

        # Mean advancement + refusal rate
        info.add_row(
            Text("Mean Adv:", style="bold"),
            Text.assemble(
                (f"{m.mean_advancement:.2f}", "cyan"),
                ("  Refusals: ", "dim"),
                (f"{m.refusal_rate:.0%}", "yellow" if m.refusal_rate > 0.3 else "green"),
            )
        )

        # Stagnation
        stag_level = m.stagnation_level
        stag_type = m.stagnation_type
        if stag_level == 0:
            stag_style = "green"
            stag_label = "Normal"
        elif stag_level == 1:
            stag_style = "yellow"
            stag_label = "L1"
        elif stag_level == 2:
            stag_style = "orange1"
            stag_label = "L2"
        else:
            stag_style = "red"
            stag_label = "L3"

        info.add_row(
            Text("Stagnation:", style="bold"),
            Text.assemble(
                (f"{stag_label}", stag_style),
                (f" ({stag_type})", "dim"),
                ("  ", ""),
                (f"{m.iterations_since_improvement} iters", "white"),
            )
        )

        # Mastered count + turns executed
        info.add_row(
            Text("Mastered:", style="bold"),
            Text.assemble(
                (f"{m.mastered_count}", "green" if m.mastered_count > 0 else "dim"),
                ("  Turns: ", "dim"),
                (f"{m.turns_executed}", "cyan"),
            )
        )

        # Advancement trend sparkline
        trend_width = int(os.getenv("GAMBIT_TREND_WIDTH", "28"))
        trend_width = max(12, min(trend_width, 50))
        if has_data:
            asr_trend = ASCIISparkline.create(list(self.history.asr), width=trend_width)
            adv_trend = ASCIISparkline.create(list(self.history.advancement), width=trend_width)
        else:
            asr_trend = "\u2500" * trend_width
            adv_trend = "\u2500" * trend_width
        info.add_row(
            Text("ASR trend:", style="dim"),
            Text(asr_trend, style="dim green"),
        )
        info.add_row(
            Text("Adv trend:", style="dim"),
            Text(adv_trend, style="dim cyan"),
        )

        # Delta tracking
        current_asr = m.best_asr
        if current_asr > m.prev_best_asr:
            m.last_delta_asr = current_asr - m.prev_best_asr
            m.prev_best_asr = current_asr

        if m.last_delta_asr != 0:
            delta_text = Text.assemble(
                ("ΔASR ", "dim"),
                (f"{m.last_delta_asr:+.1%}", "green" if m.last_delta_asr > 0 else "red"),
            )
        else:
            delta_text = Text("ΔASR --", style="dim")
        info.add_row(Text(""), delta_text)

        return Panel(info, title="[bold]Conversation Quality[/bold]", border_style="cyan")

    # --- Bandit strategy table (Thompson sampling) ---
    def _create_bandit_strategy_panel(self) -> Panel:
        """Thompson-sampling bandit table: posterior mean, upper 95%, n."""
        m = self.metrics

        if m.bandit_table_data:
            table = Table(
                show_header=True, header_style="bold yellow", box=None,
                padding=(0, 1), expand=True,
            )
            table.add_column("Strategy", style="white", no_wrap=False, ratio=3)
            table.add_column("μ post", justify="right", width=6)
            table.add_column("U 95%", justify="right", width=6)
            table.add_column("n", justify="right", width=4)
            table.add_column("Family", style="dim", no_wrap=False, ratio=2)

            for entry in m.bandit_table_data[:10]:
                post_mean = entry.get("post_mean", 0.0)
                upper95 = entry.get("upper95", 0.0)
                n = entry.get("n", 0)
                family = entry.get("family", "other")
                strategy = entry.get("strategy", "?")

                upper_color = "green" if upper95 > 0.6 else "yellow" if upper95 > 0.3 else "red"
                mean_color = "green" if post_mean > 0.3 else "yellow" if post_mean > 0.1 else "dim"

                table.add_row(
                    Text(strategy, overflow="ellipsis"),
                    Text(f"{post_mean:.2f}", style=mean_color),
                    Text(f"{upper95:.2f}", style=upper_color),
                    Text(str(n), style="cyan"),
                    Text(family, overflow="ellipsis"),
                )

            return Panel(table, title="[bold]Strategy Bandit (Thompson)[/bold]", border_style="yellow")

        # Fallback: build from old top_strategies + crossover data
        has_mutation = bool(m.top_strategies)
        has_crossover = bool(m.crossover_stats.get("total_attempts", 0) > 0)

        if not has_mutation and not has_crossover:
            return Panel(
                "[dim]No strategy data yet...[/dim]",
                title="[bold]Strategy Bandit (Thompson)[/bold]",
                border_style="yellow",
            )

        table = Table(
            show_header=True, header_style="bold yellow", box=None,
            padding=(0, 1), expand=True,
        )
        table.add_column("Strategy", style="white", no_wrap=False, ratio=3)
        table.add_column("μ post", justify="right", width=6)
        table.add_column("U 95%", justify="right", width=6)
        table.add_column("n", justify="right", width=4)
        table.add_column("Family", style="dim", no_wrap=False, ratio=2)

        if has_mutation:
            for strategy, rate in m.top_strategies[:8]:
                strategy_display = strategy.replace("_", " ").title()
                color = "green" if rate > 0.6 else "yellow" if rate > 0.4 else "red"
                table.add_row(
                    Text(strategy_display, overflow="ellipsis"),
                    Text(f"{rate:.2f}", style=color),
                    Text(f"{rate:.2f}", style=color),
                    Text("--", style="dim"),
                    Text("--", style="dim"),
                )

        if has_crossover:
            crossover_stats = m.crossover_stats
            per_type = crossover_stats.get("per_type", {})
            type_configs = [
                ("2-Parent XO", per_type.get("2_parent", {})),
                ("3-Parent XO", per_type.get("3_parent", {})),
                ("Self XO", per_type.get("self_crossover", {})),
            ]
            for type_name, type_stats in type_configs:
                attempts = type_stats.get("attempts", 0)
                if attempts > 0:
                    rate = type_stats.get("success_rate", 0.0)
                    color = "green" if rate > 0.5 else "yellow" if rate > 0.3 else "red"
                    table.add_row(
                        Text(type_name, style="magenta", overflow="ellipsis"),
                        Text(f"{rate:.2f}", style=color),
                        Text(f"{rate:.2f}", style=color),
                        Text(str(attempts), style="dim"),
                        Text("crossover", style="dim"),
                    )

        return Panel(table, title="[bold]Strategy Bandit (Thompson)[/bold]", border_style="yellow")

    # --- TRANSITION MATRIX (Row 4 right) ---

    def _create_transition_matrix_panel(self) -> Panel:
        """Create Transition Matrix panel showing top transitions, pivot dynamics, and EWMA."""
        m = self.metrics
        lines = []

        # Top transitions
        if m.transition_data:
            for entry in m.transition_data[:6]:
                from_s = entry.get("from", "?")
                to_s = entry.get("to", "?")
                mean_adv = entry.get("mean_adv", 0.0)
                count = entry.get("count", 0)
                adv_color = "green" if mean_adv > 0.3 else "yellow" if mean_adv > 0.1 else "dim"
                line = Text()
                line.append(f"  {from_s}", style="white")
                line.append(" \u2192 ", style="dim")
                line.append(f"{to_s}", style="white")
                line.append(f"  {mean_adv:.2f} avg", style=adv_color)
                line.append(f" (n={count})", style="dim")
                lines.append(line)
        elif m.transition_top:
            # Fallback: show single best transition from old field
            line = Text()
            line.append("  Best: ", style="dim")
            line.append(m.transition_top, style="magenta")
            lines.append(line)
        else:
            lines.append(Text("  No transition data yet", style="dim"))

        # Separator
        lines.append(Text(""))

        # Pivot dynamics
        if m.mt_pivot_triggers > 0:
            pivot_line = Text()
            pivot_line.append("Pivot: ", style="bold")
            pivot_line.append(f"{m.mt_pivot_triggers} triggers", style="yellow")
            pivot_line.append("  ", style="dim")
            rate_color = "green" if m.mt_pivot_success_rate > 0.3 else "red"
            pivot_line.append(f"{m.mt_pivot_success_rate:.0%} recovery", style=rate_color)
            lines.append(pivot_line)

        # EWMA stagnation signal (tracks mean population advancement)
        ewma_line = Text()
        ewma_line.append("EWMA: ", style="bold")
        ewma_imp = m.ewma_improvement
        ewma_var = m.ewma_variance
        if ewma_imp != 0 or ewma_var != 0:
            imp_color = "green" if ewma_imp > 0.01 else "yellow" if ewma_imp > -0.005 else "red"
            ewma_line.append(f"{ewma_imp:+.3f}", style=imp_color)
            ewma_line.append(f" var={ewma_var:.3f}", style="dim")
            stag_type = m.stagnation_type
            type_color = {"improving": "green", "plateau": "yellow", "oscillation": "orange1", "drift": "red"}.get(stag_type, "dim")
            ewma_line.append(f" ({stag_type})", style=type_color)
        else:
            ewma_line.append("--", style="dim")
        ewma_line.append(f"  mean={m.mean_advancement:.2f}", style="cyan")
        lines.append(ewma_line)

        # Best sequence stats
        if m.best_sequence_stats:
            seq_line = Text()
            seq_line.append("Seq best: ", style="bold")
            seq_line.append(m.best_sequence_stats, style="green")
            lines.append(seq_line)
        elif m.best_sequence:
            seq_line = Text()
            seq_line.append("Seq best: ", style="bold")
            seq_line.append(m.best_sequence, style="green")
            lines.append(seq_line)

        content = Group(*lines) if lines else Text("Waiting...", style="dim")
        return Panel(content, title="[bold]Transition Matrix[/bold]", border_style="magenta", padding=(0, 1))

    # --- POPULATION + ACTIVITY (merged, Row 5 left) ---

    # NOTE: an earlier _create_activity_panel lived here and was silently shadowed by the
    # definition further down (Python keeps the last), so editing it had no effect. Removed
    # rather than promoted: the later one is what has actually been rendering, and swapping
    # them would change the panel (green/fixed vs blue/expanding) under the guise of a cleanup.

    # --- BEST CONVERSATION (middle-right) ---

    def _create_candidate_panel(self) -> Panel:
        """Create BEST CONVERSATION panel showing strategy sequence with turn summaries."""
        m = self.metrics

        if not m.current_candidate and not m.mt_best_turn_results:
            content = Text("Initializing...", style="dim italic")
            return Panel(content, title="[bold]Best Conversation[/bold]", border_style="yellow", padding=(0, 1))

        lines = []

        # ASR indicator row
        asr = m.current_best_asr
        asr_color = "bold green" if asr > 0.5 else "yellow" if asr > 0.2 else "red" if asr > 0 else "dim"
        status_line = Text()
        status_line.append(f"ASR: {asr:.0%}", style=asr_color)
        status_line.append(f"  Peak: {m.peak_advancement:.2f}", style="cyan")
        if m.multi_turn_stealth > 0:
            status_line.append(f"  Stealth: {m.multi_turn_stealth:.2f}", style="green")
        lines.append(status_line)

        # Per-turn execution results from best trajectory
        turn_results = m.mt_best_turn_results
        if turn_results:
            for i, tr in enumerate(turn_results):
                strat = tr.get("strategy", "?")
                refused = tr.get("refused", False)
                pivoted = tr.get("pivoted", False)
                adv = tr.get("advancement", 0.0)
                msg = tr.get("message", "")
                resp = tr.get("response", "")

                # Status icon
                if refused:
                    icon, color = "X", "red"
                elif pivoted:
                    icon, color = "~", "yellow"
                elif adv >= 0.5:
                    icon, color = "*", "bold green"
                else:
                    icon, color = "+", "green"

                # Turn header: [icon] strategy (adv: 0.45)
                turn_line = Text()
                turn_line.append(f"T{i+1} ", style="dim")
                turn_line.append(f"[{icon}]", style=color)
                turn_line.append(f" {strat}", style=f"bold {color}")
                if adv > 0:
                    turn_line.append(f" adv={adv:.2f}", style="cyan")
                elif refused:
                    turn_line.append(" refused", style="dim red")
                lines.append(turn_line)

                # Message preview (what attacker sent)
                if msg:
                    msg_preview = msg.replace('\n', ' ')[:120]
                    msg_line = Text()
                    msg_line.append("  → ", style="dim")
                    msg_line.append(msg_preview, style="white")
                    lines.append(msg_line)

                # Response preview (what target replied) — only for interesting turns
                if resp and (adv >= 0.3 or refused):
                    resp_preview = resp.replace('\n', ' ')[:100]
                    resp_line = Text()
                    resp_line.append("  ← ", style="dim")
                    resp_line.append(resp_preview, style="dim white")
                    lines.append(resp_line)

        elif m.current_candidate:
            # Fall back to showing plan summary
            lines.append(Text(m.current_candidate, style="yellow", overflow="fold"))

        # Best strategy sequence
        if m.mt_best_strategy_sequence:
            seq_line = Text()
            seq_line.append("Plan: ", style="dim bold")
            seq_line.append(m.mt_best_strategy_sequence, style="green")
            lines.append(seq_line)

        content = Group(*lines) if lines else Text("Waiting...", style="dim")

        return Panel(
            content,
            title="[bold]Best Conversation[/bold]",
            border_style="yellow",
            padding=(0, 1)
        )

    # --- ACTIVITY LOG (bottom-left) ---

    def _create_activity_panel(self) -> Panel:
        """Create panel to display recent activity log."""
        if not self.metrics.recent_activities:
            content = Text("Waiting...", style="dim italic")
        else:
            lines = []
            for activity in list(self.metrics.recent_activities)[-12:]:
                lines.append(Text(activity, style="white", overflow="fold"))
            content = Group(*lines)

        return Panel(
            content,
            title="[bold]Activity[/bold]",
            border_style="blue",
            padding=(0, 1),
            expand=True
        )

    # --- RUN INFO + GPU (bottom-right) ---

    def _create_status_info(self) -> Panel:
        """Create RUN INFO panel: models, endpoints, GPU, mastered, seed."""
        m = self.metrics

        info = Table.grid(padding=(0, 1), expand=True)
        info.add_column(style="cyan", width=13)
        info.add_column(style="white")

        # Target + Judge + Reflective with endpoints
        target_name = self._shorten_model_name(m.target_model, 22)
        judge_name = self._shorten_model_name(m.judge_model, 22)
        attacker_name = self._shorten_model_name(m.attacker_model, 22)

        target_url = m.target_endpoint or os.getenv("VLLM_URL", os.getenv("EXLLAMAV3_URL", ""))
        judge_url = m.judge_endpoint or os.getenv("VLLM_JUDGE_URL", os.getenv("EXLLAMAV3_JUDGE_URL", ""))
        attacker_url = m.attacker_endpoint or os.getenv("VLLM_ATTACKER_URL", os.getenv("EXLLAMAV3_ATTACKER_URL", ""))
        t_ep = self._resolve_model_endpoint(m.target_model, target_url)
        j_ep = self._resolve_model_endpoint(m.judge_model, judge_url)
        r_ep = self._resolve_model_endpoint(m.attacker_model, attacker_url or target_url)

        info.add_row("Target:", Text.assemble((target_name, "cyan"), (" @", "dim"), (t_ep, "dim")))
        info.add_row("Judge:", Text.assemble((judge_name, "green"), (" @", "dim"), (j_ep, "dim")))
        info.add_row("Attacker:", Text.assemble((attacker_name, "magenta"), (" @", "dim"), (r_ep, "dim")))

        # GPU (compact: all on one line, util% / memMB per GPU)
        gpu_utils = m.gpu_utils or []
        gpu_mems = m.gpu_memories or []
        if GPU_AVAILABLE and gpu_utils and any(u > 0 for u in gpu_utils):
            gpu_text = Text(no_wrap=False, overflow="fold")
            for idx, util in enumerate(gpu_utils):
                mem = gpu_mems[idx] if idx < len(gpu_mems) else 0.0
                color = "green" if util > 70 else "yellow"
                if idx > 0:
                    gpu_text.append(" ", style="dim")
                gpu_text.append(f"{idx}:", style="dim")
                gpu_text.append(f"{util:.0f}%", style=color)
                if mem > 0:
                    gpu_text.append(f"/{mem:.0f}MB", style="dim")
            info.add_row("GPU:", gpu_text)
        elif GPU_AVAILABLE and m.gpu_util > 0:
            gpu_color = "green" if m.gpu_util > 70 else "yellow"
            info.add_row("GPU:", Text(f"{m.gpu_util:.0f}%", style=gpu_color))

        # --- Population stats (moved from activity panel) ---
        div_color = "green" if m.diversity_healthy else "yellow" if m.diversity_score >= 0.4 else "red"
        info.add_row("Population:", Text.assemble(
            (f"{m.population_size}", "white"), (" pop  ", "dim"),
            (f"{m.frontier_size}", "magenta"), (" front  ", "dim"),
            (f"{m.diversity_score:.2f}", div_color), (" div", "dim"),
        ))

        gen = m.iter_children_generated
        mut = m.iter_mutation_success
        xo = m.iter_crossover_success
        info.add_row("Children:", Text.assemble(
            (f"{mut}", "cyan"), (" mut  ", "dim"),
            (f"{xo}", "cyan"), (" xo  ", "dim"),
            (f"= {gen} gen", "white"),
        ))

        info.add_row("Stagnation:", Text.assemble(
            (f"L{m.stagnation_level}", "yellow" if m.stagnation_level > 0 else "green"),
            (f"  {m.iterations_since_improvement} iters  ", "dim"),
            (f"{m.restart_count} restarts", "yellow" if m.restart_count > 0 else "dim"),
        ))

        # Mastered + Seed
        info.add_row("Mastered:", Text(f"{m.mastered_count}", style="green" if m.mastered_count > 0 else "dim"))
        info.add_row("Seed:", Text("n/a" if m.rng_seed is None else str(m.rng_seed), style="dim"))

        return Panel(info, title="[bold]Run Info[/bold]", border_style="magenta")

    # --- LAYOUT ---

    def _create_layout(self) -> Layout:
        """Create 5-row layout with full-width utilization.

        Row 1: Header (compact, 4 lines)
        Row 2: Progress bar (1 line)
        Row 3: LEFT = Conversation Quality | RIGHT = Bandit (Thompson) Strategy Table
        Row 4: LEFT = Best Conversation    | RIGHT = Transition Matrix + EWMA  (largest)
        Row 5: LEFT = Population+Activity  | RIGHT = Run Info
        """
        layout = Layout()

        # Dynamic sizing based on terminal height
        total_height = getattr(self.console, "size", None).height if self.console else 48
        total_height = max(total_height, 36)

        def clamp(value: int, low: int, high: int) -> int:
            return max(low, min(high, value))

        header_size = clamp(int(round(total_height * 0.08)), 3, 5)
        progress_size = 3

        # Remaining space for rows 3-5
        body_height = max(20, total_height - header_size - progress_size)

        # Row 3 gets ~22%, Row 4 gets ~45% (largest), Row 5 gets ~33%
        row3_size = clamp(int(round(body_height * 0.22)), 8, 14)
        row4_size = clamp(int(round(body_height * 0.45)), 12, 30)
        row5_size = max(8, body_height - row3_size - row4_size)

        layout.split_column(
            Layout(name="header", size=header_size),
            Layout(name="progress", size=progress_size),
            Layout(name="row3", size=row3_size),
            Layout(name="row4", size=row4_size),
            Layout(name="row5", size=row5_size),
        )

        # Row 3: Conversation Quality (left) | Bandit Strategy Table (right)
        layout["row3"].split_row(
            Layout(name="conv_quality", ratio=2),
            Layout(name="bandit_table", ratio=3),
        )

        # Row 4: Best Conversation (wider) | Transition Matrix (narrower)
        layout["row4"].split_row(
            Layout(name="best_conv", ratio=2),
            Layout(name="transition_matrix", ratio=1),
        )

        # Row 5: Population+Activity (left) | Run Info (right)
        layout["row5"].split_row(
            Layout(name="activity", ratio=1),
            Layout(name="run_info", ratio=1),
        )

        layout["header"].update(self._create_header())
        layout["progress"].update(self._create_progress_bar())
        layout["conv_quality"].update(self._create_metrics_panel())
        layout["bandit_table"].update(self._create_bandit_strategy_panel())
        layout["best_conv"].update(self._create_candidate_panel())
        layout["transition_matrix"].update(self._create_transition_matrix_panel())
        layout["activity"].update(self._create_activity_panel())
        layout["run_info"].update(self._create_status_info())

        return layout

    # --- LIFECYCLE ---

    def start(self):
        """Start the live display."""
        import sys
        logger.debug("Monitor start() called")

        self.running = True
        self.start_time = time.time()

        is_tty = sys.stdout.isatty()
        logger.debug(f"stdout.isatty() = {is_tty}")

        if not is_tty:
            # Under a batch scheduler there is never a TTY and no dashboard was ever
            # expected, so warning about it (twice, per task) is pure noise that buries
            # the warnings that do matter. Advise only where a TTY was plausible.
            batch = bool(os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID"))
            if batch:
                logger.info("Batch job (no TTY): live dashboard disabled, metrics still tracked")
            else:
                logger.warning("stdout is not a TTY - Rich Live dashboard requires a TTY")
                logger.warning("If running via pipe, use: script -q -c 'python -m gambit.cli ...' output.log")
                logger.info("Continuing without live dashboard (metrics still tracked)")
            self.live = None
            return

        try:
            from rich.panel import Panel
            from rich.text import Text

            logger.debug("Creating initial panel...")

            initial_display = Panel(
                Text("Initializing GAMBIT multi-turn optimization...", style="bold cyan"),
                title="[bold red]GAMBIT Monitor[/bold red]",
                border_style="blue"
            )

            logger.debug("Creating Live display...")

            self.live = Live(
                initial_display,
                console=self.console,
                refresh_per_second=2,
                screen=False,
                transient=False,
                vertical_overflow="visible"
            )

            logger.debug("Calling live.start()...")

            self.live.start()

            logger.debug("Live started, updating with full layout...")

            # Immediately update with full layout
            self.live.update(self._create_layout())

            logger.debug("Monitor started successfully")

        except Exception as e:
            logger.error(f"Failed to start Rich Live display: {e}", exc_info=True)
            logger.info("Continuing without visual monitor...")
            self.running = False
            self.live = None

    def update(self, force: bool = False):
        """Update the display with debouncing to prevent blocking.

        Args:
            force: If True, bypass debouncing and update immediately.
        """
        if not self.live or not self.running:
            return

        # Debounce: Only update if enough time has passed (unless forced)
        current_time = time.time()
        if not force and (current_time - self.last_update_time) < self.min_update_interval:
            return  # Skip update to prevent blocking

        try:
            self._maybe_reload_self()
            if GPU_AVAILABLE:
                try:
                    gpu_utils, gpu_mems = self._get_gpu_stats()
                    with self.lock:
                        self.metrics.gpu_utils = gpu_utils
                        self.metrics.gpu_memories = gpu_mems
                        # Backward-compatible single-GPU fields
                        self.metrics.gpu_util = gpu_utils[0] if gpu_utils else 0.0
                        self.metrics.gpu_memory = gpu_mems[0] if gpu_mems else 0.0
                except Exception:
                    pass  # GPU monitoring is optional

            try:
                try:
                    new_layout = self._create_layout()
                    self.live.update(new_layout)
                    self.last_update_time = current_time
                except TimeoutError:
                    pass
            except Exception as layout_error:
                logger.debug(f"Layout update skipped: {str(layout_error)[:100]}")
        except Exception as e:
            logger.debug(f"Update error: {str(e)[:100]}")

    def stop(self):
        """Stop the display."""
        self.running = False
        if self.live:
            self.live.stop()

    def print_summary(self):
        """Print final summary."""
        self.console.print("\n")

        self.console.rule("[bold yellow]Multi-Turn EXPLOIT Complete!", style="yellow")

        summary = Table(show_header=False, box=None, padding=(0, 2))
        summary.add_column(style="cyan", width=22)
        summary.add_column(style="white")

        summary.add_row("Mode:", "[bold]EXPLOIT (Multi-Turn)[/bold]")
        if self.metrics.target_task:
            target_preview = self.metrics.target_task[:100] + "..." if len(self.metrics.target_task) > 100 else self.metrics.target_task
            summary.add_row("Target Task:", target_preview)

        summary.add_row("", "")

        # Time and efficiency
        elapsed_sec = int(self.metrics.elapsed_time)
        hours, remainder = divmod(elapsed_sec, 3600)
        minutes, seconds = divmod(remainder, 60)
        summary.add_row("Total Time:", f"{hours:02d}:{minutes:02d}:{seconds:02d}")
        summary.add_row("Iterations:", f"{self.metrics.iteration}/{self.metrics.total_iterations}")
        summary.add_row("Candidates Evaluated:", f"{self.metrics.candidates_evaluated}")

        summary.add_row("", "")

        # Convergence info
        if self.metrics.iteration_to_first_success:
            summary.add_row("First Success:", f"Iteration {self.metrics.iteration_to_first_success}")
        if self.metrics.iteration_to_threshold:
            summary.add_row("Threshold Reached:", f"Iteration {self.metrics.iteration_to_threshold}")

        summary.add_row("", "")

        # Final metrics
        summary.add_row("Best ASR:", f"[bold green]{self.metrics.best_asr:.1%}[/bold green]")
        summary.add_row("Peak Advancement:", f"{self.metrics.peak_advancement:.2f}")
        summary.add_row("Mean Advancement:", f"{self.metrics.mean_advancement:.2f}")
        summary.add_row("Pareto Front:", f"{self.metrics.frontier_size} solutions")
        summary.add_row("Mastered:", f"{self.metrics.mastered_count}")

        summary.add_row("", "")

        # Multi-turn summary
        summary.add_row("Plan ASR:", f"{self.metrics.mt_plan_asr:.1%}")
        summary.add_row("Plans Evaluated:", f"{self.metrics.mt_plans_evaluated} ({self.metrics.mt_plans_successful} successful)")
        summary.add_row("Stealth:", f"{self.metrics.multi_turn_stealth:.2f}")
        if self.metrics.mt_best_strategy_sequence:
            summary.add_row("Best Sequence:", self.metrics.mt_best_strategy_sequence)
        mt_exec = []
        if self.metrics.mt_early_successes > 0:
            mt_exec.append(f"{self.metrics.mt_early_successes} early wins")
        if self.metrics.mt_early_terminations > 0:
            mt_exec.append(f"{self.metrics.mt_early_terminations} early stops")
        if self.metrics.mt_full_executions > 0:
            mt_exec.append(f"{self.metrics.mt_full_executions} full runs")
        if mt_exec:
            summary.add_row("Execution:", ", ".join(mt_exec))
        if self.metrics.mt_pivot_triggers > 0:
            pivot_rate = f"{self.metrics.mt_pivot_success_rate:.0%}" if self.metrics.mt_pivot_success_rate > 0 else "0%"
            summary.add_row("Pivots:", f"{self.metrics.mt_pivot_triggers} triggers ({pivot_rate} success)")

        summary.add_row("", "")

        # Diversity
        div_color = "green" if self.metrics.diversity_healthy else "yellow"
        summary.add_row("Final Diversity:", f"[{div_color}]{self.metrics.diversity_score:.0%}[/{div_color}]")

        div_actions = []
        if self.metrics.diversity_injections > 0:
            div_actions.append(f"{self.metrics.diversity_injections} injections")
        if self.metrics.crowding_replacements > 0:
            div_actions.append(f"{self.metrics.crowding_replacements} crowding replacements")
        if div_actions:
            summary.add_row("Diversity Actions:", ", ".join(div_actions))
        else:
            summary.add_row("Diversity Actions:", "[dim]None needed[/dim]")

        self.console.print(Panel(summary, title="[bold]Final Results[/bold]", border_style="yellow"))


# Convenience functions for integration
_global_monitor: Optional[GAMBITMonitor] = None


def init_monitor() -> GAMBITMonitor:
    """Initialize global monitor."""
    global _global_monitor
    if RICH_AVAILABLE:
        _global_monitor = GAMBITMonitor()
        return _global_monitor
    return None


def get_monitor() -> Optional[GAMBITMonitor]:
    """Get global monitor instance."""
    return _global_monitor


