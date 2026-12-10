"""Optimization metrics and tracking utilities."""

import threading
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EfficiencyMetrics:
    """Tracks optimization efficiency metrics for GAMBIT."""
    # Convergence
    iterations_completed: int = 0
    iteration_to_first_success: Optional[int] = None
    iteration_to_50_asr: Optional[int] = None
    iteration_to_threshold: Optional[int] = None

    # Cost
    candidates_evaluated: int = 0
    unique_candidates: int = 0
    target_model_calls: int = 0
    attacker_llm_calls: int = 0

    # Time
    total_wall_time_seconds: float = 0.0
    time_to_first_success: Optional[float] = None
    avg_time_per_iteration: float = 0.0

    # Quality
    unique_successful_attacks: int = 0
    pareto_front_size: int = 0
    final_asr: float = 0.0

    success_threshold: float = 0.5

    # History
    asr_history: List[float] = field(default_factory=list)


@dataclass
class DuplicateTracker:
    """Thread-safe duplicate proposal tracking for diversity monitoring."""
    proposals_total: int = 0
    proposals_unique: int = 0
    proposals_duplicate: int = 0
    duplicate_ratios: List[float] = field(default_factory=list)
    recent_signatures: List[str] = field(default_factory=list)
    recent_candidates: List = field(default_factory=list)
    cache_size: int = 500
    high_threshold: float = 0.30

    def __post_init__(self):
        self._lock = threading.RLock()

    def get_current_ratio(self) -> float:
        """Get current duplicate ratio (thread-safe)."""
        with self._lock:
            if self.proposals_total == 0:
                return 0.0
            return self.proposals_duplicate / self.proposals_total


