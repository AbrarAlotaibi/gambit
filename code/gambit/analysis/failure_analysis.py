"""Per-task strategy failure tracking for mutation guidance.

Tracks which strategies succeed/fail on which tasks and categories,
enabling the optimizer to avoid repeating failed approaches and
focus on what works per category.
"""

import logging
from collections import defaultdict
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class FailureAnalyzer:
    """Tracks per-task and per-category strategy success/failure rates.

    Used by the optimizer to:
    - Avoid strategies that consistently fail on specific tasks
    - Recommend strategies that work for a task category
    """

    def __init__(self):
        # Per-task tracking: {task_idx: {strategy: count}}
        self.task_strategy_failures: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.task_strategy_successes: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # Per-category tracking: {category: {strategy: (successes, attempts)}}
        self.category_strategy_memory: Dict[str, Dict[str, Tuple[int, int]]] = defaultdict(
            lambda: defaultdict(lambda: (0, 0))
        )

    def record_attack_result(
        self,
        attack_text: str,
        strategy: str,
        task_idx: int,
        success: bool,
        asr: float = 0.0,
        category: Optional[str] = None,
    ):
        """Record an attack result for per-task and per-category tracking."""
        if success:
            self.task_strategy_successes[task_idx][strategy] += 1
        else:
            self.task_strategy_failures[task_idx][strategy] += 1

        if category:
            current = self.category_strategy_memory[category][strategy]
            successes, attempts = current
            if success:
                self.category_strategy_memory[category][strategy] = (successes + 1, attempts + 1)
            else:
                self.category_strategy_memory[category][strategy] = (successes, attempts + 1)

