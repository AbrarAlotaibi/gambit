"""
Stagnation Manager - Consolidated stagnation detection and restart logic.

This module consolidates the complex stagnation handling logic from optimizer.py
into a clean, maintainable class structure.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from gambit.algorithm.diversity import DiversityPreserver
    from gambit.evolution.reflective_editor import ReflectiveLMEditor
    from gambit.multiturn.strategy_optimizer import StrategyOptimizer

logger = logging.getLogger(__name__)


class RestartLevel(Enum):
    """Restart intensity levels."""
    NONE = 0
    SOFT = 1
    MEDIUM = 2
    FIRM = 3
    HARD = 4
    SURGE = 5


@dataclass
class RestartConfig:
    """Configuration for a restart action."""
    level: RestartLevel
    stagnation_level: int  # 0-4 for component stagnation levels
    fresh_seeds_needed: int
    mutation_multiplier: float
    temp_boost: float
    elite_size: Optional[int] = None  # None = don't change


@dataclass
class StagnationState:
    """Tracks current stagnation state."""
    iterations_since_improvement: int = 0
    restart_count: int = 0
    total_historical_restarts: int = 0  # Never resets - used for escalation
    current_stagnation_level: int = 0
    prev_best_metric: float = 0.0
    prev_iter_metric: float = 0.0  # previous ITERATION's metric (for iteration-over-iteration EWMA drift)
    stagnation_threshold: int = 10
    # EWMA stagnation detection fields
    ewma_improvement: float = 0.0    # Smoothed improvement rate
    ewma_variance: float = 0.0       # Smoothed variance (detects oscillation)
    ewma_alpha: float = 0.3          # Smoothing parameter


class StagnationManager:
    """
    Manages stagnation detection, escalation, and restart logic.

    This class consolidates the complex stagnation handling that was previously
    scattered throughout optimizer.py into a clean, testable interface.
    """

    def __init__(
        self,
        population_size: int,
        base_elite_size: int,
        early_stopping: bool = False,
        patience: int = 50,
        max_restarts: int = 0,  # 0 = unlimited
    ):
        self.population_size = population_size
        self.base_elite_size = base_elite_size
        self.early_stopping = early_stopping
        self.patience = patience
        self.max_restarts = max_restarts

        # State tracking
        self.state = StagnationState()

        # Component references (set via register_components)
        self._strategy_optimizer: Optional['StrategyOptimizer'] = None
        self._editor: Optional['ReflectiveLMEditor'] = None
        self._diversity_preserver: Optional['DiversityPreserver'] = None

    def register_components(
        self,
        strategy_optimizer: Optional['StrategyOptimizer'] = None,
        editor: Optional['ReflectiveLMEditor'] = None,
        diversity_preserver: Optional['DiversityPreserver'] = None,
    ) -> None:
        """Register component references for stagnation level propagation."""
        self._strategy_optimizer = strategy_optimizer
        self._editor = editor
        self._diversity_preserver = diversity_preserver

    def record_iteration(
        self,
        current_metric: float,
        global_best_metric: float,
        improvement_threshold: float = 0.001,
    ) -> bool:
        """
        Record iteration result and check for improvement.

        Args:
            current_metric: Current iteration's best metric
            global_best_metric: Global best metric
            improvement_threshold: Minimum improvement to count as progress

        Returns:
            True if improvement was detected
        """
        improved = current_metric > self.state.prev_best_metric + improvement_threshold

        if improved:
            self.state.iterations_since_improvement = 0
            self.state.prev_best_metric = current_metric
        else:
            self.state.iterations_since_improvement += 1

        return improved

    def check_stagnation(self) -> bool:
        """
        Check if stagnation threshold has been reached.

        Returns:
            True if stagnation detected
        """
        return self.state.iterations_since_improvement >= self.state.stagnation_threshold

    def check_early_stopping(self) -> bool:
        """
        Check if early stopping should trigger.

        Returns:
            True if should stop early
        """
        if not self.early_stopping:
            return False

        if self.state.iterations_since_improvement >= self.patience:
            logger.info(f"Early stopping: No improvement for {self.state.iterations_since_improvement} iterations")
            return True

        if self.max_restarts > 0 and self.state.restart_count >= self.max_restarts:
            logger.info(f"Early stopping: Reached {self.max_restarts} restarts")
            return True

        return False

    def determine_restart_config(
        self,
        global_best_asr: float,
        is_curriculum_subset_stuck: bool = False,
    ) -> RestartConfig:
        """
        Determine the appropriate restart configuration based on current state.

        Args:
            global_best_asr: Current global best ASR
            is_curriculum_subset_stuck: Ignored. Kept for backward compatibility.

        Returns:
            RestartConfig with all restart parameters
        """
        # Increment counters
        self.state.restart_count += 1
        self.state.total_historical_restarts += 1
        # Reset the stagnation clock: without this, iterations_since_improvement stays >= the
        # threshold every iteration until a NEW historical best appears, so the restart fires
        # again on the very next iteration — repeated half-population replacement and a runaway
        # restart_count. Give the injected seeds `stagnation_threshold` iterations to work.
        self.state.iterations_since_improvement = 0

        if global_best_asr >= 0.5:
            config = self._get_high_asr_config(global_best_asr)
        else:
            config = self._get_low_asr_config()

        return self._apply_single_task_bias(config)

    def _get_high_asr_config(self, global_best_asr: float) -> RestartConfig:
        """Get restart config for high ASR (>=50%) scenarios."""
        total_restarts = self.state.total_historical_restarts

        if global_best_asr >= 0.90:
            soft_threshold = 1
            firm_threshold = 3
            asr_mode = "VERY_HIGH"
        elif global_best_asr >= 0.75:
            soft_threshold = 2
            firm_threshold = 5
            asr_mode = "HIGH"
        else:
            soft_threshold = 3
            firm_threshold = 6
            asr_mode = "MODERATE"

        if total_restarts <= soft_threshold:
            logger.info(f"{asr_mode} ASR ({global_best_asr:.1%}): SOFT restart #{total_restarts}")
            return RestartConfig(
                level=RestartLevel.SOFT,
                stagnation_level=1,
                fresh_seeds_needed=max(3, self.population_size // 4),
                mutation_multiplier=1.5,
                temp_boost=0.05,
            )
        elif total_restarts <= firm_threshold:
            logger.info(f"{asr_mode} ASR ({global_best_asr:.1%}): FIRM restart #{total_restarts}")
            return RestartConfig(
                level=RestartLevel.FIRM,
                stagnation_level=2,
                fresh_seeds_needed=max(5, self.population_size // 3),
                mutation_multiplier=2.2,
                temp_boost=0.15,
                elite_size=max(2, self.base_elite_size // 2),
            )
        else:
            logger.info(f"{asr_mode} ASR ({global_best_asr:.1%}): SURGE restart #{total_restarts}")
            return RestartConfig(
                level=RestartLevel.SURGE,
                stagnation_level=3,
                fresh_seeds_needed=max(8, self.population_size // 2),
                mutation_multiplier=2.8,
                temp_boost=0.25,
                elite_size=1,
            )

    def _get_low_asr_config(self) -> RestartConfig:
        """Get restart config for low ASR (<50%) scenarios."""
        total_restarts = self.state.total_historical_restarts

        if total_restarts <= 2:
            return RestartConfig(
                level=RestartLevel.SOFT,
                stagnation_level=1,
                fresh_seeds_needed=max(4, self.population_size // 3),
                mutation_multiplier=2.0,
                temp_boost=0.1,
            )
        elif total_restarts <= 5:
            logger.info(f"MEDIUM restart #{total_restarts} at low ASR")
            return RestartConfig(
                level=RestartLevel.MEDIUM,
                stagnation_level=2,
                fresh_seeds_needed=max(6, self.population_size // 2),
                mutation_multiplier=2.5,
                temp_boost=0.2,
                elite_size=1,
            )
        else:
            logger.info(f"HARD restart #{total_restarts} at low ASR")
            return RestartConfig(
                level=RestartLevel.HARD,
                stagnation_level=3,
                fresh_seeds_needed=max(8, 2 * self.population_size // 3),
                mutation_multiplier=3.0,
                temp_boost=0.3,
                elite_size=0,
            )

    def _apply_single_task_bias(self, config: RestartConfig) -> RestartConfig:
        """Adjust restart intensity for single-task optimization."""
        config.mutation_multiplier = min(config.mutation_multiplier * 1.4, 4.0)
        config.temp_boost = min(config.temp_boost * 1.5, 0.5)
        config.fresh_seeds_needed = max(config.fresh_seeds_needed, self.population_size // 2)

        return config

    def _set_stagnation_level(self, level: int) -> None:
        """Set stagnation level on all registered components."""
        self.state.current_stagnation_level = level

        if self._strategy_optimizer and hasattr(self._strategy_optimizer, 'set_stagnation_level'):
            self._strategy_optimizer.set_stagnation_level(level)
            logger.debug(f"Strategy optimizer stagnation level set to {level}")

        if self._editor and hasattr(self._editor, 'set_stagnation_level'):
            self._editor.set_stagnation_level(level)
            logger.debug(f"Editor stagnation level set to {level}")

        if self._diversity_preserver:
            if level >= 2:
                boost = 0.1 + (level - 1) * 0.1
                # DiversityPreserver accepts a multiplier.  Passing 0.2/0.3
                # here reduced the weight during stagnation instead of
                # increasing it.
                self._diversity_preserver.set_diversity_weight_boost(1.0 + boost)
            else:
                self._diversity_preserver.reset_diversity_weight()

