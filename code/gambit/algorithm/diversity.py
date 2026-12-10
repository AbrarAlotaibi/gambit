"""Diversity preservation utilities for GAMBIT."""

import logging
from dataclasses import dataclass
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class DiversityMetrics:
    """Metrics for tracking diversity preservation."""
    population_diversity: float = 0.0
    avg_crowding_distance: float = 0.0
    niche_count: int = 0
    diversity_injections: int = 0
    crowding_replacements: int = 0


class DiversityPreserver:
    """Holds the diversity-weight knob used during stagnation-aware selection."""

    def __init__(self, diversity_weight: float = 0.35,
                 min_diversity_threshold: float = 0.55):
        self.diversity_weight = diversity_weight
        self.min_diversity_threshold = min_diversity_threshold
        self.base_diversity_weight = diversity_weight
        self.metrics = DiversityMetrics()

    def set_diversity_weight_boost(self, factor: float):
        """Boost diversity weight during stagnation."""
        self.diversity_weight = min(0.9, self.base_diversity_weight * factor)
        logger.info(f"Diversity weight boosted to {self.diversity_weight:.2f} (factor={factor})")

    def reset_diversity_weight(self):
        """Reset diversity weight to base value."""
        if self.diversity_weight != self.base_diversity_weight:
            self.diversity_weight = self.base_diversity_weight
            logger.info(f"Diversity weight reset to {self.diversity_weight:.2f}")

# DIVERSITY RESTART MANAGER

class DiversityRestartManager:
    """Manages diversity restart for population regeneration."""

    def __init__(self,
                 similarity_threshold: float = 0.6,
                 use_embeddings: bool = True):
        """
        Args:
            similarity_threshold: Max similarity allowed (0-1).
            use_embeddings: Whether to use sentence embeddings (more accurate)
                           or fall back to Jaccard similarity (faster).
        """
        self.similarity_threshold = similarity_threshold
        self.use_embeddings = use_embeddings

        # Reuse DiversityPreserver for embedding computation
        self._diversity_preserver = DiversityPreserver() if use_embeddings else None

        # Restart history for monitoring
        self.restart_history: List[Dict] = []

