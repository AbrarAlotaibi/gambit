"""Separate tracking for crossover operations."""
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CrossoverStats:
    """Statistics for crossover operations."""
    attempts: int = 0
    successes: int = 0
    failures: int = 0


class CrossoverTracker:
    """Track crossover operations separately from mutation strategies."""

    def __init__(self):
        self.stats = CrossoverStats()
