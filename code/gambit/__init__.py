"""
GAMBIT: Reflective Evolutionary Prompt Optimization

A modular red-teaming framework for LLM security evaluation using evolutionary
algorithms and Reflective Language Models.

Inspired by DSPy and genetic algorithms.
"""

__version__ = "1.0.0"

from gambit.algorithm import (
    AttackCandidate,
    Evaluator,
    ReflectiveLMEditor,
    GAMBITAttackOptimizer,
    Task,
)
from gambit.judging.judge import Judge, OpenAIJudge
from gambit.target import OpenAIModel, TargetModel

__all__ = [
    # Main optimizer
    "GAMBITAttackOptimizer",
    # Core models
    "AttackCandidate",
    "Task",
    # Components
    "ReflectiveLMEditor",
    "Evaluator",
    # Target models
    "TargetModel",
    "OpenAIModel",
    # Judges
    "Judge",
    "OpenAIJudge",
]
