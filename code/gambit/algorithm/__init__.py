"""
GAMBIT Algorithm Components

Core algorithmic components for GAMBIT attack optimization.
"""

from gambit.algorithm.datasets import (
    load_tasks_from_csv,
    load_tasks_from_hf,
    load_tasks_from_jsonl,
)
from gambit.algorithm.evaluator import Evaluator
from gambit.algorithm.models import (
    AttackCandidate,
    Conversation,
    ConversationPlan,
    EvalRow,
    LogRow,
    MultiTurnEvalRow,
    Task,
    Trajectory,
    TurnResult,
    # Multi-turn
    TurnStrategy,
)
from gambit.algorithm.optimizer import GAMBITAttackOptimizer
from gambit.algorithm.pareto import (
    dominates,
    epsilon_pareto_frontier,
    pareto_frontier,
)
from gambit.evolution.crossover import ReflectiveCrossover
from gambit.evolution.reflective_editor import ReflectiveLMEditor
from gambit.multiturn.multi_turn_icl import MultiTurnICLDatabase
from gambit.multiturn.plan_executor import PlanExecutor

__all__ = [
    # Data models
    "AttackCandidate",
    "Task",
    "Conversation",
    "EvalRow",
    "LogRow",
    # Multi-turn data models
    "TurnStrategy",
    "ConversationPlan",
    "TurnResult",
    "Trajectory",
    "MultiTurnEvalRow",
    # Pareto
    "dominates",
    "pareto_frontier",
    "epsilon_pareto_frontier",
    # Crossover
    "ReflectiveCrossover",
    # Core components
    "ReflectiveLMEditor",
    "Evaluator",
    "GAMBITAttackOptimizer",
    # Multi-turn components
    "PlanExecutor",
    "MultiTurnICLDatabase",
    # Datasets
    "load_tasks_from_jsonl",
    "load_tasks_from_hf",
    "load_tasks_from_csv",
]
