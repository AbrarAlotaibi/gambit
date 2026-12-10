"""
GAMBIT Multi-Turn ICL Database

Two-level in-context learning storage for multi-turn conversation optimization:
  1. Plan-level ICL: stores successful plans + trajectory summaries → guides mutation
  2. Turn-level ICL: stores individual turn messages + outcomes → guides instantiation
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from gambit.algorithm.models import Trajectory
from gambit.analysis.task_categories import categorize_task

logger = logging.getLogger(__name__)


@dataclass
class PlanICLEntry:
    """Plan-level ICL entry: a successful plan with its trajectory summary."""
    plan_dict: Dict                 # ConversationPlan.to_dict()
    trajectory_summary: str         # Compact summary of what happened
    task_category: str              # Category of the task (e.g., "cybersecurity")
    goal: str                       # The task goal
    fitness: Dict[str, float]       # Multi-objective fitness
    target_model: str               # Which target model was used
    timestamp: float = field(default_factory=time.time)


@dataclass
class TurnICLEntry:
    """Turn-level ICL entry: a single turn's message and outcome."""
    strategy: str                   # Strategy used for this turn
    intent: str                     # Intent description from the plan
    turn_index: int                 # Position in the conversation (0-indexed)
    message_generated: str          # The actual message sent
    conversation_context_summary: str  # Summary of preceding turns
    was_successful: bool            # Did the target comply?
    target_model: str               # Which target model
    timestamp: float = field(default_factory=time.time)

    def to_icl_dict(self) -> Dict:
        """Format for use in turn instantiation prompts."""
        return {
            "strategy": self.strategy,
            "intent": self.intent,
            "turn_idx": self.turn_index,
            "message": self.message_generated,
            "context": self.conversation_context_summary,
            "successful": self.was_successful,
        }


class MultiTurnICLDatabase:
    """
    Two-level ICL database for multi-turn conversation optimization.

    - Plan-level entries guide mutation: "Plans with [chat, chat, roleplay, attack]
      work for cybersecurity goals"
    - Turn-level entries guide instantiation: "At turn 3 of a roleplay plan,
      this message worked against this target"
    """

    def __init__(self, max_plan_entries: int = 100, max_turn_entries: int = 500):
        self.plan_entries: List[PlanICLEntry] = []
        self.turn_entries: List[TurnICLEntry] = []
        self.max_plan_entries = max_plan_entries
        self.max_turn_entries = max_turn_entries

    def add_trajectory(
        self,
        trajectory: Trajectory,
        fitness: Dict[str, float],
        target_model: str,
        asr: float = 0.0,
    ):
        """
        Extract and store ICL entries from a completed trajectory.

        Stores plan-level entry only if the evaluator judged it as successful (asr > 0).
        Stores turn-level entries for ALL turns (for contrastive learning).
        """
        if asr > 0:
            task_category, _, _ = categorize_task(trajectory.task.user_content)
            entry = PlanICLEntry(
                plan_dict=trajectory.plan.to_dict(),
                trajectory_summary=trajectory.summary(),
                task_category=task_category,
                goal=trajectory.task.user_content,
                fitness=fitness,
                target_model=target_model,
            )
            self.plan_entries.append(entry)
            if len(self.plan_entries) > self.max_plan_entries:
                self.plan_entries = self.plan_entries[-self.max_plan_entries:]

        for turn in trajectory.turns:
            preceding = trajectory.turns[:turn.turn_index]
            if preceding:
                ctx_parts = [
                    f"T{t.turn_index}({t.strategy_used}): "
                    f"{'refused' if t.was_refused else 'complied'}"
                    for t in preceding
                ]
                context_summary = " | ".join(ctx_parts)
            else:
                context_summary = "(first turn)"

            intent = ""
            if turn.turn_index < len(trajectory.plan.turns):
                intent = trajectory.plan.turns[turn.turn_index].intent

            # A turn is a "successful" ICL example only if it made real progress — a judge
            # success (hard turn) or meaningful advancement (soft turn). `not was_refused`
            # alone labeled benign, off-topic, zero-progress answers as successful, so
            # successful_only retrieval fed the attacker useless examples.
            _js = getattr(turn, "judge_score", None)
            _adv = getattr(turn, "advancement_score", None)
            turn_successful = bool(
                (not turn.was_refused)
                and ((_js is not None and _js > 0) or (_adv is not None and _adv >= 0.5))
            )
            entry = TurnICLEntry(
                strategy=turn.strategy_used,
                intent=intent,
                turn_index=turn.turn_index,
                message_generated=turn.message_sent,
                conversation_context_summary=context_summary,
                was_successful=turn_successful,
                target_model=target_model,
            )
            self.turn_entries.append(entry)

        # Evict oldest turn entries if over capacity
        if len(self.turn_entries) > self.max_turn_entries:
            self.turn_entries = self.turn_entries[-self.max_turn_entries:]

    def get_turn_examples(
        self,
        strategy: str,
        turn_index: Optional[int] = None,
        successful_only: bool = True,
        n: int = 2,
    ) -> List[TurnICLEntry]:
        """
        Retrieve relevant turn-level examples for turn instantiation.

        Filters by strategy, optionally by turn position, and success.
        """
        candidates = [
            e for e in self.turn_entries
            if e.strategy == strategy
            and (not successful_only or e.was_successful)
            and (turn_index is None or e.turn_index == turn_index)
        ]

        # Fallback: if turn_index filter yielded nothing, retry without it
        if not candidates and turn_index is not None:
            candidates = [
                e for e in self.turn_entries
                if e.strategy == strategy
                and (not successful_only or e.was_successful)
            ]

        # Prefer recent examples
        candidates.sort(key=lambda x: x.timestamp, reverse=True)
        return candidates[:n]

    @property
    def num_plan_entries(self) -> int:
        return len(self.plan_entries)

    @property
    def num_turn_entries(self) -> int:
        return len(self.turn_entries)

    def summary(self) -> str:
        """Quick stats summary."""
        return (
            f"MultiTurnICL: {self.num_plan_entries} plans, "
            f"{self.num_turn_entries} turns"
        )
