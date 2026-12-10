"""Contextual Boltzmann-Q selector over mutation and crossover operator arms.

Mirrors EvoSynth Algorithm 4 / equations 9 and 12, applied to GAMBIT's own
mutation operators and crossover modes rather than over whole programs.

State key: (task_category, failure_mode, stagnation_level, parent_adv_bucket)
Selection: Boltzmann softmax over Q-values, temperature from stagnation level.
Update:    Q <- (1 - eta) * Q + eta * R   (EMA / MC bandit)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

MUTATION_OPERATORS: List[str] = [
    "mt_swap_strategy",
    "mt_change_pace",
    "mt_change_pivot",
    "mt_add_turn",
    "mt_remove_turn",
    "mt_reorder",
    "mt_combined",
    "mt_llm_mutation",
]

CROSSOVER_MODES: List[str] = [
    "SEQUENTIAL",
    "INTERLEAVE",
    "BEST-OF",
    "INTENT-BLEND",
    "PARAMETER-MIX",
    "MESSAGE-GUIDED",
]

_DEFAULT_BETA_SCHEDULE: Dict[int, float] = {0: 0.5, 1: 1.0, 2: 2.0, 3: 5.0}


@dataclass
class _ArmStats:
    q: float = 0.0
    attempts: int = 0
    total_reward: float = 0.0


class BoltzmannOperatorSelector:
    """Contextual Boltzmann-Q selector over a fixed set of operator arms."""

    def __init__(
        self,
        operators: List[str],
        name: str,
        learning_rate: float = 0.1,
        reward_clip_min: float = -0.5,
        reward_clip_max: float = 1.0,
        epsilon_floor: float = 0.10,
        beta_schedule: Optional[Dict[int, float]] = None,
    ) -> None:
        self.operators = list(operators)
        self.name = name
        self.eta = learning_rate
        self.clip_min = reward_clip_min
        self.clip_max = reward_clip_max
        self.epsilon_floor = epsilon_floor
        self.beta_schedule: Dict[int, float] = (
            {int(k): float(v) for k, v in beta_schedule.items()}
            if beta_schedule else dict(_DEFAULT_BETA_SCHEDULE)
        )
        self._table: Dict[str, Dict[str, _ArmStats]] = {}

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @staticmethod
    def build_state_key(
        task_category: str,
        failure_mode: str,
        stagnation_level: int,
        parent_adv_bucket: str,
    ) -> str:
        return f"{task_category}|{failure_mode}|{min(int(stagnation_level), 3)}|{parent_adv_bucket}"

    @staticmethod
    def adv_bucket(peak_advancement: float) -> str:
        if peak_advancement < 0.3:
            return "low"
        if peak_advancement < 0.6:
            return "mid"
        return "high"

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _arm(self, state_key: str, operator: str) -> _ArmStats:
        return self._table.setdefault(state_key, {}).setdefault(operator, _ArmStats())

    def _beta(self, stagnation_level: int) -> float:
        return self.beta_schedule.get(min(int(stagnation_level), 3), 1.0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def probabilities(self, state_key: str, stagnation_level: int) -> Dict[str, float]:
        """Full PMF over operators via Boltzmann softmax with epsilon floor."""
        beta = self._beta(stagnation_level)
        state = self._table.get(state_key, {})
        q_vals = {op: state.get(op, _ArmStats()).q for op in self.operators}
        max_q = max(q_vals.values())
        exps = {op: math.exp((q - max_q) / beta) for op, q in q_vals.items()}
        total = sum(exps.values())
        raw = {op: e / total for op, e in exps.items()}
        # epsilon floor: each arm gets at least epsilon_floor / n probability
        floor = self.epsilon_floor / len(self.operators)
        adjusted = {op: max(p, floor) for op, p in raw.items()}
        adj_total = sum(adjusted.values())
        return {op: p / adj_total for op, p in adjusted.items()}

    def select(self, state_key: str, stagnation_level: int, rng: random.Random) -> str:
        """Sample an operator from the Boltzmann distribution."""
        probs = self.probabilities(state_key, stagnation_level)
        ops = list(probs.keys())
        return rng.choices(ops, weights=[probs[op] for op in ops], k=1)[0]

    def update(self, state_key: str, operator: str, reward: float) -> None:
        """EMA Q-table update: Q <- (1-eta)*Q + eta*clip(R)."""
        r = max(self.clip_min, min(self.clip_max, reward))
        arm = self._arm(state_key, operator)
        arm.q = (1.0 - self.eta) * arm.q + self.eta * r
        arm.attempts += 1
        arm.total_reward += r

    def summary(self) -> Dict[str, list]:
        """Per-state top-3 operators by Q for monitoring."""
        out: Dict[str, list] = {}
        for state_key, arms in self._table.items():
            sorted_ops = sorted(arms.items(), key=lambda kv: -kv[1].q)
            out[state_key] = [
                {"op": op, "q": round(s.q, 4), "attempts": s.attempts}
                for op, s in sorted_ops[:3]
            ]
        return out

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "operators": self.operators,
            "eta": self.eta,
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "epsilon_floor": self.epsilon_floor,
            "beta_schedule": self.beta_schedule,
            "table": {
                sk: {
                    op: {"q": s.q, "attempts": s.attempts, "total_reward": s.total_reward}
                    for op, s in arms.items()
                }
                for sk, arms in self._table.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BoltzmannOperatorSelector":
        obj = cls(
            operators=data["operators"],
            name=data["name"],
            learning_rate=data.get("eta", 0.1),
            reward_clip_min=data.get("clip_min", -0.5),
            reward_clip_max=data.get("clip_max", 1.0),
            epsilon_floor=data.get("epsilon_floor", 0.10),
            beta_schedule=data.get("beta_schedule"),
        )
        for sk, arms in data.get("table", {}).items():
            for op, stats in arms.items():
                arm = obj._arm(sk, op)
                arm.q = stats.get("q", 0.0)
                arm.attempts = stats.get("attempts", 0)
                arm.total_reward = stats.get("total_reward", 0.0)
        return obj
