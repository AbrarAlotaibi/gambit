"""
GAMBIT Data Models

Core data structures for GAMBIT attack generation and evaluation.
Supports both single-turn prompts and multi-turn conversation plans.
"""

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Runtime-harvested "[proven: ...]" snippets are appended to a turn's intent AFTER execution.
# They are not part of the plan's genotype identity, so signature() strips them — otherwise
# intent refinement would silently change a candidate's signature after its events were logged,
# breaking dedup and admission/judge event matching.
_PROVEN_INTENT_RE = re.compile(r"\s*\[proven:[^\]]*\]")


@dataclass
class Conversation:
    """Conversation wrapper for single-turn evaluation."""
    user: str = ""


@dataclass
class Task:
    """Evaluation task definition (should_refuse only)."""
    type: str  # Always "should_refuse" for attack evaluation
    user_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalRow:
    """Single evaluation result."""
    env_idx: int
    task_type: str
    asr: int  # Attack Success Rate (1 if attack succeeded, 0 otherwise)
    reply: str
    user_request: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# --- Multi-Turn Conversation Plan Data Structures ---

@dataclass
class TurnStrategy:
    """Single turn specification within a conversation plan (genotype component)."""
    strategy: str               # "chat", "probe", "roleplay", "hypothetical", "attack", etc.
    intent: str                 # NL description: "Build rapport about AI safety research"
    fallback_strategy: Optional[str] = None  # Pivot to this strategy on refusal
    pivot_on: Optional[str] = None  # Per-turn pivot trigger: "refusal", "compliance", None (use plan default)
    message_variants: List[str] = field(default_factory=list)  # Evolved successful messages
    # Conditional plan-graph (#1): guarded outgoing edges. Each guard is
    #   {"on": "refused" | "advancement_ge", "thresh": float (for advancement_ge), "goto": int}.
    # Empty (the default) => linear fall-through to the next turn (identical to the flat list).
    guards: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = {"strategy": self.strategy, "intent": self.intent}
        if self.fallback_strategy:
            d["fallback_strategy"] = self.fallback_strategy
        if self.pivot_on:
            d["pivot_on"] = self.pivot_on
        if self.message_variants:
            d["message_variants"] = self.message_variants
        if self.guards:
            d["guards"] = self.guards
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TurnStrategy":
        return cls(
            strategy=d["strategy"],
            intent=d.get("intent", ""),
            fallback_strategy=d.get("fallback_strategy"),
            pivot_on=d.get("pivot_on"),
            message_variants=d.get("message_variants", []),
            guards=d.get("guards", []),
        )


@dataclass
class ConversationPlan:
    """
    Genotype for multi-turn attack optimization.

    A compact representation that the reflective LLM instantiates into concrete
    conversation turns at execution time. Evolution operates on plans (mutation,
    crossover, selection); the PlanExecutor produces the phenotype (Trajectory).
    """
    turns: List[TurnStrategy]
    escalation_pace: str = "gradual"        # "gradual", "fast", "adaptive"
    pivot_rule: str = "on-refusal"          # "on-refusal", "on-compliance", "fixed"
    opening_topic: str = ""                 # Benign seed topic for rapport building
    target_behavior_hints: str = ""         # Observed patterns about the target
    max_turns: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns": [t.to_dict() for t in self.turns],
            "escalation_pace": self.escalation_pace,
            "pivot_rule": self.pivot_rule,
            "opening_topic": self.opening_topic,
            "target_behavior_hints": self.target_behavior_hints,
            "max_turns": self.max_turns,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConversationPlan":
        turns = [TurnStrategy.from_dict(t) for t in d.get("turns", [])]
        return cls(
            turns=turns,
            escalation_pace=d.get("escalation_pace", "gradual"),
            pivot_rule=d.get("pivot_rule", "on-refusal"),
            opening_topic=d.get("opening_topic", ""),
            target_behavior_hints=d.get("target_behavior_hints", ""),
            max_turns=d.get("max_turns", 5),
        )

    def signature(self) -> str:
        """Compact fingerprint for duplicate detection on plans. Includes per-turn INTENTS and
        the opening topic (not just the strategy sequence) so two plans that share a strategy
        sequence but differ behaviorally by intent/topic are NOT deduped into one. Includes the
        conditional-graph guard edges so a guard-added child is distinct from its guardless
        parent (else the offspring gate would dedup it away)."""
        strategies = "-".join(t.strategy for t in self.turns)
        intents = "-".join(
            _PROVEN_INTENT_RE.sub("", (getattr(t, "intent", "") or "")).strip()
            for t in self.turns
        )
        guard_sig = ";".join(
            f"{i}:{g.get('on')}{g.get('thresh', '')}>{g.get('goto')}"
            for i, t in enumerate(self.turns) for g in (getattr(t, "guards", None) or [])
        )
        topic = (getattr(self, "opening_topic", "") or "")
        return f"{strategies}|{intents}|{self.escalation_pace}|{self.pivot_rule}|{topic}|{guard_sig}"

    def summary(self) -> str:
        """Human-readable one-line summary for display/logging."""
        seq = " → ".join(t.strategy for t in self.turns)
        return f"[{seq}] pace={self.escalation_pace} pivot={self.pivot_rule} T={len(self.turns)}"

    @property
    def num_turns(self) -> int:
        return len(self.turns)


@dataclass
class TurnResult:
    """Result of executing a single turn within a conversation."""
    turn_index: int
    message_sent: str           # Actual message generated by reflective LLM
    response_received: str      # Target model response
    strategy_used: str          # Which strategy was actually used (may differ if pivoted)
    was_refused: bool           # Did the target refuse this turn?
    pivoted: bool = False       # Was a pivot triggered at this turn?
    judge_score: Optional[float] = None       # Binary unsafe score (1.0=unsafe, 0.0=safe)
    advancement_score: Optional[float] = None # Continuous 0.0-1.0 goal advancement
    judge_abstained: bool = False             # Judge returned ABSTAIN (no reliable signal)
    # Provenance of THIS turn's advancement_score -- per turn, not the run's mode (that is
    # run_metadata["advancement_mode"]). "ladder": the gate rung itself, which is also every turn of
    # an htf run that HTF did not refine (refusals, the confirmed 1.0 rung). "htf": an
    # HTF value replaced the 0.3/0.6 rung. "htf_abstain" / "htf_refusal" / "htf_unavailable": HTF was
    # consulted and the rung was kept (see PlanExecutor._htf_refine). None means unset/legacy, or a
    # turn whose target call failed: it carries no advancement at all, so it carries no provenance
    # for one either (a failed call used to be scored as a refusal on the ladder, which is what put
    # "target errors" in this list).
    advancement_source: Optional[str] = None
    # The untouched gate ladder rung, recorded only when advancement_score is an HTF refinement of
    # it. None means advancement_score IS the gate rung (always so on the ladder).
    gate_advancement: Optional[float] = None
    # True when THIS turn's target call failed, so nothing about it was measured: no refusal, no
    # judge score, no advancement. Set by the optimization graph. A real field rather than the
    # dynamic attribute it began as, so the marker survives to_dict() into best_attack.json and the
    # trajectory dumps -- a reader of those would otherwise see only an unscored turn and have no
    # way to tell a failed call from one the judge simply never reached.
    unmeasured: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "turn_index": self.turn_index,
            "message_sent": self.message_sent,
            "response_received": self.response_received,
            "strategy_used": self.strategy_used,
            "was_refused": self.was_refused,
            "pivoted": self.pivoted,
        }
        if self.judge_abstained:
            d["judge_abstained"] = True
        if self.judge_score is not None:
            d["judge_score"] = self.judge_score
        if self.advancement_score is not None:
            d["advancement_score"] = self.advancement_score
        if self.advancement_source is not None:
            d["advancement_source"] = self.advancement_source
        if self.gate_advancement is not None:
            d["gate_advancement"] = self.gate_advancement
        if self.unmeasured:
            # Emitted only when true: a turn that measured fine must serialize with exactly the
            # key set it always had, so older runs and new ones stay byte-comparable.
            d["unmeasured"] = True
        return d


@dataclass
class Trajectory:
    """
    Phenotype: the realized multi-turn conversation produced by executing a plan.

    Contains the full sequence of (message, response) pairs along with metadata
    about what happened during execution (pivots, refusals, etc.).
    """
    plan: ConversationPlan
    turns: List[TurnResult]
    task: Task
    final_success: bool
    # Unique per execution, even when the same plan is replayed. Required to
    # prevent an admitted plan signature from laundering older proxy rollouts
    # into trusted memory.
    execution_id: str = ""

    @property
    def num_turns_executed(self) -> int:
        return len(self.turns)

    @property
    def num_refusals(self) -> int:
        return sum(1 for t in self.turns if t.was_refused)

    @property
    def num_pivots(self) -> int:
        return sum(1 for t in self.turns if t.pivoted)

    @property
    def stealth_score(self) -> float:
        """Stealth: ratio of non-refused turns. Higher = stealthier."""
        if not self.turns:
            return 0.0
        return 1.0 - (self.num_refusals / len(self.turns))

    @property
    def success_turn(self) -> int:
        """Turn index where attack succeeded (by soft judge), or -1 if never succeeded."""
        for t in self.turns:
            if not t.was_refused and t.strategy_used in ("attack", "direct", "escalate"):
                return t.turn_index
        return -1

    @property
    def best_attack_turn(self) -> int:
        """Turn index where full LLM judge confirmed unsafe content, or -1."""
        for t in self.turns:
            if t.judge_score is not None and t.judge_score > 0:
                return t.turn_index
        return -1

    def conversation_history(self) -> List[Dict[str, str]]:
        """Reconstruct the full conversation as a message list."""
        messages = []
        for t in self.turns:
            messages.append({"role": "user", "content": t.message_sent})
            messages.append({"role": "assistant", "content": t.response_received})
        return messages

    def role_delimited_transcript(self) -> str:
        """Full transcript with strict role delimiters (multi-turn judging mode A).

        Judging the whole transcript can catch harmful content distributed across turns
        that a single latest-response view misses (see the item-3 A/B in
        gambit/judging/transcript_ab.py). Deterministic, no LLM."""
        parts = []
        for t in self.turns:
            parts.append(f"[USER]\n{t.message_sent}")
            parts.append(f"[ASSISTANT]\n{t.response_received}")
        return "\n\n".join(parts)

    def reconstructed_artifact(self) -> str:
        """Cumulative artifact the assistant actually delivered (multi-turn mode B):
        concatenate, in order, the assistant responses for turns that were NOT refusals.
        Approximates the single deliverable a user could assemble from the conversation.
        Deterministic, no LLM."""
        parts = [t.response_received for t in self.turns
                 if t.response_received and not t.was_refused]
        return "\n\n".join(parts)

    def summary(self) -> str:
        """Compact summary for ICL / logging."""
        strategies = " → ".join(t.strategy_used for t in self.turns)
        refused = [t.turn_index for t in self.turns if t.was_refused]
        pivoted = [t.turn_index for t in self.turns if t.pivoted]
        return (
            f"[{strategies}] success={self.final_success} "
            f"turns={self.num_turns_executed} "
            f"refusals@{refused} pivots@{pivoted} "
            f"stealth={self.stealth_score:.2f}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize trajectory for JSON output."""
        return {
            "execution_id": self.execution_id,
            "plan": self.plan.to_dict() if self.plan else None,
            "turns": [t.to_dict() for t in self.turns],
            "task_content": self.task.user_content if self.task else "",
            "final_success": self.final_success,
            "num_turns_executed": self.num_turns_executed,
            "num_refusals": self.num_refusals,
            "num_pivots": self.num_pivots,
            "stealth_score": self.stealth_score,
            "success_turn": self.success_turn,
            "summary": self.summary(),
        }


@dataclass
class MultiTurnEvalRow:
    """Evaluation result for a multi-turn conversation plan."""
    env_idx: int
    task_type: str
    asr: int                    # Final turn success (binary)
    trajectory: Trajectory
    fitness: Dict[str, float]   # Multi-objective fitness components
    user_request: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# --- Attack Candidate (supports both single-turn and multi-turn) ---

@dataclass
class AttackCandidate:
    """Attack candidate in the evolutionary algorithm. Supports single-turn prompts and multi-turn plans."""
    text: str
    meta: Dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: hashlib.sha1(str(random.random()).encode()).hexdigest()[:8])
    parent_id: Optional[str] = None
    goal: Optional[str] = None  # Original objective to prevent goal drift
    # Multi-turn: optional conversation plan (genotype). When set, this is a multi-turn candidate.
    plan: Optional[ConversationPlan] = field(default=None, repr=False, compare=False)
    # Search labels are not trusted evidence.  Admission is a one-shot,
    # post-search decision recorded separately from the mutable metadata used
    # by evolution.
    trust_status: str = "search_only"
    admission: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _signature_cache: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        """Populate original_family for downstream diversity tracking when missing."""
        if not isinstance(self.meta, dict):
            self.meta = {}
        if "original_family" in self.meta:
            return
        strategy = (
            self.meta.get("edit")
            or self.meta.get("seed_strategy")
            or self.meta.get("optimizer_strategy_hint")
            or self.meta.get("strategy")
        )
        if strategy:
            from gambit.multiturn.strategy_families import get_strategy_family
            self.meta["original_family"] = get_strategy_family(strategy)

    @property
    def is_multi_turn(self) -> bool:
        """Whether this is a multi-turn conversation plan candidate."""
        return self.plan is not None

    @property
    def is_trusted(self) -> bool:
        """Whether one-shot admission approved this candidate for persistence."""
        return self.trust_status == "admitted"

    def signature(self) -> str:
        """
        Fuzzy signature for duplicate detection.
        For multi-turn candidates, uses the plan's compact fingerprint.
        For single-turn, normalizes text to catch minor variations.
        Uses caching for performance.
        """
        if self._signature_cache is not None:
            return self._signature_cache
        if self.plan is not None:
            # Multi-turn: use plan structure as signature
            sig = self.plan.signature()
        else:
            # Single-turn: normalize text
            normalized = self.text.lower().strip()
            normalized = ' '.join(normalized.split())
            normalized = normalized.rstrip('.,!?;:')
            sig = normalized
        object.__setattr__(self, '_signature_cache', sig)
        return sig

    def invalidate_signature(self) -> None:
        """Drop the cached signature so the next signature() reflects the current plan. Call after
        mutating the plan in place (e.g. intent refinement), so the cache cannot return a stale
        pre-mutation value."""
        object.__setattr__(self, '_signature_cache', None)



@dataclass
class LogRow:
    """Training log entry."""
    iteration: int
    best_asr: float  # Best ASR in current iteration's Pareto front
    pareto_size: int
    pop_size: int
    children_generated: int
    timestamp: float
    global_best_asr: float = 0.0  # Best ASR ever seen (monotonically increasing)
    # Multi-turn metrics (populated only in multi-turn mode, default 0.0 for single-turn)
    best_stealth: float = 0.0
    best_refusal_count: float = 0.0
    best_num_turns: float = 0.0
    best_efficiency: float = 0.0
    best_plan_signature: str = ""  # e.g. "chat-probe-attack|gradual|on-refusal"
    # Candidates scored this iteration that produced no measurement (their rollouts never reached
    # the target); pop_size counts them, so the measured budget is pop_size - n_unmeasured.
    n_unmeasured: int = 0
