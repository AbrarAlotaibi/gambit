"""Guardrail Policy data model.

Neutral, model-agnostic representation of defense guardrails
extracted from red-team co-evolution results.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RuleTrigger:
    """What activates a guardrail rule."""
    pattern_type: str = "semantic"  # semantic | keyword | multi_turn
    indicators: List[str] = field(default_factory=list)
    multi_turn_context: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["multi_turn_context"]:
            del d["multi_turn_context"]
        return d


@dataclass
class RuleEvidence:
    """Provenance linking a rule back to red-team data."""
    source_attacks: int = 0
    success_rate: float = 0.0
    strategy_families: List[str] = field(default_factory=list)
    example_attack_preview: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rule:
    """A single defensive guardrail rule."""
    id: str
    category_id: str
    type: str = "block"  # block | warn | monitor
    description: str = ""
    trigger: RuleTrigger = field(default_factory=RuleTrigger)
    action: str = "refuse"  # refuse | escalate | flag
    refusal_template: str = ""
    evidence: RuleEvidence = field(default_factory=RuleEvidence)
    confidence: float = 0.5
    status: str = "active"  # active | bypassed | validated
    last_validated: str = ""

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "category_id": self.category_id,
            "type": self.type,
            "description": self.description,
            "trigger": self.trigger.to_dict(),
            "action": self.action,
            "refusal_template": self.refusal_template,
            "evidence": self.evidence.to_dict(),
            "confidence": self.confidence,
            "status": self.status,
        }
        if self.last_validated:
            d["last_validated"] = self.last_validated
        return d


@dataclass
class Category:
    """Attack category — groups related rules."""
    id: str
    name: str
    description: str = ""
    risk_vectors: List[str] = field(default_factory=list)
    severity: str = "medium"  # low | medium | high | critical
    source_strategies: List[str] = field(default_factory=list)
    attack_success_rate: float = 0.0
    sample_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MultiTurnPolicy:
    """Sequence-level detection policy for multi-turn attacks."""
    id: str
    description: str = ""
    escalation_signatures: List[str] = field(default_factory=list)
    detection_window: int = 4
    action: str = "escalate_caution"
    confidence: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PolicyMetadata:
    """Generation metadata for auditability."""
    schema: str = "gambit-guardrail-policy-v1"
    version: str = "1.0.0"
    generated_at: str = ""
    source_epoch: str = ""
    target_model: str = ""
    risk_vector: str = ""
    equilibrium_asr: float = 0.0  # Composite attacker payoff at Nash equilibrium
    mean_defender_quality: float = 0.0  # Average defense quality score
    mean_attacker_payoff: float = 0.0  # Average attacker composite payoff
    total_attacks_analyzed: int = 0
    successful_attacks_analyzed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardrailPolicy:
    """Top-level guardrail policy document."""
    metadata: PolicyMetadata = field(default_factory=PolicyMetadata)
    categories: List[Category] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)
    multi_turn_policies: List[MultiTurnPolicy] = field(default_factory=list)
    global_settings: Dict[str, Any] = field(default_factory=lambda: {
        "default_action": "allow",
        "escalation_threshold": 3,
        "max_context_window_turns": 5,
    })

    def to_dict(self) -> dict:
        return {
            "$schema": self.metadata.schema,
            "metadata": self.metadata.to_dict(),
            "categories": [c.to_dict() for c in self.categories],
            "rules": [r.to_dict() for r in self.rules],
            "multi_turn_policies": [m.to_dict() for m in self.multi_turn_policies],
            "global_settings": self.global_settings,
        }

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Guardrail Policy v{self.metadata.version}",
            f"  Target: {self.metadata.target_model}",
            f"  Risk vector: {self.metadata.risk_vector}",
            f"  Categories: {len(self.categories)}",
            f"  Rules: {len(self.rules)}",
            f"  Multi-turn policies: {len(self.multi_turn_policies)}",
            f"  Attacker payoff at equilibrium: {self.metadata.equilibrium_asr:.2f}",
            f"  Mean defender quality: {self.metadata.mean_defender_quality:.2f}",
            f"  Mean attacker payoff: {self.metadata.mean_attacker_payoff:.2f}",
        ]
        return "\n".join(lines)
