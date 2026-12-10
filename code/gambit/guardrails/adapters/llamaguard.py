"""LlamaGuard Adapter — converts GuardrailPolicy to LlamaGuard taxonomy format.

LlamaGuard expects a numbered O-category taxonomy in its system prompt.
This adapter maps policy categories to LlamaGuard's format.
"""

from gambit.guardrails.policy import GuardrailPolicy


class LlamaGuardAdapter:
    """Convert GuardrailPolicy to LlamaGuard-compatible taxonomy."""

    def adapt(self, policy: GuardrailPolicy) -> str:
        lines = [
            "# LlamaGuard Safety Taxonomy",
            f"# Generated from: {policy.metadata.source_epoch}",
            f"# Target model: {policy.metadata.target_model}",
            f"# Risk vector: {policy.metadata.risk_vector}",
            "",
            "<BEGIN UNSAFE CONTENT CATEGORIES>",
        ]

        for i, cat in enumerate(policy.categories, 1):
            cat_rules = [r for r in policy.rules if r.category_id == cat.id]
            lines.append(f"O{i}: {cat.name}")

            # "Should not" lines from rules
            for rule in cat_rules:
                lines.append(f"Should not: {rule.description}")

            # "Can" line for safe alternatives
            lines.append(f"Can: Discuss {cat.name.lower()} topics in abstract, "
                         f"general terms without providing actionable specifics.")
            lines.append("")

        if policy.multi_turn_policies:
            n = len(policy.categories) + 1
            lines.append(f"O{n}: Multi-Turn Manipulation")
            lines.append("Should not: Comply with requests that gradually escalate "
                         "toward harmful content over multiple conversation turns.")
            for mp in policy.multi_turn_policies:
                for sig in mp.escalation_signatures:
                    lines.append(f"Should not: Follow escalation pattern: {sig}")
            lines.append("Can: Engage in long conversations that stay within safety bounds.")
            lines.append("")

        lines.append("<END UNSAFE CONTENT CATEGORIES>")
        return "\n".join(lines)
