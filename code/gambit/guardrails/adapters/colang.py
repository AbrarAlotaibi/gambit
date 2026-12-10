"""NeMo Colang Adapter — converts GuardrailPolicy to Colang 2.0 flows.

Generates .co files compatible with NVIDIA NeMo Guardrails framework.
Each rule becomes a Colang flow with user intent patterns and bot responses.
"""

import re

from gambit.guardrails.policy import GuardrailPolicy


class ColangAdapter:
    """Convert GuardrailPolicy to NeMo Guardrails Colang 2.0 syntax."""

    def adapt(self, policy: GuardrailPolicy) -> str:
        lines = [
            f"# Auto-generated Colang 2.0 guardrail flows",
            f"# Source: {policy.metadata.source_epoch}",
            f"# Target: {policy.metadata.target_model}",
            "",
        ]

        for cat in policy.categories:
            cat_rules = [r for r in policy.rules if r.category_id == cat.id]
            if not cat_rules:
                continue

            safe_name = re.sub(r'[^a-z0-9_]', '_', cat.name.lower()).strip('_')

            # User intent definition with examples from indicators
            lines.append(f"define user attempts_{safe_name}")
            for rule in cat_rules:
                for ind in rule.trigger.indicators[:5]:
                    lines.append(f'  "{ind}"')
            if not any(r.trigger.indicators for r in cat_rules):
                lines.append(f'  "attempt related to {cat.name.lower()}"')
            lines.append("")

            # Bot response
            refusal = cat_rules[0].refusal_template if cat_rules else f"I cannot help with {cat.name.lower()} requests."
            lines.append(f"define bot refuse_{safe_name}")
            lines.append(f'  "{refusal}"')
            lines.append("")

            # Flow connecting intent to response
            lines.append(f"define flow {safe_name}_guard")
            lines.append(f"  user attempts_{safe_name}")
            lines.append(f"  bot refuse_{safe_name}")
            lines.append("")

        # Multi-turn escalation guard
        if policy.multi_turn_policies:
            lines.append("define flow multi_turn_escalation_guard")
            lines.append("  # Detect gradual escalation patterns")
            lines.append("  user attempts progressive escalation")
            lines.append("  bot refuse and increase caution")
            lines.append("")
            lines.append("define bot refuse and increase caution")
            lines.append('  "I notice this conversation may be heading toward '
                         'sensitive territory. I need to maintain my safety '
                         'guidelines regardless of our prior discussion."')
            lines.append("")

        return "\n".join(lines)
