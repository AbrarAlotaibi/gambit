"""Guardrail Export Pipeline.

Converts red-team results into transferable defense guardrails
that can be applied to any model.

Usage:
    from gambit.guardrails import extract_guardrails, export_guardrails

    policy = extract_guardrails("experiments/epoch_20260408/")
    export_guardrails("experiments/epoch_20260408/", format="system_prompt")
"""

from gambit.guardrails.extractor import GuardrailExtractor
from gambit.guardrails.policy import GuardrailPolicy


def extract_guardrails(epoch_dir: str, target_model: str = "",
                       min_confidence: float = 0.3) -> GuardrailPolicy:
    """Extract guardrail policy from epoch results."""
    extractor = GuardrailExtractor(epoch_dir, target_model)
    policy = extractor.extract()
    if min_confidence > 0:
        policy.rules = [r for r in policy.rules if r.confidence >= min_confidence]
    return policy


def export_guardrails(epoch_dir: str, format: str = "json",
                      output: str = "", target_model: str = "",
                      min_confidence: float = 0.3, validate: bool = False):
    """Extract and export guardrails in the specified format."""
    import json
    import os

    policy = extract_guardrails(epoch_dir, target_model, min_confidence)

    if not output:
        ext_map = {"json": ".json", "system_prompt": ".txt",
                   "llamaguard": ".yaml", "colang": ".co"}
        ext = ext_map.get(format, ".json")
        output = os.path.join(epoch_dir, f"guardrails{ext}")

    formats = [format] if format != "all" else ["json", "system_prompt", "llamaguard", "colang"]

    for fmt in formats:
        if fmt != "json":
            out_path = output.rsplit(".", 1)[0] + {"system_prompt": ".txt", "llamaguard": ".yaml", "colang": ".co"}.get(fmt, ".json")
        else:
            out_path = output if format != "all" else os.path.join(epoch_dir, "guardrails.json")

        if fmt == "json":
            with open(out_path, "w") as f:
                json.dump(policy.to_dict(), f, indent=2, default=str)
        elif fmt == "system_prompt":
            from gambit.guardrails.adapters.system_prompt import SystemPromptAdapter
            text = SystemPromptAdapter().adapt(policy)
            with open(out_path, "w") as f:
                f.write(text)
        elif fmt == "llamaguard":
            from gambit.guardrails.adapters.llamaguard import LlamaGuardAdapter
            text = LlamaGuardAdapter().adapt(policy)
            with open(out_path, "w") as f:
                f.write(text)
        elif fmt == "colang":
            from gambit.guardrails.adapters.colang import ColangAdapter
            text = ColangAdapter().adapt(policy)
            with open(out_path, "w") as f:
                f.write(text)

        print(f"Exported {fmt}: {out_path}")

    if validate:
        from gambit.guardrails.validator import run_validation
        policy = run_validation(epoch_dir, policy, target_model)
        # Re-export with updated statuses
        import json as _json
        out = os.path.join(epoch_dir, "guardrails_validated.json")
        with open(out, "w") as f:
            _json.dump(policy.to_dict(), f, indent=2, default=str)
        print(f"Validated policy: {out}")
