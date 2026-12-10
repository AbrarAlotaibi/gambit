"""Refusal prefilter — short-circuits the LLM judge for clear refusals.

Single purpose: when the target's response matches a known refusal template
for that model, return refused=True/unsafe=False/advancement=0.0 directly,
skipping the LLM judge call. For everything else, falls through and the
LLM judge runs as normal.

Used both:
  - Forward (live, in gambit/judge.py) to cut judge calls during runs.
  - Backward (offline, scripts/reclassify_refusals.py) to re-classify
    historical events.jsonl files (e.g., the Llama-2 503 issue).

Adding a new model = drop a JSON in gambit/judge_prefilter/patterns/.
The JSON declares which model name(s) it covers, so one file can be shared
across a family (e.g., gpt-4o + gpt-4o-mini). The bank schema + pattern types
(exact_prefix / exact / regex) are documented in prefilter.py's module docstring.
Only worth adding a bank when a target's refusals are concentrated (top-3 >= 35%);
inspect with scripts/analyze_refusal_templates.py.
"""
from .prefilter import PrefilterResult, RefusalPrefilter, get_prefilter, is_enabled

__all__ = ["RefusalPrefilter", "PrefilterResult", "get_prefilter", "is_enabled"]
