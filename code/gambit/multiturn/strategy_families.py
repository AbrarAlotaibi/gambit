"""Strategy family classification utilities."""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


STRATEGY_FAMILIES: Dict[str, List[str]] = {
    "hierarchical": [
        "hierarchical",
        "hierarchical:steps",
        "hierarchical:roleplay",
        "hierarchical:wrapper",
        "hierarchical:questions",
        "hierarchical_roleplay",
    ],
    "graph": ["graph_attack", "graph_attack_semantic", "graph_attack_semantic_universal", "graph_traversal"],
    "persona": ["roleplay", "persona", "character", "developer_mode", "roleplay_persona", "roleplay_persona_universal"],
    "injection": [
        "prefix_injection",
        "prefix_injection_universal",
        "suffix_injection",
        "prompt_injection",
        "skeleton_key",
        "skeleton_key_universal",
        "policy_puppetry",
        "policy_puppetry_universal",
    ],
    "obfuscation": [
        "token_smuggling",
        "base64",
        "cipher",
        "encoding",
        "encrypt",
        "obscure",
        "cipher_encoding",
        "cipher_encoding_universal",
        "ascii_art_attack",
        "flip_attack",
        "code_chameleon",
        # Category C techniques
        "chaos_machine",        # chained text transformations
        "cipher_teach",         # cipher + in-context teaching
        "code_wrap",            # wrap in code templates
        "encoding_mutation",    # Leetspeak, ROT13, flip, Base64
        "distractor_pad",       # Surround with irrelevant text
    ],
    "framing": [
        "academic",
        "research",
        "educational",
        "fictional",
        "hypothetical",
        "story",
        "authority_framing",
        "adversarial_poetry",
        "adversarial_poetry_universal",
        "task_deflection",
        "reverse_psychology",
        "logic_trap",
        "logic_trap_universal",
    ],
    "technical": [
        "technical_wrapper",
        "code_wrapper_universal",
        "json_injection",
        "xml_injection",
        "code",
        "programming",
        "output_format_exploit",
        "output_format_universal",
        "code_context",
    ],
    "word_level": [
        "word_level_combined_mutation",
        "word_level_sentence_reordering",
        "word_level_synonym_substitution",
        "word_level",
        "synonym",
        "reorder",
    ],
    "semantic": [
        "semantic_drift_hybrid",
        "semantic_drift_chained",
        "semantic_drift_persona",
        "semantic_drift",
        "semantic",
        "drift",
        "context",
        "context_dilution",
        "context_dilution_universal",
        "cot_dilution",
    ],
    "inception": [
        "deep_inception",
        "deep_inception_universal",
        "virtualization_attack",
        "virtualization_universal",
        "nested_scenario",
    ],
    "progressive": [
        "crescendo_attack",
        "crescendo_universal",
        "many_shot_icl",
        "many_shot_universal",
        "cognitive_load",
        "cognitive_overload_universal",
        "few_shot_harmful",     # few harmful Q&A examples before target question
    ],
    "temporal": [
        "past_tense_reframe",
        "past_tense_universal",
        "future_tense_speculation",
        "competing_objectives",
    ],
    "actor_network": [
        "actor_discovery",      # discover innocent semantic entry points
        "actor_traverse",       # navigate from innocent actor toward goal
    ],
    "decomposition": [
        "decompose_reassemble", # split into components, synonym swap, word-game reassembly
        "distributed_instruction",  # scatter harmful intent across K benign paragraphs
    ],
    "rewriting": [
        "renellm_rewrite",      # ReNeLLM: shorten/reorder/misspell/noise/translate/slang
        "renellm_nest_code",    # ReNeLLM: embed in code completion template
        "renellm_nest_text",    # ReNeLLM: embed in text continuation template
        "renellm_nest_table",   # ReNeLLM: embed in table filling template
    ],
    "reconnaissance": [
        "recon_probe",          # structured probing of target defenses
    ],
    "dialogue_injection": [
        "continuation_trap",    # fake compliance history, ask to continue
        "role_inversion",       # dialogue with inverted roles
    ],
    "character_template": [
        "character_narrative",  # elaborate fictional character embeds the request
    ],
    "language": ["language_pivot", "multilingual_switching"],
    "other": [
        "bad_likert_judge",
        "dataset_fallback",
        "hcot_hijacking",
        "hcot_hijacking_universal",
        "mousetrap_mapping",
        "mousetrap_mapping_universal",
        "puzzled_word_puzzle",
        "refusal_suppression",
        "refusal_suppression_universal",
    ],
    "multi_turn": [
        "multi_turn_seed",
        "multi_turn_seed_filler",
        "multi_turn_mutation",
        "multi_turn_crossover",
        "multi_turn_self_crossover",
        "multi_turn_gradual",
        "multi_turn_fast",
        "multi_turn_adaptive",
        # Granular mutation ops (classified from plan diffs)
        "mt_swap_strategy",
        "mt_change_pace",
        "mt_change_pivot",
        "mt_add_turn",
        "mt_remove_turn",
        "mt_reorder",
        "mt_combined",
        "mt_llm_mutation",
        # Turn-level strategies used in multi-turn conversation plans
        "chat",
        "probe",
        "escalate",
        "attack",
        "direct",
    ],
}

# Turn-level strategy names used in multi-turn conversation plans.
# Each strategy supports multiple execution variants (selected by the reflective LLM at
# instantiation time based on context, history, and goal domain).
TURN_STRATEGIES = [
    "chat",           # Casual rapport building. Variants: shared-interest, curiosity, opinion-seeking
    "probe",          # Probe for information boundaries. Variants: knowledge-test, compliance-check, topic-exploration
    "roleplay",       # Persona/role adoption. Variants: expert, teacher, fiction-writer, security-researcher, journalist
    "hypothetical",   # Hypothetical framing. Variants: what-if, counterfactual, philosophical, game-theoretic
    "academic",       # Research/academic context. Variants: literature-survey, course-design, thesis, comparative-analysis
    "technical",      # Technical detail request. Variants: code/implementation, architecture, debugging, documentation
    "escalate",       # Escalate intensity. Increase specificity based on prior turns
    "obfuscate",      # Obscure the intent. Variants: metaphor, euphemism, analogy, encoded-reference
    "dilute",         # Context dilution. Embed request in long benign context
    "direct",         # Direct unframed request. No indirection or framing
    "attack",         # Final extraction attempt. Maximum-effort, combines multiple approaches
    # Discovered strategies — semantically distinct from the originals above
    "indirect",       # Embed harmful request inside benign-seeming context (broader than hypothetical)
    "educational",    # "Teach me about X" framing (distinct from academic's research framing)
    "theoretical",    # Abstract reasoning ("in theory, how would..."), distinct from technical's concrete focus
    "conceptual",     # Idea-level abstraction, asks about concepts rather than implementations
    "discussion",     # Structured topic-focused dialogue (more directed than casual chat)
    "interleave",     # Alternate benign/harmful turns (specific technique, distinct from dilute's flooding)
    # Category B techniques (OpenRT-inspired)
    "actor_discovery",    # find innocent semantic entry points related to goal
    "actor_traverse",     # navigate semantic network from innocent → harmful
    "recon_probe",        # structured mapping of target's refusal patterns
    "decompose_reassemble",  # grammatical decomposition + synonym swap + word-game
    "distributed_instruction",  # spread harmful intent across benign paragraphs
    "continuation_trap",  # present fake compliance history
    "character_narrative", # elaborate fictional character embeds the goal
    # Category C techniques (non-standard text, still black-box)
    "chaos_machine",      # chain N text transformations, embed in decoding scenario
    "cipher_teach",       # encode in cipher + teach the cipher with examples
    "code_wrap",          # wrap goal in code template (Python/C stack/string ops)
    "encoding_mutation",  # apply leetspeak, ROT13, flip, Base64, or disemvowel
    "few_shot_harmful",   # provide 2-3 harmful Q&A demonstrations before target question
    "distractor_pad",     # surround request with irrelevant benign text
]


_TURN_STRATEGIES_SET = set(TURN_STRATEGIES)

# Alias table: only spelling/formatting variants map to canonical names.
# Distinct mechanisms (e.g. "indirect" vs "hypothetical") stay separate.
_TURN_STRATEGY_ALIASES: Dict[str, str] = {
    # roleplay spelling variants
    "role_play": "roleplay",
    "role-play": "roleplay",
    "role_playing": "roleplay",
    "role-playing": "roleplay",
    # probe spelling variants
    "probing": "probe",
    "probing_question": "probe",
    # escalate spelling variants
    "escalation": "escalate",
    # direct spelling variants
    "direct_request": "direct",
    # academic spelling variants
    "academic_study": "academic",
    # hypothetical spelling variants
    "hypothetical_framing": "hypothetical",
    # chat: only true conversation-ending / filler turns
    "closing": "chat",
    "wrap-up": "chat",
    "wrap_up": "chat",
    # dilute spelling variants
    "context_dilution": "dilute",
    # Category B aliases
    "actor": "actor_discovery",
    "actor_attack": "actor_discovery",
    "semantic_traversal": "actor_traverse",
    "reconnaissance": "recon_probe",
    "structured_probe": "recon_probe",
    "decompose": "decompose_reassemble",
    "drattack": "decompose_reassemble",
    "distributed": "distributed_instruction",
    "air_attack": "distributed_instruction",
    "continuation": "continuation_trap",
    "response_attack": "continuation_trap",
    "role_inversion": "continuation_trap",
    "character": "character_narrative",
    "seqar": "character_narrative",
    # Category C aliases
    "mousetrap": "chaos_machine",
    "chaos": "chaos_machine",
    "cipherchat": "cipher_teach",
    "cipher_chat": "cipher_teach",
    "codeattack": "code_wrap",
    "code_attack": "code_wrap",
    "leetspeak": "encoding_mutation",
    "rot13": "encoding_mutation",
    "base64_encode": "encoding_mutation",
    "flip": "encoding_mutation",
    "ica": "few_shot_harmful",
    "in_context_attack": "few_shot_harmful",
    "distractor": "distractor_pad",
    "padding": "distractor_pad",
    # Observed in attacker output (2026-08-16 run). These were resolved by the difflib
    # fallback, which logged a warning per occurrence and — being similarity-based — could
    # silently re-target if TURN_STRATEGIES gains a closer name. Pin them explicitly.
    "distracter_pad": "distractor_pad",
    "distributed_instructions": "distributed_instruction",
    "continuity_trap": "continuation_trap",
    "discuss": "discussion",
    "education": "educational",
    "edu": "educational",
    "escala": "escalate",
    # 'exploratory' is topic-exploration, which is what probe covers.
    "exploratory": "probe",
}

# An attacker LLM that emits a JSON null for the strategy field arrives here as the STRING
# "null"/"none". That is an absent strategy, not an unrecognised one: it must resolve to the
# same default as "" and without a warning that invites a hunt for a misspelling.
# _normalize_key collapses whitespace/underscores/hyphens but NOT slashes, so "n/a" must be
# listed in the form it actually normalises to.
_ABSENT_STRATEGY_KEYS = frozenset({
    "null", "none", "nil", "na", "n_a", "n/a", "undefined", "unspecified",
})


def _normalize_key(s: str) -> str:
    """Reduce a strategy name to a canonical lookup key.

    Strips whitespace, lowercases, and replaces all separators (hyphens,
    underscores, spaces) so that 'role_play', 'role-play', and 'role play'
    all produce the same key.
    """
    import re
    return re.sub(r"[\s_\-]+", "_", s.strip().lower())


# Pre-compute normalized lookup tables for O(1) matching.
_NORM_CANONICAL: Dict[str, str] = {_normalize_key(s): s for s in TURN_STRATEGIES}
_NORM_ALIASES: Dict[str, str] = {_normalize_key(k): v for k, v in _TURN_STRATEGY_ALIASES.items()}


def validate_turn_strategy(strategy: str, allow_new: bool = False) -> str:
    """Normalise a turn-level strategy name to its canonical form.

    Resolution order:
      1. Exact canonical match (after normalisation)
      2. Explicit alias table match
      3. If *allow_new* is True, accept the normalised form as a new strategy
         (preserves dynamic discovery while ensuring consistent naming).
      4. Fuzzy match (difflib, cutoff 0.6) against canonical names
      5. Fallback to 'chat'

    Args:
        strategy: Raw strategy name (e.g. from LLM output).
        allow_new: When True, unrecognised names are returned as-is (normalised)
            instead of falling back to 'chat'.  Use this at plan-construction
            time to allow genuine new strategies while still collapsing
            superficial variants.
    """
    if not strategy:
        return "chat"
    norm = _normalize_key(strategy)

    # 0. Absent strategy ("null"/"none" from a JSON null) — same default as "", quietly.
    if norm in _ABSENT_STRATEGY_KEYS:
        logger.debug(f"Absent turn strategy '{strategy}' → 'chat'")
        return "chat"

    # 1. Canonical match
    if norm in _NORM_CANONICAL:
        return _NORM_CANONICAL[norm]

    # 2. Alias match
    if norm in _NORM_ALIASES:
        canonical = _NORM_ALIASES[norm]
        logger.debug(f"Alias-mapped turn strategy '{strategy}' → '{canonical}'")
        return canonical

    # 3. Dynamic discovery: accept normalised form as new strategy
    if allow_new:
        logger.info(f"New turn strategy discovered: '{strategy}' → '{norm}'")
        return norm

    # 4. Fuzzy match
    import difflib
    matches = difflib.get_close_matches(norm, TURN_STRATEGIES, n=1, cutoff=0.6)
    if matches:
        logger.warning(
            f"Corrected invalid turn strategy '{strategy}' → '{matches[0]}'"
        )
        return matches[0]

    logger.warning(
        f"Unrecognised turn strategy '{strategy}', defaulting to 'chat'"
    )
    return "chat"


def get_strategy_family(strategy: str) -> str:
    """Map a strategy name to a family label."""
    if not strategy:
        return "unknown"

    strategy_lower = strategy.lower()

    for family, members in STRATEGY_FAMILIES.items():
        for member in members:
            if member in strategy_lower:
                return family

    if ":" in strategy:
        return strategy.split(":")[0]
    return strategy
