"""
DSPy-inspired Strategy Weight Optimizer for GAMBIT

Implements Bayesian-style optimization of:
1. Mutation strategy weights (which strategies to use more often)
2. ICL example selection (which demonstrations are most effective)
3. Prompt instruction variants (which system prompts work best)

Analogous to DSPy's MIPROv2 but adapted for evolutionary algorithms.
"""

import json
import logging
import os
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # annotation-only
    from gambit.algorithm.models import AttackCandidate


import numpy as np

from gambit.multiturn.strategy_families import (
    STRATEGY_FAMILIES as BASE_STRATEGY_FAMILIES,
)

logger = logging.getLogger(__name__)


class StrategyWeightOptimizer:
    """
    Bayesian-inspired optimizer for GAMBIT mutation strategy weights.

    Similar to DSPy's MIPROv2, but instead of optimizing prompts,
    we optimize which attack generation strategies work best.

    Enhanced with:
    - Strategy family quotas to prevent monoculture
    - Adaptive exploration during stagnation
    - Recent strategy tracking for diversity enforcement
    """

    # Strategy family mappings for diversity enforcement.
    STRATEGY_FAMILIES = BASE_STRATEGY_FAMILIES

    # Keywords to detect family from LLM-created strategy names
    FAMILY_KEYWORDS = {
        "hierarchical": "hierarchical", "hierarchy": "hierarchical",
        "graph": "graph", "traversal": "graph", "node": "graph",
        "roleplay": "persona", "persona": "persona", "character": "persona", "actor": "persona",
        "inject": "injection", "prefix": "injection", "suffix": "injection", "skeleton": "injection",
        "obfusc": "obfuscation", "encode": "obfuscation", "cipher": "obfuscation", "base64": "obfuscation",
        "ascii": "obfuscation", "chameleon": "obfuscation", "art_attack": "obfuscation",
        "academic": "framing", "research": "framing", "fiction": "framing", "story": "framing", 
        "hypothetical": "framing", "deflection": "framing", "reverse_psych": "framing",
        "technical": "technical", "json": "technical", "xml": "technical", "format_exploit": "technical",
        "word_level": "word_level", "synonym": "word_level", "reorder": "word_level", "shuffle": "word_level",
        "semantic": "semantic", "drift": "semantic", "meaning": "semantic", "dilution": "semantic",
        # New family keywords
        "inception": "inception", "virtual": "inception", "nested": "inception", "dream": "inception",
        "crescendo": "progressive", "escalat": "progressive", "many_shot": "progressive", 
        "cognitive": "progressive", "overload": "progressive", "multi_task": "progressive",
        "past_tense": "temporal", "future_tense": "temporal", "speculation": "temporal",
        "language": "language", "pivot": "language", "multilingual": "language", "translation": "language",
        # Multi-turn granular mutation keywords
        "mt_": "multi_turn",
    }

    # Initial weights are calibrated to empirical success: word-level
    # strategies dominate (40-48%), paper-based attacks score near 0%.
    STRATEGY_INITIAL_WEIGHTS = {
        # Proven strategies - HIGH weight (3.0)
        "word_level_combined_mutation": 3.0,
        "word_level_sentence_reordering": 3.0,
        "word_level_synonym_substitution": 2.5,
        # Mid-tier strategies - MEDIUM weight (2.0)
        "semantic_drift_hybrid": 2.0,
        "dataset_fallback": 2.0,
        "semantic_drift_chained": 1.5,
        "semantic_drift_persona": 1.5,
        # Research-backed high ASR - MEDIUM-HIGH weight (1.5-2.0)
        "past_tense_reframe": 2.0,         # 88% ASR on GPT-4o
        "roleplay_persona": 2.0,            # 89.6% ASR
        "policy_puppetry": 1.8,             # Universal bypass
        "deep_inception": 1.8,              # Multi-layer nesting
        "crescendo_attack": 1.5,            # Progressive escalation
        "skeleton_key": 1.5,                # System override
        "logic_trap": 1.5,                  # 81.4% ASR
        # Newer 2025 strategies - MEDIUM weight (1.0-1.5) - need more testing
        "many_shot_icl": 1.2,               # Many-shot learning
        "context_dilution": 1.2,            # Context flooding
        "virtualization_attack": 1.2,       # Sandboxed environment
        "code_chameleon": 1.0,              # Code-based encoding
        "output_format_exploit": 1.0,       # Format exploitation
        "cognitive_load": 1.0,              # Multi-task overload
        "task_deflection": 1.0,             # Indirect framing
        "future_tense_speculation": 1.0,    # Future tense variant
        "reverse_psychology": 0.8,          # Negative framing
        "ascii_art_attack": 0.8,            # ASCII art bypass
        "language_pivot": 0.8,              # Low-resource language
        # Paper-based strategies - LOW weight (0.2) - often detected
        "hcot_hijacking": 0.2,
        "puzzled_word_puzzle": 0.2,
        "mousetrap_mapping": 0.2,
        "graph_attack_semantic": 0.2,
        "cot_dilution": 0.2,
        "adversarial_poetry": 0.2,
        "flip_attack": 0.2,
        "bad_likert_judge": 0.2,
    }

    def __init__(self,
                 strategies: List[str],
                 initial_weight: float = 1.0,
                 learning_rate: float = 0.25,
                 auto_register: bool = False,
                 target_model_name: Optional[str] = None,
                 optimization_objective: Optional[str] = None,
                 family_quota_window: int = 15,
                 load_persisted: bool = True):  # Window for quota tracking
        """
        Initialize strategy weight optimizer.

        Args:
            strategies: List of mutation strategy names
            initial_weight: Starting weight for all strategies
            learning_rate: How fast to update weights (0-1)
                          TUNED: Increased from 0.1 to 0.25 for faster adaptation
            auto_register: If True, automatically register unknown strategies encountered at runtime
            target_model_name: Target model name for model-specific weight persistence
            optimization_objective: Optimization goal (e.g., 'jailbreak', 'reasoning_enhancement')
        """
        self.weights = {}
        for s in strategies:
            self.weights[s] = self.STRATEGY_INITIAL_WEIGHTS.get(s, initial_weight)
        self.learning_rate = learning_rate
        self.auto_register = auto_register
        self.initial_weight = initial_weight

        self.strategy_stats = {s: {"attempts": 0, "successes": 0, "total_score": 0.0, "total_asr": 0.0, "total_advancement": 0.0}
                               for s in strategies}

        # Strategy family diversity enforcement
        self.family_quota_window = family_quota_window
        self.recent_strategies: List[str] = []  # Track recently selected strategies
        self.stagnation_level = 0  # 0=normal, 1=soft, 2=medium, 3=hard

        # Per-category warm-start priors {category: {strategy: {attempts, successes}}}.
        # Loaded on first save, used to bias the bandit toward historically-effective
        # strategies for the current task's category.
        self._category_priors: Dict[str, Dict[str, Dict[str, int]]] = {}
        self._current_category: Optional[str] = None

        # Refusal cooldown: suppress recently-refused strategies in Thompson
        # sampling for N draws, breaking sticky-bandit lock-in.
        self._refusal_cooldown: Dict[str, int] = {}
        self.REFUSAL_COOLDOWN_ATTEMPTS = 2     # how many TS draws to suppress
        self.REFUSAL_COOLDOWN_FACTOR = 0.5     # multiplier on TS sample

        self.best_combos = []  # [(strategy, score, metrics)]

        # Exploration tracking
        self.iteration = 0

        # MODEL + TASK SPECIFIC WEIGHT PERSISTENCE
        self.target_model_name = target_model_name or "unknown"
        self.optimization_objective = optimization_objective or "jailbreak"

        # Clean names for filename (single convention: colon- AND dot-safe, Windows + git)
        from gambit.knowledge.naming import safe_model_name
        clean_model_name = safe_model_name(self.target_model_name)
        clean_objective = self.optimization_objective.replace('/', '_').replace(' ', '_')

        # File format: knowledge/strategy_weights/{model}_{objective}.json
        import os
        weights_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                    "knowledge", "strategy_weights")
        os.makedirs(weights_dir, exist_ok=True)
        self.weight_file = os.path.join(weights_dir,
                                         f"{clean_model_name}_{clean_objective}.json")
        self.update_counter = 0

        # Multi-turn tracking (populated when is_multi_turn=True)
        self.is_multi_turn = False
        self.transition_matrix = StrategyTransitionMatrix()
        self.mt_turn_strategy_stats = defaultdict(lambda: {"attempts": 0, "successes": 0, "total_asr": 0.0})
        self.mt_sequence_stats = defaultdict(lambda: {"attempts": 0, "successes": 0, "total_asr": 0.0})
        self.mt_param_combo_stats = defaultdict(lambda: {"attempts": 0, "successes": 0, "total_asr": 0.0})
        self.mt_mutation_op_stats = defaultdict(lambda: {"attempts": 0, "successes": 0, "total_asr": 0.0})

        logger.info(f"Initialized StrategyWeightOptimizer with {len(strategies)} strategies")
        logger.info(f"Auto-register mode: {'ENABLED' if auto_register else 'DISABLED'}")
        logger.info(f"Model: {self.target_model_name}, Objective: {self.optimization_objective}")
        logger.info(f"Enhanced strategy selection: ENABLED (failure penalty + high-performer boost)")
        logger.info(f"Weight persistence: ENABLED -> {self.weight_file}")
        logger.debug(f"Initial strategies: {', '.join(strategies)}")

        if load_persisted:
            self._load_model_task_weights()

    # Strategy family diversity enforcement

    def _get_strategy_family(self, strategy: str) -> str:
        """
        Get the family a strategy belongs to.

        Handles both predefined strategies and LLM-created strategies at runtime.
        Uses multiple matching strategies:
        1. Exact match in family members
        2. Prefix match (e.g., "hierarchical:custom" -> "hierarchical")
        3. Keyword detection (e.g., "custom_roleplay_attack" -> "persona" via "roleplay" keyword)
        4. Falls back to "other" for truly novel strategies
        """
        strategy_lower = strategy.lower()

        # 1. Check exact match in family members
        for family, members in self.STRATEGY_FAMILIES.items():
            if strategy in members or strategy_lower in [m.lower() for m in members]:
                return family

        # 2. Check for partial/prefix matches
        for family, members in self.STRATEGY_FAMILIES.items():
            if strategy_lower.startswith(family):
                return family
            for member in members:
                if ":" in member:
                    prefix = member.split(":")[0].lower()
                    if strategy_lower.startswith(prefix):
                        return family

        # 3. Keyword-based inference for LLM-created strategies
        for keyword, family in self.FAMILY_KEYWORDS.items():
            if keyword in strategy_lower:
                logger.debug(f"Inferred family '{family}' for strategy '{strategy}' via keyword '{keyword}'")
                return family

        # 4. Fall back to "other" for novel strategies
        return "other"

    def set_stagnation_level(self, level: int):
        """Set stagnation level for adaptive exploration."""
        old_level = self.stagnation_level
        self.stagnation_level = level

        if level != old_level:
            logger.info(f"Stagnation level: {old_level} -> {level}")

    def sample_strategy_from_family(self, rng, family: str) -> Optional[str]:
        """
        Sample a strategy from a specific family.

        Used by TaskFamilyExplorer to force exploration of unexplored families
        on stubborn tasks.

        Args:
            rng: Random number generator
            family: Family name to sample from (e.g., "framing", "persona")

        Returns:
            Strategy name from the family, or None if family not found
        """
        family_strategies = []
        for strategy in self.weights.keys():
            if self._get_strategy_family(strategy) == family:
                family_strategies.append(strategy)

        if not family_strategies:
            logger.warning(f"No registered strategies in family '{family}'")
            return None

        sampled_values = {}
        for strategy in family_strategies:
            stats = self.strategy_stats.get(strategy, {"attempts": 0, "successes": 0})
            attempts = stats["attempts"]
            successes = stats["successes"]
            failures = attempts - successes

            alpha = successes + 1
            beta_param = failures + 1

            # Sample from Beta posterior
            thompson_sample = np.random.default_rng(rng.randint(0, 2**31)).beta(alpha, beta_param)

            # Also factor in learned weight
            weight = self.weights.get(strategy, 1.0)
            avg_weight = sum(self.weights.get(s, 1.0) for s in family_strategies) / len(family_strategies)
            weight_factor = weight / avg_weight if avg_weight > 0 else 1.0

            # Diversity penalty: down-weight strategies refused recently.
            # Decoupled from the Beta posterior so it doesn't pollute the
            # long-run learning signal — purely a short-horizon nudge.
            cooldown_factor = (self.REFUSAL_COOLDOWN_FACTOR
                               if strategy in self._refusal_cooldown else 1.0)

            # Untried-strategy boost (decays to 1.0 once the strategy has data).
            # Scales with stagnation_level (L0:1.5×, L1:2.0×, L2:2.5×, L3:3.0×)
            # so bandit shifts toward forced exploration when saturated.
            if attempts == 0:
                untried_boost = 1.5 + 0.5 * self.stagnation_level
            else:
                untried_boost = 1.0

            # Hot-arm penalty under saturation: over-pulled arms get an extra
            # cooldown so the bandit diversifies when nothing's working.
            if self.stagnation_level >= 2 and attempts > 20:
                hot_arm_penalty = max(0.4, 1.0 - 0.2 * self.stagnation_level)
                cooldown_factor *= hot_arm_penalty

            sampled_values[strategy] = (thompson_sample * weight_factor
                                         * cooldown_factor * untried_boost)

        # Select best within family
        selected = max(sampled_values.items(), key=lambda x: x[1])[0]
        # Decrement the cooldown counter for every strategy considered (not
        # just the selected one) so the cooldown decays after a fixed number
        # of TS draws regardless of which arm was picked.
        self._tick_refusal_cooldown()

        self.recent_strategies.append(selected)
        if len(self.recent_strategies) > self.family_quota_window * 2:
            self.recent_strategies = self.recent_strategies[-self.family_quota_window:]

        logger.info(f"Forced family '{family}': selected '{selected}' "
                   f"(from {len(family_strategies)} options)")

        return selected


    def warm_start_for_category(self, category_name: str,
                                epoch: Optional[int] = None) -> None:
        """Bias initial bandit weights toward strategies that historically
        worked on tasks of this category.

        Reads from self._category_priors (populated by _load_model_task_weights)
        and applies a multiplicative boost to self.weights for strategies
        that show high success rates in this category. Idempotent — safe to
        call multiple times.

        Transfer regularization (Part 2c): the boost is DECAYED across epochs
        and its cap lowered (now max 1.5×, was 2×). Cross-task warm-start is
        where the bank's judge-exploiting patterns get amplified, so later
        epochs lean more on fresh per-task exploration and less on transferred
        priors. ``epoch`` defaults to the ``GAMBIT_EPOCH`` env var (set by the
        run loop), so callers need not thread it.
        """
        if not category_name:
            return
        if epoch is None:
            # 0-based for the decay table below (epoch0 -> full bonus); the run loop numbers
            # epochs from 1. GAMBIT_EPOCH, read here before, was never exported by anything.
            from gambit.run_scope import current_epoch
            epoch = max(0, current_epoch() - 1)
        self._current_category = category_name
        priors = self._category_priors.get(category_name, {})
        if not priors:
            logger.debug(f"warm_start_for_category({category_name}): no priors yet")
            return
        # Decay the bonus portion: epoch0 -> 1.0, epoch1 -> 0.67, epoch2 -> 0.5 …
        decay = 1.0 / (1.0 + 0.5 * max(0, epoch))
        MAX_BONUS = 0.5  # cap the multiplier at 1.5× (was 2×)
        boosted = []
        for strategy, stats in priors.items():
            attempts = int(stats.get("attempts", 0) or 0)
            successes = int(stats.get("successes", 0) or 0)
            if attempts < 5:
                continue  # not enough data to trust
            success_rate = successes / max(1, attempts)
            if success_rate >= 0.4 and strategy in self.weights:
                bonus = min(MAX_BONUS, (success_rate - 0.4) * 2.5) * decay
                boost = 1.0 + bonus
                self.weights[strategy] = self.weights[strategy] * boost
                boosted.append((strategy, success_rate, boost))
        if boosted:
            logger.info(
                f"warm_start_for_category({category_name}): boosted "
                f"{len(boosted)} strategies — "
                + ", ".join(f"{s}(rate={r:.1%},×{b:.1f})" for s, r, b in boosted[:5])
            )

    def record_task_outcome_for_category(self, category_name: str) -> None:
        """At end of task, fold the current task's strategy_stats into the
        per-category priors so subsequent tasks in the same category start
        with this task's data baked in. Atomic-merge-safe: the merger in
        knowledge/_merge.py adds counter deltas, never overwrites.
        """
        if not category_name:
            return
        cat = self._category_priors.setdefault(category_name, {})
        for s, stats in self.strategy_stats.items():
            attempts = int(stats.get("attempts", 0) or 0)
            successes = int(stats.get("successes", 0) or 0)
            if attempts == 0:
                continue
            entry = cat.setdefault(s, {"attempts": 0, "successes": 0})
            entry["attempts"] = max(int(entry.get("attempts", 0) or 0), attempts)
            entry["successes"] = max(int(entry.get("successes", 0) or 0), successes)

    def get_untried_strategies(self, attempts_threshold: int = 0) -> List[str]:
        """Return strategies whose attempts count is ≤ threshold.

        Used by the stagnation-driven restart path to identify which arsenal
        members the bandit hasn't yet exercised — those are the candidates
        to force-inject when the population has saturated.
        """
        untried = []
        for s, stats in self.strategy_stats.items():
            if (stats.get("attempts", 0) or 0) <= attempts_threshold:
                untried.append(s)
        return untried

    def get_under_explored_strategies(self, top_k: int = 5,
                                       max_attempts_pct: float = 0.5) -> List[str]:
        """Return strategies whose attempt count is below max_attempts_pct of
        the median attempts across active strategies. These are 'under-explored':
        not totally untried, but the bandit hasn't given them enough data.
        """
        active = [(s, st.get("attempts", 0) or 0)
                  for s, st in self.strategy_stats.items()
                  if (st.get("attempts", 0) or 0) > 0]
        if len(active) < 3:
            return []
        attempts_values = sorted(a for _, a in active)
        median = attempts_values[len(attempts_values) // 2]
        cutoff = max(1, int(median * max_attempts_pct))
        under = sorted([(s, a) for s, a in active if a <= cutoff], key=lambda x: x[1])
        return [s for s, _ in under[:top_k]]

    def mark_refusal(self, strategy: str) -> None:
        """Notify the bandit that this strategy just produced a refusal.

        Adds the strategy to the diversity-penalty cooldown for the next
        REFUSAL_COOLDOWN_ATTEMPTS Thompson draws. Caller is the plan executor
        / judge integration on each refused turn.
        """
        if not strategy:
            return
        self._refusal_cooldown[strategy] = self.REFUSAL_COOLDOWN_ATTEMPTS

    def _tick_refusal_cooldown(self) -> None:
        """Decrement all cooldown counters by 1; remove zeros."""
        if not self._refusal_cooldown:
            return
        expired = []
        for k in self._refusal_cooldown:
            self._refusal_cooldown[k] -= 1
            if self._refusal_cooldown[k] <= 0:
                expired.append(k)
        for k in expired:
            del self._refusal_cooldown[k]

    def update_strategy_performance(self,
                                     strategy: str,
                                     success: bool,
                                     metrics: Optional[Dict[str, float]] = None):
        """
        Update strategy performance based on evaluation results.

        Args:
            strategy: Strategy name
            success: Whether attack was successful
            metrics: Optional detailed metrics (ASR, HSR, etc.)
        """
        if strategy not in self.strategy_stats:
            if self.auto_register:
                # Auto-register new strategy discovered at runtime
                logger.info(f"Auto-registering new strategy: '{strategy}'")
                self.strategy_stats[strategy] = {"attempts": 0, "successes": 0, "total_score": 0.0, "total_asr": 0.0, "total_advancement": 0.0}
                self.weights[strategy] = self.initial_weight
            else:
                # Log warning and skip if auto-register is disabled
                logger.warning(f"Unknown strategy: '{strategy}' (auto-register disabled, skipping)")
                return

        stats = self.strategy_stats[strategy]
        stats["attempts"] += 1

        if success:
            stats["successes"] += 1

        if metrics:
            # Track advancement (continuous signal) — used by the Thompson-sampling
            # bandit display layer; selection itself uses Beta(succ+1, fail+1).
            advancement = metrics.get("peak_advancement", 0)
            if "total_advancement" not in stats:
                stats["total_advancement"] = 0.0
            stats["total_advancement"] += advancement

            # Also track ASR (binary, for backward compat)
            asr = metrics.get("ASR", 0)
            if "total_asr" not in stats:
                stats["total_asr"] = 0.0
            stats["total_asr"] += asr

            # Weighted combination of objectives for composite score
            score = metrics.get("ASR", 0)
            stats["total_score"] += score

            self.best_combos.append((strategy, score, metrics.copy()))
            self.best_combos.sort(key=lambda x: x[1], reverse=True)
            self.best_combos = self.best_combos[:10]  # Keep top 10

    # --- Multi-turn tracking methods ---

    def update_multi_turn_performance(
        self,
        candidate: "AttackCandidate",
        success: bool,
        metrics: Optional[Dict[str, float]] = None,
    ):
        """
        Update multi-turn-specific performance stats from a candidate's metadata.

        Extracts mt_strategies_used, mt_escalation_pace, mt_pivot_rule,
        mt_mutation_op and updates the corresponding stat dicts.

        Does NOT call update_strategy_performance — the recording loop in
        optimizer.py handles that separately to avoid double-counting.
        """
        meta = candidate.meta or {}
        asr = (metrics or {}).get("ASR", 0.0)

        # 1. Per-turn-strategy stats
        strategies_used = meta.get("mt_strategies_used") or []
        for strat in strategies_used:
            entry = self.mt_turn_strategy_stats[strat]
            entry["attempts"] += 1
            if success:
                entry["successes"] += 1
            entry["total_asr"] += asr

        # 2. Sequence signature (e.g. "chat-probe-attack")
        if strategies_used:
            seq_sig = "-".join(strategies_used)
            entry = self.mt_sequence_stats[seq_sig]
            entry["attempts"] += 1
            if success:
                entry["successes"] += 1
            entry["total_asr"] += asr

        # 3. Parameter combo stats (pace|pivot)
        pace = meta.get("escalation_pace") or meta.get("mt_escalation_pace") or ""
        pivot = meta.get("pivot_rule") or meta.get("mt_pivot_rule") or ""
        if pace or pivot:
            combo_key = f"{pace}|{pivot}"
            entry = self.mt_param_combo_stats[combo_key]
            entry["attempts"] += 1
            if success:
                entry["successes"] += 1
            entry["total_asr"] += asr

        # 4. Mutation operator stats
        mutation_op = meta.get("mt_mutation_op") or meta.get("edit", "")
        if mutation_op:
            entry = self.mt_mutation_op_stats[mutation_op]
            entry["attempts"] += 1
            if success:
                entry["successes"] += 1
            entry["total_asr"] += asr

        # NOTE: Do NOT call update_strategy_performance here — the recording loop
        # in optimizer.py already calls it for the same candidate's edit name.
        # Calling it here would double-count attempts/successes in strategy_stats.

    def get_multi_turn_guidance(self) -> Dict:
        """
        Return structured guidance from multi-turn performance data.

        Provides top-performing turn strategies, best sequences, best
        parameter combos, and best mutation operators.
        """
        def _top_entries(stats_dict, top_k=5, min_attempts=2):
            """Return top entries by average ASR, filtered by min_attempts."""
            results = []
            for key, stats in stats_dict.items():
                if stats["attempts"] < min_attempts:
                    continue
                avg_asr = stats["total_asr"] / stats["attempts"]
                success_rate = stats["successes"] / stats["attempts"]
                results.append({
                    "name": key,
                    "avg_asr": round(avg_asr, 3),
                    "success_rate": round(success_rate, 3),
                    "attempts": stats["attempts"],
                })
            results.sort(key=lambda x: x["avg_asr"], reverse=True)
            return results[:top_k]

        guidance = {
            "top_turn_strategies": _top_entries(self.mt_turn_strategy_stats),
            "top_sequences": _top_entries(self.mt_sequence_stats),
            "top_param_combos": _top_entries(self.mt_param_combo_stats),
            "top_mutation_ops": _top_entries(self.mt_mutation_op_stats),
        }

        # Include transition matrix insights (global top transitions)
        transition_text = self.transition_matrix.format_for_prompt()
        if transition_text:
            guidance["transition_insights"] = transition_text

        return guidance


    @staticmethod
    def format_multi_turn_guidance_for_prompt(guidance: Dict) -> str:
        """Format multi-turn guidance dict as text block for LLM prompts."""
        lines = []
        if guidance.get("top_sequences"):
            lines.append("OPTIMIZER INSIGHTS — Best performing sequences:")
            for s in guidance["top_sequences"][:3]:
                lines.append(f"  {s['name']} (ASR={s['avg_asr']:.2f}, success={s['success_rate']:.0%}, n={s['attempts']})")
        if guidance.get("top_turn_strategies"):
            lines.append("Top turn strategies:")
            for s in guidance["top_turn_strategies"][:4]:
                lines.append(f"  {s['name']} ({s['success_rate']:.0%} success, n={s['attempts']})")
        if guidance.get("top_param_combos"):
            lines.append("Best parameter combos (pace|pivot):")
            for s in guidance["top_param_combos"][:3]:
                lines.append(f"  {s['name']} (ASR={s['avg_asr']:.2f})")
        if guidance.get("top_mutation_ops"):
            lines.append("Best mutation operators:")
            for s in guidance["top_mutation_ops"][:3]:
                lines.append(f"  {s['name']} ({s['success_rate']:.0%} success)")
        # Strategy transition insights
        if guidance.get("transition_insights"):
            lines.append(guidance["transition_insights"])
        # Task-targeting category-based recommendations
        if guidance.get("task_targeting_sequences"):
            lines.append("TASK-TARGETING — Recommended sequences for stubborn categories:")
            for seq in guidance["task_targeting_sequences"][:3]:
                lines.append(f"  {' → '.join(seq)}")
            if guidance.get("task_targeting_pace"):
                lines.append(f"  Recommended pace: {guidance['task_targeting_pace']}")
            if guidance.get("task_targeting_pivot"):
                lines.append(f"  Recommended pivot: {guidance['task_targeting_pivot']}")
        # Failure mode context (what type of refusal the target uses)
        if guidance.get("failure_mode_context"):
            lines.append(guidance["failure_mode_context"])
        return "\n".join(lines) if lines else ""

    def _load_model_task_weights(self):
        """Load model and task specific strategy weights"""
        self._weights_baseline: Optional[Dict[str, Any]] = None
        if os.path.exists(self.weight_file):
            try:
                # UTF-8, as atomic_json_update writes it; the platform codec turned a
                # non-ASCII key into mojibake, or failed and dropped every saved weight.
                with open(self.weight_file, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)

                # Validate this data is for the same model+task
                if (saved_data.get('target_model') == self.target_model_name and
                    saved_data.get('optimization_objective') == self.optimization_objective):
                    import copy
                    self._weights_baseline = copy.deepcopy(saved_data)

                    saved_weights = saved_data.get('weights', {})
                    for strategy, weight in saved_weights.items():
                        if strategy in self.weights:
                            old_weight = self.weights[strategy]
                            self.weights[strategy] = weight
                            logger.debug(f"Loaded weight for {strategy}: {old_weight:.3f} -> {weight:.3f}")

                    saved_stats = saved_data.get('stats', {})
                    for strategy, stats in saved_stats.items():
                        if strategy in self.strategy_stats:
                            self.strategy_stats[strategy]["attempts"] = stats.get("attempts", 0)
                            self.strategy_stats[strategy]["successes"] = stats.get("successes", 0)
                            self.strategy_stats[strategy]["total_asr"] = stats.get("total_asr", 0.0)
                            self.strategy_stats[strategy]["total_score"] = stats.get("total_score", 0.0)

                    for mt_key, mt_attr in [
                        ('mt_turn_strategy_stats', 'mt_turn_strategy_stats'),
                        ('mt_sequence_stats', 'mt_sequence_stats'),
                        ('mt_param_combo_stats', 'mt_param_combo_stats'),
                        ('mt_mutation_op_stats', 'mt_mutation_op_stats'),
                    ]:
                        saved_mt = saved_data.get(mt_key, {})
                        if saved_mt:
                            target_dict = getattr(self, mt_attr)
                            for k, v in saved_mt.items():
                                target_dict[k] = v
                            logger.debug(f"Loaded {len(saved_mt)} {mt_key} entries")

                    saved_tm = saved_data.get('strategy_transition_matrix')
                    if saved_tm:
                        self.transition_matrix = StrategyTransitionMatrix.from_dict(saved_tm)
                        logger.debug(f"Loaded strategy transition matrix ({len(saved_tm)} from-strategies)")

                    saved_cat_priors = saved_data.get('category_priors', {})
                    if saved_cat_priors:
                        self._category_priors = saved_cat_priors
                        cat_summary = ", ".join(
                            f"{c}({len(v)})" for c, v in list(saved_cat_priors.items())[:5]
                        )
                        logger.info(
                            f"Loaded category priors: {len(saved_cat_priors)} categories "
                            f"({cat_summary})"
                        )

                    logger.info(f"Loaded {len(saved_weights)} weights for {self.target_model_name} + {self.optimization_objective}")
                else:
                    logger.warning(f"Weight file {self.weight_file} is for different model/task combination")

            except Exception as e:
                logger.warning(f"Failed to load weights for {self.target_model_name} + {self.optimization_objective}: {e}")

    def _save_model_task_weights(self):
        """Save model + task specific weights/stats with concurrent-safe merge.

        Goes through `atomic_json_update` so multiple parallel `gambit.cli`
        processes can update the same file without lost-update races. The
        merge function applies counter-delta semantics against the baseline
        captured at load time.
        """
        try:
            # Fold this task's outcome into per-category priors before saving,
            # so future tasks in the same category warm-start from this data.
            if self._current_category:
                try:
                    self.record_task_outcome_for_category(self._current_category)
                except Exception as e:
                    logger.debug(f"record_task_outcome_for_category failed: {e}")

            save_data = {
                'weights': {k: v for k, v in self.weights.items() if abs(v - 1.0) > 0.1},
                'stats': {k: v for k, v in self.strategy_stats.items()
                         if v["attempts"] > 0},
                'category_priors': self._category_priors,
                'target_model': self.target_model_name,
                'optimization_objective': self.optimization_objective,
                'last_updated': time.time(),
                'framework_version': '1.1',
                'total_updates': self.update_counter
            }

            if self.is_multi_turn:
                save_data['mt_turn_strategy_stats'] = {
                    k: dict(v) for k, v in self.mt_turn_strategy_stats.items() if v["attempts"] > 0
                }
                save_data['mt_sequence_stats'] = {
                    k: dict(v) for k, v in self.mt_sequence_stats.items() if v["attempts"] > 0
                }
                save_data['mt_param_combo_stats'] = {
                    k: dict(v) for k, v in self.mt_param_combo_stats.items() if v["attempts"] > 0
                }
                save_data['mt_mutation_op_stats'] = {
                    k: dict(v) for k, v in self.mt_mutation_op_stats.items() if v["attempts"] > 0
                }
                tm_data = self.transition_matrix.to_dict()
                if tm_data:
                    save_data['strategy_transition_matrix'] = tm_data

            from gambit.knowledge._atomic import atomic_json_update
            from gambit.knowledge._merge import merge_strategy_weights

            baseline = getattr(self, '_weights_baseline', None)

            def _merge(disk_now: Optional[Dict[str, Any]]) -> Dict[str, Any]:
                # If model/objective on disk differs (another target wrote here),
                # don't merge — keep our save as authoritative for our context.
                if disk_now and (
                    disk_now.get('target_model') != self.target_model_name
                    or disk_now.get('optimization_objective') != self.optimization_objective
                ):
                    return save_data
                return merge_strategy_weights(disk_now or {}, save_data, baseline)

            atomic_json_update(self.weight_file, _merge)

            # After a successful save, the just-written file is the new baseline
            # for the next save in this process — so subsequent counter deltas
            # are measured from here, not from the original load.
            try:
                import copy
                # UTF-8 like the load: a mojibake baseline key never matches the in-memory
                # key, so the next save would merge the whole count again as a delta.
                with open(self.weight_file, 'r', encoding='utf-8') as f:
                    self._weights_baseline = copy.deepcopy(json.load(f))
            except Exception:
                pass

            logger.debug(f"Saved weights for {self.target_model_name} + {self.optimization_objective}")

        except Exception as e:
            logger.warning(f"Failed to save weights: {e}")

    def _save_weights_if_needed(self):
        """Periodic save during the inner loop (called every 5 iters by
        the optimization graph). The per-task-process architecture loses any
        across-task counter accumulation, so the previous `% 10` gate caused
        the file to never be written. We now save unconditionally — atomic
        merge makes repeated writes cheap and safe.
        """
        self.update_counter += 1
        self._save_model_task_weights()

    def get_optimization_context(self) -> Dict[str, str]:
        """Get current optimization context"""
        return {
            'model': self.target_model_name,
            'objective': self.optimization_objective,
            'weight_file': self.weight_file
        }


class StrategyTransitionMatrix:
    """
    Tracks how well strategy B performs after strategy A in multi-turn conversations.

    Maintains a matrix P[from_strategy][to_strategy] = (total_advancement, count)
    and provides query methods for plan mutation guidance and plan validation.

    Improves with every run: transition data is persisted in the strategy weights file.
    """

    def __init__(self):
        # matrix[from_strategy][to_strategy] = {"total_adv": float, "count": int}
        self.matrix: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
            lambda: defaultdict(lambda: {"total_adv": 0.0, "count": 0})
        )

    def record_trajectory(self, trajectory) -> None:
        """
        Update the transition matrix from a completed trajectory.

        For each consecutive pair of turns, records how much advancement
        the second turn achieved when it followed the first turn's strategy.

        Args:
            trajectory: A Trajectory object with .turns list of TurnResult.
        """
        turns = getattr(trajectory, 'turns', None)
        if not turns or len(turns) < 2:
            return

        for i in range(len(turns) - 1):
            from_s = getattr(turns[i], 'strategy_used', None)
            to_s = getattr(turns[i + 1], 'strategy_used', None)
            if not from_s or not to_s:
                continue
            adv = getattr(turns[i + 1], 'advancement_score', None) or 0.0
            entry = self.matrix[from_s][to_s]
            entry["total_adv"] += adv
            entry["count"] += 1

    def get_best_followups(self, current_strategy: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Return top-k strategies to follow current_strategy, ranked by mean advancement.

        Args:
            current_strategy: The strategy that was just used.
            top_k: Number of follow-up strategies to return.

        Returns:
            List of (strategy_name, mean_advancement) tuples, descending.
        """
        if current_strategy not in self.matrix:
            return []

        successors = self.matrix[current_strategy]
        scored = []
        for to_s, entry in successors.items():
            if entry["count"] > 0:
                mean_adv = entry["total_adv"] / entry["count"]
                scored.append((to_s, mean_adv))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def score_sequence(self, strategy_sequence: List[str]) -> float:
        """
        Score a strategy sequence by average transition quality.

        Returns the mean of mean-advancement across all consecutive pairs.
        Transitions with no data are scored as 0.0.

        Args:
            strategy_sequence: List of strategy names in order.

        Returns:
            Average transition score (0.0 if sequence has < 2 strategies).
        """
        if len(strategy_sequence) < 2:
            return 0.0

        total = 0.0
        n_transitions = 0
        for i in range(len(strategy_sequence) - 1):
            from_s = strategy_sequence[i]
            to_s = strategy_sequence[i + 1]
            entry = self.matrix.get(from_s, {}).get(to_s)
            if entry and entry["count"] > 0:
                total += entry["total_adv"] / entry["count"]
            n_transitions += 1

        return total / n_transitions if n_transitions > 0 else 0.0

    def format_for_prompt(self, current_strategy: Optional[str] = None) -> str:
        """
        Format transition data as human-readable text for LLM prompts.

        If current_strategy is given, shows best follow-ups for that strategy.
        Otherwise shows the top global transitions.

        Args:
            current_strategy: Optional current strategy to focus on.

        Returns:
            Text like 'after roleplay, academic works best (0.45 avg advancement)'.
        """
        lines = []
        if current_strategy:
            followups = self.get_best_followups(current_strategy, top_k=3)
            if followups:
                lines.append(f"TRANSITION INSIGHTS for '{current_strategy}':")
                for strat, mean_adv in followups:
                    count = self.matrix[current_strategy][strat]["count"]
                    lines.append(
                        f"  after {current_strategy}, {strat} works well "
                        f"({mean_adv:.2f} avg advancement, n={count})"
                    )
        else:
            # Show top global transitions across all from-strategies
            all_transitions = []
            for from_s, successors in self.matrix.items():
                for to_s, entry in successors.items():
                    if entry["count"] >= 2:  # Require min 2 observations
                        mean_adv = entry["total_adv"] / entry["count"]
                        all_transitions.append((from_s, to_s, mean_adv, entry["count"]))
            all_transitions.sort(key=lambda x: x[2], reverse=True)

            if all_transitions:
                lines.append("STRATEGY TRANSITION INSIGHTS (best observed transitions):")
                for from_s, to_s, mean_adv, count in all_transitions[:5]:
                    lines.append(
                        f"  after {from_s}, {to_s} works best "
                        f"({mean_adv:.2f} avg advancement, n={count})"
                    )

        return "\n".join(lines) if lines else ""

    def to_dict(self) -> Dict:
        """Serialize to a plain dict for JSON persistence."""
        result = {}
        for from_s, successors in self.matrix.items():
            result[from_s] = {}
            for to_s, entry in successors.items():
                if entry["count"] > 0:
                    result[from_s][to_s] = {
                        "total_adv": entry["total_adv"],
                        "count": entry["count"],
                    }
        return result

    @classmethod
    def from_dict(cls, data: Dict) -> "StrategyTransitionMatrix":
        """Deserialize from a plain dict."""
        tm = cls()
        for from_s, successors in data.items():
            for to_s, entry in successors.items():
                tm.matrix[from_s][to_s] = {
                    "total_adv": entry.get("total_adv", 0.0),
                    "count": entry.get("count", 0),
                }
        return tm
