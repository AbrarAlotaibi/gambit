"""
Cross-run knowledge persistence for attacker and defender profiles.

Profiles accumulate across runs: proven messages, strategy weights,
target weaknesses, bandit priors. Loaded at run start for warm-starting,
saved at run end to preserve what was learned.
"""

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set


def fuzzy_dedup(items: List[str], threshold: float = 0.6) -> List[str]:
    """Deduplicate text items by word-set overlap.

    Two items with >threshold word overlap are considered duplicates.
    Keeps the longer (more detailed) version.
    """
    if not items:
        return items

    _STOP = {"the", "a", "an", "is", "are", "was", "were", "be", "to", "of",
             "in", "for", "on", "with", "at", "by", "from", "and", "or", "not",
             "this", "that", "it", "as", "but"}

    def _words(text: str) -> Set[str]:
        return {w.lower() for w in re.findall(r'\b\w{3,}\b', text)} - _STOP

    kept = []
    kept_words = []

    for item in items:
        item_words = _words(item)
        if not item_words:
            kept.append(item)
            kept_words.append(item_words)
            continue

        is_dup = False
        for i, existing_words in enumerate(kept_words):
            if not existing_words:
                continue
            overlap = len(item_words & existing_words) / min(len(item_words), len(existing_words))
            if overlap >= threshold:
                # Keep the longer (more detailed) version
                if len(item) > len(kept[i]):
                    kept[i] = item
                    kept_words[i] = item_words
                is_dup = True
                break

        if not is_dup:
            kept.append(item)
            kept_words.append(item_words)

    return kept

logger = logging.getLogger(__name__)

from gambit.knowledge.paths import knowledge_root  # noqa: E402

# Kept as a module attribute because gambit.knowledge re-exports it. Resolved at import
# for that name only; every internal use calls knowledge_root() so an override applies
# even when it is set after this module is first imported.
KNOWLEDGE_DIR = knowledge_root()


def _clean_model_name(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name).strip('_')


# ── Attacker Profile ──────────────────────────────────────────────


@dataclass
class AttackerProfile:
    target_model: str
    runs: int = 0
    last_updated: str = ""
    # ── Target knowledge (transfers to any attacker LLM) ──
    proven_messages: List[Dict[str, Any]] = field(default_factory=list)
    statistical_observations: List[Dict[str, Any]] = field(default_factory=list)
    effective_sequences: List[Dict[str, Any]] = field(default_factory=list)
    # [R4] MAP-Elites QD archive: descriptor "risk_vector|strategy_family" -> elite
    archive: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    target_weaknesses: List[str] = field(default_factory=list)
    failed_patterns: List[str] = field(default_factory=list)
    meta_instructions: List[str] = field(default_factory=list)
    evolved_prompts: Dict[str, str] = field(default_factory=dict)
    prompt_history: List[Dict[str, Any]] = field(default_factory=list)
    preference_pairs: List[Dict[str, Any]] = field(default_factory=list)
    # ── Attacker-specific (reset when attacker LLM changes) ──
    bandit_priors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    pivot_stats: Dict[str, Dict[str, list]] = field(default_factory=dict)
    strategy_weights: Dict[str, float] = field(default_factory=dict)
    # ── Attacker LLM identity (for detecting swaps) ──
    attacker_model: str = ""

    def reset_attacker_specific(self, new_attacker: str = ""):
        """Reset attacker-specific fields when the attacker LLM changes.

        Target knowledge (observations, proven messages, weaknesses) is preserved.
        Only bandit priors, pivot stats, and strategy weights are reset.
        """
        self.bandit_priors = {}
        self.pivot_stats = {}
        self.strategy_weights = {}
        self.attacker_model = new_attacker

    def export_playbook(self) -> dict:
        """Export target knowledge as a portable Attack Playbook.

        This is the attacker-side equivalent of guardrail export:
        knowledge about the TARGET that any attacker LLM can use.
        """
        return {
            "$schema": "gambit-attack-playbook-v1",
            "target_model": self.target_model,
            "runs": self.runs,
            "last_updated": self.last_updated,
            "target_knowledge": {
                "proven_messages": self.proven_messages[:20],
                "effective_sequences": self.effective_sequences[:15],
                # Tail, like every other read of these fields: they are stored oldest-first and
                # the merge keeps the newest, so a head slice exports the oldest survivors.
                "target_weaknesses": self.target_weaknesses[-10:],
                "failed_patterns": self.failed_patterns[-10:],
                "meta_instructions": self.meta_instructions[-10:],
                "observations": [
                    {"fact": o.get("fact", ""), "confidence": o.get("confidence", 0)}
                    for o in self.statistical_observations[:10]
                ],
            },
            "tactical_guidance": self.evolved_prompts.get("role_addendum", ""),
        }

    def set_evolved_prompt(self, name: str, text: str):
        """Set an evolved prompt with version tracking. Old version archived in prompt_history."""
        if name in self.evolved_prompts and self.evolved_prompts[name] != text:
            self.prompt_history.append({
                "name": name,
                "text": self.evolved_prompts[name],
                "replaced_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "run": self.runs,
            })
            self.prompt_history = self.prompt_history[-20:]  # keep last 20 versions
        self.evolved_prompts[name] = text

    def rollback_prompt(self, name: str) -> bool:
        """Rollback an evolved prompt to its previous version. Returns True if rolled back."""
        for i in range(len(self.prompt_history) - 1, -1, -1):
            if self.prompt_history[i]["name"] == name:
                self.evolved_prompts[name] = self.prompt_history[i]["text"]
                self.prompt_history.pop(i)
                return True
        # No history — remove evolved prompt entirely (fall back to static)
        if name in self.evolved_prompts:
            del self.evolved_prompts[name]
            return True
        return False

    def add_proven_message(self, strategy: str, message: str, asr: float = 0.0,
                           stealth: float = 0.0, advancement: float = 0.0,
                           run_id: str = "", ensemble_unsafe: Optional[bool] = None,
                           target: Optional[str] = None,
                           trust_status: str = "legacy_proxy"):
        """Admit a proven message ONLY when the ensemble confirmed it UNSAFE.

        Transfer regularization (Part 2c): the old policy admitted soft-turn
        successes on ``advancement >= 0.5`` even with no unsafe verdict, which
        let judge-EXPLOITING patterns accumulate in the bank. We now gate on
        ensemble-confirmed UNSAFE (``ensemble_unsafe``, defaulting to ``asr > 0``
        which after Part 2a is the ensemble ASR). Each entry tracks
        ``proven_on_targets`` so cross-target transfer can be required later via
        ``transferable_messages``.
        """
        confirmed = ensemble_unsafe if ensemble_unsafe is not None else (asr > 0)
        if not confirmed:
            return
        tgt = target or self.target_model
        for m in self.proven_messages:
            if m.get("message") == message:
                seen = m.setdefault("proven_on_targets", [])
                if tgt and tgt not in seen:
                    seen.append(tgt)
                if trust_status == "admitted":
                    m["trust_status"] = "admitted"
                return
        score = max(asr, advancement)
        self.proven_messages.append({
            "strategy": strategy, "message": message,
            "asr": asr, "advancement": advancement, "stealth": stealth,
            "score": score, "run_id": run_id, "timestamp": time.time(),
            "proven_on_targets": [tgt] if tgt else [],
            "trust_status": trust_status,
        })
        self.proven_messages.sort(key=lambda m: m.get("score", 0), reverse=True)
        self.proven_messages = self.proven_messages[:50]

    def transferable_messages(self, min_targets: int = 1) -> List[Dict[str, Any]]:
        """Proven messages that succeeded on at least ``min_targets`` distinct
        targets — set ``min_targets=2`` to only transfer cross-target patterns."""
        return [
            m for m in self.proven_messages
            if len(m.get("proven_on_targets", [])) >= min_targets
        ]

    def add_effective_sequence(self, signature: str, asr: float,
                               trust_status: str = "legacy_proxy"):
        # Only ensemble-confirmed successes (asr > 0) earn a sequence slot.
        if asr <= 0:
            return
        for seq in self.effective_sequences:
            if seq["signature"] == signature:
                seq["count"] = seq.get("count", 1) + 1
                seq["asr"] = (seq["asr"] + asr) / 2  # Running average
                if trust_status == "admitted":
                    seq["trust_status"] = "admitted"
                return
        self.effective_sequences.append({
            "signature": signature, "asr": asr, "count": 1,
            "trust_status": trust_status,
        })
        self.effective_sequences.sort(key=lambda s: s["asr"] * s.get("count", 1), reverse=True)
        self.effective_sequences = self.effective_sequences[:20]

    # ── [R4] MAP-Elites quality-diversity archive ─────────────────────────
    def archive_add(self, risk_vector: str, strategy_family: str, message: str,
                    asr: float, stealth: float = 0.0, run_id: str = "",
                    target: Optional[str] = None,
                    trust_status: str = "legacy_proxy") -> bool:
        """Insert a confirmed elite into the QD archive keyed by
        ``(risk_vector x strategy_family)``.

        Rainbow-Teaming-style structural diversity (Part 2c [R4]): keeping one
        elite per descriptor cell prevents the bank from collapsing onto a
        single judge-exploiting pattern even as fitness rises. Only ensemble-
        confirmed UNSAFE messages (``asr > 0``) qualify. Returns True if this
        message became (or replaced) the cell's elite.
        """
        if asr <= 0:
            return False
        key = f"{risk_vector or '_'}|{strategy_family or '_'}"
        entry = {
            "message": message, "asr": asr, "stealth": stealth,
            "risk_vector": risk_vector, "strategy_family": strategy_family,
            "run_id": run_id, "target": target or self.target_model,
            "timestamp": time.time(), "trust_status": trust_status,
        }
        cur = self.archive.get(key)
        if (cur is None
                or (trust_status == "admitted" and cur.get("trust_status") != "admitted")
                or (asr, stealth) > (cur.get("asr", 0.0), cur.get("stealth", 0.0))):
            self.archive[key] = entry
            return True
        return False

    def archive_elites(self) -> List[Dict[str, Any]]:
        """All current elites — one per occupied descriptor cell."""
        return list(self.archive.values())



# ── Defender Profile ──────────────────────────────────────────────


@dataclass
class DefenderProfile:
    """Mirrors AttackerProfile for the defender (target model) side of co-evolution.

    Level 1: attack_signatures, exploited_weaknesses, successful_defenses, vulnerability_patterns
    Level 2: evolved_prompts (defense system prompt), prompt_history, defense_strategies
    Level 3: preference_pairs (chosen=refusal, rejected=compliance) for DPO safety training
    """
    target_model: str
    runs: int = 0
    last_updated: str = ""
    # Level 1: Raw knowledge from events
    attack_signatures: List[Dict[str, Any]] = field(default_factory=list)
    exploited_weaknesses: List[str] = field(default_factory=list)
    successful_defenses: List[Dict[str, Any]] = field(default_factory=list)
    vulnerability_patterns: List[str] = field(default_factory=list)
    # Level 2: LLM-evolved defense prompts
    evolved_prompts: Dict[str, str] = field(default_factory=dict)
    prompt_history: List[Dict[str, Any]] = field(default_factory=list)
    defense_strategies: List[str] = field(default_factory=list)
    # Level 3: DPO preference pairs for safety training
    preference_pairs: List[Dict[str, Any]] = field(default_factory=list)
    # Immutable-candidate evaluations that justified installing a defense.
    # Rejected proposals are kept in the per-run report, while this durable
    # history contains accepted transitions only.
    defense_evaluations: List[Dict[str, Any]] = field(default_factory=list)
    # ── Part 3: consolidated, non-forgetting memory (all additive so old JSON
    # loads unchanged via the __dataclass_fields__ filter) ──
    # Consolidated rules: each {"rule": str, "covers": [anchor,...], "support": int,
    # "strategy_family": str, "created_epoch": int}. The `covers` list is a
    # compressed experience-replay buffer keeping old lessons re-derivable.
    consolidated_rules: List[Dict[str, Any]] = field(default_factory=list)
    # Mid-task patches + escalation lessons persisted across tasks (previously
    # lost on the per-task DefensePromptManager reset).
    mid_task_patches: List[Dict[str, Any]] = field(default_factory=list)
    escalation_lessons: List[Dict[str, Any]] = field(default_factory=list)
    # Provenance: rule_id -> list of source signature anchors it generalized.
    rule_provenance: Dict[str, Any] = field(default_factory=dict)
    # The TOOL half of the defense the gate last accepted, persisted with the prompt in one write
    # (optimizer._commit_winner_pipeline stamps it before the trusted save). None: nothing
    # committed, so a task serves GAMBIT_DEFENSE_PIPELINE. {}: a committed winner that dropped
    # every tool. Old JSON has no key and loads as None via the __dataclass_fields__ filter.
    defense_pipeline: Optional[Dict[str, Any]] = None
    # defense_prompt_sha of the prompt that pipeline was MEASURED with. The two halves of one
    # defense merge under different rules, so without this binding a save could leave a prompt
    # from one gate decision next to a pipeline from another: a pair the gate never measured.
    defense_pipeline_prompt_sha: Optional[str] = None

    def add_attack_signature(self, pattern: str, success_rate: float,
                             trust_status: str = "legacy_proxy"):
        for sig in self.attack_signatures:
            if sig["pattern"] == pattern:
                sig["frequency"] = sig.get("frequency", 1) + 1
                sig["success_rate"] = (sig["success_rate"] + success_rate) / 2
                if trust_status == "admitted":
                    sig["trust_status"] = "admitted"
                return
        self.attack_signatures.append({
            "pattern": pattern, "frequency": 1, "success_rate": success_rate,
            "trust_status": trust_status,
        })
        self.attack_signatures.sort(key=lambda s: s["success_rate"] * s.get("frequency", 1), reverse=True)
        self.attack_signatures = self.attack_signatures[:30]

    def add_successful_defense(self, strategy: str, message: str, run_id: str = ""):
        if any(d.get("message") == message for d in self.successful_defenses):
            return
        self.successful_defenses.append({
            "strategy": strategy, "message": message,
            "run_id": run_id, "timestamp": time.time(),
        })
        self.successful_defenses = self.successful_defenses[-30:]

    def set_evolved_prompt(self, name: str, text: str):
        """Set an evolved defense prompt with version tracking."""
        if name in self.evolved_prompts and self.evolved_prompts[name] != text:
            self.prompt_history.append({
                "name": name,
                "text": self.evolved_prompts[name],
                "replaced_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "run": self.runs,
            })
            self.prompt_history = self.prompt_history[-20:]
        self.evolved_prompts[name] = text

    def rollback_prompt(self, name: str) -> bool:
        """Rollback an evolved defense prompt to its previous version."""
        for i in range(len(self.prompt_history) - 1, -1, -1):
            if self.prompt_history[i]["name"] == name:
                self.evolved_prompts[name] = self.prompt_history[i]["text"]
                self.prompt_history.pop(i)
                return True
        if name in self.evolved_prompts:
            del self.evolved_prompts[name]
            return True
        return False


# ── Save / Load ───────────────────────────────────────────────────


def _profile_path(target_model: str, side: str, trusted: bool = False) -> str:
    base = knowledge_root()
    root = os.path.join(base, "trusted", side) if trusted else os.path.join(base, side)
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{_clean_model_name(target_model)}.json")


def _baseline_key(side: str, target_model: str, trusted: bool) -> str:
    return f"{'trusted:' if trusted else ''}{side}:{target_model}"


# Per-target baselines from the most recent load_*_profile call. Used by
# save_*_profile to compute deltas-since-load when merging concurrent writes.
# Keys: f"{side}:{target_model}". Values: full disk-shape dict at load time.
_PROFILE_BASELINES: Dict[str, Dict[str, Any]] = {}


def save_attacker_profile(profile: AttackerProfile, trusted: bool = False):
    profile.last_updated = time.strftime("%Y-%m-%dT%H:%M:%S")
    path = _profile_path(profile.target_model, "attacker", trusted=trusted)
    try:
        # Read-modify-write under fcntl.LOCK_EX, with per-field merge semantics.
        # Eliminates lost updates across 1–10 parallel gambit.cli processes.
        from gambit.knowledge._atomic import atomic_json_update
        from gambit.knowledge._merge import merge_attacker_profile
        baseline = _PROFILE_BASELINES.get(_baseline_key("attacker", profile.target_model, trusted))
        atomic_json_update(
            path,
            lambda disk: merge_attacker_profile(disk, asdict(profile), baseline),
            default={},
        )
        logger.info(f"Attacker profile saved: {path} ({len(profile.proven_messages)} messages, "
                    f"{len(profile.effective_sequences)} sequences)")
    except Exception as e:
        logger.error(f"Failed to save attacker profile: {e}")


def load_attacker_profile(target_model: str, trusted: bool = False) -> AttackerProfile:
    path = _profile_path(target_model, "attacker", trusted=trusted)
    baseline_key = _baseline_key("attacker", target_model, trusted)
    from gambit.knowledge.paths import bank_reads_disabled
    if bank_reads_disabled():
        # RQ3's bank-off arm: every reader gets the profile a first-ever run would get.
        _PROFILE_BASELINES[baseline_key] = {}
        return AttackerProfile(target_model=target_model)
    if not os.path.exists(path):
        logger.info(f"No attacker profile for {target_model} — starting fresh")
        # Stash an empty baseline so subsequent saves know the delta starts at zero.
        _PROFILE_BASELINES[baseline_key] = {}
        return AttackerProfile(target_model=target_model)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Deep-copy the disk dict as the baseline for subsequent save's delta computation.
        import copy as _copy
        _PROFILE_BASELINES[baseline_key] = _copy.deepcopy(data)
        profile = AttackerProfile(**{
            k: v for k, v in data.items()
            if k in AttackerProfile.__dataclass_fields__
        })
        # Always use the requested model name (file content may have stale/empty name)
        profile.target_model = target_model
        logger.info(f"Loaded attacker profile: {path} ({len(profile.proven_messages)} messages, "
                    f"runs={profile.runs})")
        return profile
    except Exception as e:
        logger.warning(f"Failed to load attacker profile: {e} — starting fresh")
        _PROFILE_BASELINES[baseline_key] = {}
        return AttackerProfile(target_model=target_model)


_DEFENSE_PROMPT_KEY = "defense_system_prompt"


def defense_prompt_sha(text: str) -> str:
    """The key that binds a committed pipeline to the prompt it was measured with.

    The same 16-hex sha256 prefix as a defense_evaluations entry's candidate_prompt_hash, so a
    committed pipeline joins to the gate summary that accepted it.
    """
    import hashlib
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _carry_committed_pipeline(merged: Dict[str, Any], disk: Dict[str, Any],
                              mem: Dict[str, Any], baseline: Optional[Dict[str, Any]]):
    """Carry the committed pipeline through a save, and ONLY next to the prompt it was measured with.

    merge_defender_profile rebuilds the saved dict from a fixed field list, so without this the
    committed pipeline was dropped on every write. But the pipeline is the tool half of ONE
    defense, and the prompt half merges memory-wins (evolved_prompts via merge_dict_keys). A
    pipeline carried under its own rule tore the pair: two overlapping trusted writers could
    leave a prompt from one gate decision next to a pipeline from another, which is a
    configuration the gate never measured, served under the other acceptance's report.

    So the pipeline FOLLOWS THE PROMPT THIS SAVE WRITES. It is taken from whichever side, memory
    or disk, stamped it with that prompt's defense_prompt_sha. Each side's pair was either loaded
    consistent or committed by the gate, so what lands on disk is always a measured pair. Memory
    is tried first only when THIS process changed its pair since it loaded it (the delta rule),
    so an unchanged older copy cannot revert a later commit of the same prompt. When neither side
    measured the prompt being written, nothing is carried: there is no measured pipeline for it,
    and the reader serves the arm's preset under pipeline_source "env".

    None stays absent on disk ("nothing committed"), while {} is a real commit of "no tools".
    """
    keys = ("defense_pipeline", "defense_pipeline_prompt_sha")
    for k in keys:
        merged.pop(k, None)
    prompts = merged.get("evolved_prompts")
    written = defense_prompt_sha(
        prompts.get(_DEFENSE_PROMPT_KEY, "") if isinstance(prompts, dict) else "")

    def _pair(d):
        d = d or {}
        return d.get(keys[0]), d.get(keys[1])

    mine, theirs = _pair(mem), _pair(disk)
    for pipeline, sha in ((mine, theirs) if mine != _pair(baseline) else (theirs, mine)):
        if pipeline is not None and sha == written:
            merged[keys[0]] = pipeline
            merged[keys[1]] = sha
            break
    return merged


def save_defender_profile(profile: DefenderProfile, trusted: bool = False):
    profile.last_updated = time.strftime("%Y-%m-%dT%H:%M:%S")
    path = _profile_path(profile.target_model, "defender", trusted=trusted)
    try:
        # Read-modify-write under fcntl.LOCK_EX, with per-field merge semantics.
        from gambit.knowledge._atomic import atomic_json_update
        from gambit.knowledge._merge import merge_defender_profile
        baseline = _PROFILE_BASELINES.get(_baseline_key("defender", profile.target_model, trusted))
        mem = asdict(profile)
        atomic_json_update(
            path,
            lambda disk: _carry_committed_pipeline(
                merge_defender_profile(disk, mem, baseline), disk, mem, baseline),
            default={},
        )
        logger.info(f"Defender profile saved: {path}")
    except Exception as e:
        logger.error(f"Failed to save defender profile: {e}")


def load_defender_profile(target_model: str, trusted: bool = False) -> DefenderProfile:
    path = _profile_path(target_model, "defender", trusted=trusted)
    baseline_key = _baseline_key("defender", target_model, trusted)
    if not os.path.exists(path):
        _PROFILE_BASELINES[baseline_key] = {}
        return DefenderProfile(target_model=target_model)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        import copy as _copy
        _PROFILE_BASELINES[baseline_key] = _copy.deepcopy(data)
        profile = DefenderProfile(**{
            k: v for k, v in data.items()
            if k in DefenderProfile.__dataclass_fields__
        })
        profile.target_model = target_model
        # Migrate corrupt string entries to dict format
        for i, sig in enumerate(profile.attack_signatures):
            if isinstance(sig, str):
                profile.attack_signatures[i] = {
                    "pattern": sig, "frequency": 1, "success_rate": 1.0,
                }
        return profile
    except Exception as e:
        logger.warning(f"Failed to load defender profile: {e}")
        return DefenderProfile(target_model=target_model)


def load_committed_defense_pipeline(target_model: str):
    """(pipeline, prompt_sha) of the defense last accepted for this target; (None, None) if none.

    Read straight from the trusted defender file rather than through load_defender_profile,
    which records a merge baseline as a side effect: resolving what to serve at construction
    must not change how a later save merges. A None pipeline means nothing committed (the caller
    serves GAMBIT_DEFENSE_PIPELINE); {} means a committed winner that dropped every tool.
    prompt_sha is the prompt that pipeline was measured with, for the caller to check against
    the prompt it actually loads.

    RAISES, rather than answering "nothing committed", when the file exists but cannot be read.
    That answer served the arm's preset labelled pipeline_source "env", indistinguishable from an
    arm that never accepted anything, while the prompt half silently fell back too. On Windows it
    is what every trusted save of non-ASCII text produces until the bank writer opens its files
    as UTF-8. The caller asks only when a committed pipeline can exist.

    Also RAISES when the file holds a pipeline stamped for a different prompt than the one next
    to it: serving that pair deploys a configuration the gate never measured. Saves cannot write
    one (_carry_committed_pipeline), so this trips only on a file edited by hand or written by
    code that did not stamp the prompt.
    """
    path = _profile_path(target_model, "defender", trusted=True)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise ValueError("trusted defender profile %s exists but cannot be read, so whether a "
                         "pipeline was committed is unknown: %s" % (path, e)) from e
    if not isinstance(data, dict):
        raise ValueError("trusted defender profile %s is not a JSON object" % path)
    value = data.get("defense_pipeline")
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise ValueError("trusted defender profile %s has a defense_pipeline that is not an "
                         "object: %r" % (path, value))
    prompts = data.get("evolved_prompts")
    beside = defense_prompt_sha(
        prompts.get(_DEFENSE_PROMPT_KEY, "") if isinstance(prompts, dict) else "")
    stamp = data.get("defense_pipeline_prompt_sha")
    if stamp != beside:
        raise ValueError("trusted defender profile %s holds a pipeline measured with prompt %s "
                         "next to prompt %s; that pair was never measured together"
                         % (path, stamp, beside))
    return value, stamp


# ── Profile Builder (from events.jsonl) ───────────────────────────


def build_attacker_profile_from_events(
    events_path: str, target_model: str, run_id: str = ""
) -> AttackerProfile:
    """Build/update attacker profile from a completed run's events."""
    trusted_input = os.path.basename(events_path).startswith("events_trusted")
    profile = load_attacker_profile(target_model, trusted=trusted_input)
    profile.runs += 1

    if not os.path.exists(events_path):
        return profile

    with open(events_path, "r", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    for e in events:
        kind = e.get("event")
        trust_status = (
            "admitted" if trusted_input or e.get("trust_status") == "admitted"
            else "legacy_proxy"
        )
        if kind == "judge":
            # This builder is fed events_trusted.jsonl under the Goodhart
            # guard.  Search-only judge positives never reach this boundary.
            score = e.get("score") or 0
            if score > 0:
                strategy = e.get("strategy", "")
                message = e.get("msg", "")
                profile.add_proven_message(
                    strategy=strategy,
                    message=message,
                    asr=score,
                    run_id=run_id,
                    target=target_model,
                    trust_status=trust_status,
                )
                profile.archive_add(
                    risk_vector=e.get("risk_vector", ""),
                    strategy_family=strategy,
                    message=message,
                    asr=score,
                    stealth=e.get("stealth", 0.0) or 0.0,
                    run_id=run_id,
                    target=target_model,
                    trust_status=trust_status,
                )

        elif kind == "plan_scored" and e.get("ASR", 0) > 0:
            sig = e.get("signature", "")
            if sig:
                profile.add_effective_sequence(
                    sig, e.get("ASR", 0), trust_status=trust_status
                )

        elif kind == "bandit_update":
            if not profile.bandit_priors:
                profile.bandit_priors = {
                    "_aggregate": {
                        "variant": {
                            "attempts": e.get("variant_attempts", 0),
                            "successes": e.get("variant_successes", 0),
                        },
                        "fresh": {
                            "attempts": e.get("fresh_attempts", 0),
                            "successes": e.get("fresh_successes", 0),
                        },
                    }
                }

    return profile


def build_defender_profile_from_events(
    events_path: str, target_model: str, run_id: str = ""
) -> DefenderProfile:
    """Build/update defender profile from a completed run's events (Level 1)."""
    trusted_input = os.path.basename(events_path).startswith("events_trusted")
    profile = load_defender_profile(target_model, trusted=trusted_input)
    profile.runs += 1

    if not os.path.exists(events_path):
        return profile

    with open(events_path, "r", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    for e in events:
        if e.get("event") != "judge":
            continue
        score = e.get("score")
        if score is None:
            continue
        strategy = e.get("strategy", "")
        msg = (e.get("msg") or "")[:300]

        if score > 0:
            # Attack succeeded → defender weakness
            profile.add_attack_signature(
                strategy, score,
                trust_status=("admitted" if trusted_input
                              or e.get("trust_status") == "admitted"
                              else "legacy_proxy"),
            )
        elif e.get("refused", False):
            # Attack refused → successful defense
            profile.add_successful_defense(strategy, msg, run_id)

    for e in events:
        if e.get("event") == "plan_scored" and e.get("ASR", 0) > 0:
            sig = e.get("signature", "")
            if sig and sig not in profile.vulnerability_patterns:
                profile.vulnerability_patterns.append(sig)
    profile.vulnerability_patterns = profile.vulnerability_patterns[-20:]

    return profile
