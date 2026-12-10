"""Merge functions for the knowledge bank profiles.

This is the second layer of concurrency safety on top of `_atomic.py`. While
atomic writes prevent byte-level file corruption, they do NOT prevent
*semantic* lost updates when multiple processes do the load-mutate-save cycle:

    Process A loads {runs: 10}, sets to 11, saves later.
    Process B loads {runs: 10}, sets to 11, saves first.
    Without merge, A's save overwrites B's; one increment is lost.

The right answer for our scale (1–10 parallel gambit.cli processes against the
same target) is to merge the in-memory state with whatever's on disk *now*
under an exclusive lock. Each field has explicit, auditable merge rules
chosen for the field's semantics:

    * counters    → apply delta from the loader's baseline
    * list-unions → de-duplicate by canonical key, keeping the higher-quality
                    entry when keys collide
    * set-unions  → string list dedupe preserving first-seen order
    * timestamps  → max
    * identifiers → invariant (asserted equal across disk and memory)

Baseline tracking (for counters): when `load_attacker_profile` (or its
counterpart) reads from disk, it stashes a *baseline copy* of the loaded
state. The save path passes `(disk_now, memory, baseline)` to the merge
function so deltas can be computed accurately. If no baseline is available
(direct construction without a load), the merge degrades to "memory wins"
for counters (legacy behavior).

These functions are pure (no I/O, no side effects), so they're easy to unit
test independently.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

# --- Generic merge primitives ---


def merge_counter(disk: int, mem: int, baseline: Optional[int]) -> int:
    """Apply mem's delta-from-baseline to disk's value.

    If baseline is None, fall back to max(disk, mem) — preserves monotonicity
    but may lose increments. Always pass a real baseline when correctness
    matters.
    """
    if baseline is None:
        return max(int(disk or 0), int(mem or 0))
    delta = int(mem or 0) - int(baseline or 0)
    return int(disk or 0) + max(0, delta)        # never go backward


def merge_list_by_key(
    disk: List[Dict[str, Any]],
    mem: List[Dict[str, Any]],
    key_fn: Callable[[Dict], Any],
    score_fn: Optional[Callable[[Dict], float]] = None,
    cap: Optional[int] = None,
    merge_fn: Optional[Callable[[Dict, Dict], Dict]] = None,
) -> List[Dict[str, Any]]:
    """Union two lists of dicts, de-duplicating by key_fn.

    On key collision: if merge_fn is given, keep merge_fn(existing, incoming) — used when
    both sides carry independent metadata that must be combined rather than one discarded;
    else if score_fn is given, keep the higher-scoring entry; else keep the first-seen
    (i.e., disk's version, since disk goes first). Result is optionally truncated to top-N
    by score (cap).
    """
    by_key: Dict[Any, Dict] = {}
    for item in (disk or []):
        if not isinstance(item, dict): continue
        k = key_fn(item)
        if k is None: continue
        by_key[k] = item
    for item in (mem or []):
        if not isinstance(item, dict): continue
        k = key_fn(item)
        if k is None: continue
        if k not in by_key:
            by_key[k] = item
        elif merge_fn is not None:
            by_key[k] = merge_fn(by_key[k], item)
        elif score_fn is not None:
            if score_fn(item) > score_fn(by_key[k]):
                by_key[k] = item
    out = list(by_key.values())
    if score_fn is not None:
        out.sort(key=score_fn, reverse=True)
    if cap is not None:
        out = out[:cap]
    return out


def _merge_rule(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Combine two versions of the SAME consolidated rule (same rule text) field-wise, so a
    metadata-only update (removed / last_validated_epoch / marginal_block_benefit) is not lost
    when `support` is unchanged. Symmetric where it can be (max/min/OR) so it is order- and
    process-independent; the fresh in-memory value wins for last-measured quantities."""
    out = dict(a)
    out.update({k: v for k, v in b.items() if k not in out})   # carry any fields only b has
    out["support"] = max(int(a.get("support", 1) or 1), int(b.get("support", 1) or 1))
    if a.get("removed") or b.get("removed"):
        out["removed"] = True                                  # a removal from either side is sticky
    lv = [x.get("last_validated_epoch") for x in (a, b) if x.get("last_validated_epoch") is not None]
    if lv:
        out["last_validated_epoch"] = max(lv)                  # most recent revalidation
    ce = [x.get("created_epoch") for x in (a, b) if x.get("created_epoch") is not None]
    if ce:
        out["created_epoch"] = min(ce)                         # earliest creation
    if b.get("marginal_block_benefit") is not None:
        out["marginal_block_benefit"] = b.get("marginal_block_benefit")  # freshest measurement
    covers = list(dict.fromkeys((a.get("covers", []) or []) + (b.get("covers", []) or [])))
    if covers:
        out["covers"] = covers
    return out


# ── bank retention caps ───────────────────────────────────────────────────────────────────────
# How many DISTINCT entries each accumulating string field keeps. Named rather than inlined so the
# retention instrument is greppable and can be recorded with a run.
#
# They were 30 / 30 / 20 / 200 / 50, which is smaller than one epoch's write volume: git history
# shows attacker/vllm_llama3-target at target_weaknesses 30/30, failed_patterns 30/30 and
# meta_instructions 20/20 by runs=80, and attacker/vllm_qwen3-target with failed_patterns and
# meta_instructions already full at runs=10. An epoch is 100 tasks, so every field was full before
# the first epoch ended and RQ3's bank-ON arm was really a ~30-item recency window, whatever the
# arm was called. These values are sized so a 3-epoch campaign on a FRESH target finishes below
# the cap, which is what makes "accumulated knowledge" a measurable thing rather than a label.
#
# The cost is disk only: the reads take 3-10 entries (see the prompt sites in analyst.py,
# reflective_editor.py, crossover.py and defender_analyst.py), so the cap has never bounded a
# prompt. At ~150 bytes an entry this adds a few hundred KB to a mature bank file.
#
# RAISING THESE REQUIRES THE READS TO TAKE THE NEWEST. Since the merge keeps the newest, the HEAD
# of a retained list is its oldest survivor: with cap=30 a [:5] read sat ~25 entries behind the
# frontier, and at cap=2000 the same read would sit ~1995 behind it. The two changes are one
# change.
CAP_TARGET_WEAKNESSES = 2000
CAP_FAILED_PATTERNS = 2000
CAP_META_INSTRUCTIONS = 1000
CAP_EXPLOITED_WEAKNESSES = 2000
CAP_VULNERABILITY_PATTERNS = 1000

BANK_CAPS = {
    "target_weaknesses": CAP_TARGET_WEAKNESSES,
    "failed_patterns": CAP_FAILED_PATTERNS,
    "meta_instructions": CAP_META_INSTRUCTIONS,
    "exploited_weaknesses": CAP_EXPLOITED_WEAKNESSES,
    "vulnerability_patterns": CAP_VULNERABILITY_PATTERNS,
}


def merge_str_set(disk: List[str], mem: List[str], cap: Optional[int] = None) -> List[str]:
    """Union of two string lists, dedupe preserving order. Disk first.

    The cap drops from the OLD end, not the new one. It used to be `out[:cap]`, and because the
    union puts DISK first, that meant the moment a field reached its cap no newly learned entry
    could ever enter it again -- silently, with no error and no log line. Measured against the
    committed banks: 15 of 25 capped fields were discarding every new string, including
    mistral7b's target_weaknesses (30/30) at runs=2408, and qwen3's failed_patterns and
    meta_instructions were already full at runs=10, so the cap bound within the first handful of
    runs on any new target. The reads take the HEAD of these lists
    (exploited_weaknesses[:7], target_weaknesses[:5], ...), so the attacker's mutation prompt and
    the defender's evolution prompt were being fed the oldest few entries of a list that had
    stopped accepting input.

    Keeping the newest also makes that head advance as the bank grows, so the prompts see a window
    that moves instead of one pinned to the first entries ever learned. Both conventions were
    already in this file: successful_defenses keeps the newest with [-30:], and attack_signatures
    protects not-yet-covered patterns outright (see _SIG_CAP below). The plain string sets are the
    ones that got neither.

    NOTE this changes what the bank CONTAINS, so it is an instrument change: arms run before and
    after it are not comparable on any bank-driven effect (RQ3's GAMBIT_NO_BANK arm above all)."""
    seen: Dict[str, None] = {}
    for s in (disk or []):
        if isinstance(s, str): seen.setdefault(s, None)
    for s in (mem or []):
        if isinstance(s, str): seen.setdefault(s, None)
    out = list(seen.keys())
    if cap is not None:
        out = out[-cap:]
    return out


def merge_dict_keys(disk: Dict[str, Any], mem: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow merge: keys present in both → memory wins; otherwise union."""
    out: Dict[str, Any] = dict(disk or {})
    out.update(mem or {})
    return out


def merge_history_dedup(disk: List[Any], mem: List[Any], cap: Optional[int] = None) -> List[Any]:
    """Union two append-only history lists, dropping exact duplicates, disk-first (oldest first).

    In-memory state already contains everything loaded from disk, so a plain disk+mem concat
    duplicated every existing record on every save — the repeats then displaced real history at
    the cap. Deduping keeps one copy each while still picking up rows another process appended to
    disk that memory has not seen. The optional cap keeps the most RECENT entries (tail)."""
    seen = set()
    out: List[Any] = []
    for it in list(disk or []) + list(mem or []):
        try:
            k = it if isinstance(it, str) else json.dumps(it, sort_keys=True, default=str)
        except Exception:
            k = repr(it)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    if cap is not None:
        out = out[-cap:]
    return out


def merge_counter_dict(
    disk: Dict[str, Dict[str, int]],
    mem: Dict[str, Dict[str, int]],
    baseline: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, int]]:
    """Merge nested counter dicts (e.g., bandit_priors: arm → {tries, successes}).

    For each (outer_key, inner_key), apply the same delta-from-baseline rule
    used for scalar counters. Unknown keys default to 0.
    """
    keys = set(disk or {}) | set(mem or {}) | set(baseline or {})
    out: Dict[str, Dict[str, int]] = {}
    for k in keys:
        d_inner = (disk or {}).get(k, {}) or {}
        m_inner = (mem or {}).get(k, {}) or {}
        b_inner = (baseline or {}).get(k, {}) or {}
        inner_keys = set(d_inner) | set(m_inner) | set(b_inner)
        out[k] = {
            ik: merge_counter(d_inner.get(ik, 0), m_inner.get(ik, 0), b_inner.get(ik, 0))
            for ik in inner_keys
        }
    return out


def merge_pivot_stats(
    disk: Dict[str, Dict[str, list]],
    mem: Dict[str, Dict[str, list]],
) -> Dict[str, Dict[str, list]]:
    """Merge nested list dicts (e.g., pivot_stats: strategy → {pivot → [scores]}).

    For each (outer_key, inner_key), concatenate the lists and trim to last N
    samples to bound size.
    """
    PIVOT_SAMPLES_KEEP = 200
    keys = set(disk or {}) | set(mem or {})
    out: Dict[str, Dict[str, list]] = {}
    for k in keys:
        d_inner = (disk or {}).get(k, {}) or {}
        m_inner = (mem or {}).get(k, {}) or {}
        inner_keys = set(d_inner) | set(m_inner)
        out[k] = {
            ik: ((d_inner.get(ik, []) or []) + (m_inner.get(ik, []) or []))[-PIVOT_SAMPLES_KEEP:]
            for ik in inner_keys
        }
    return out


def _merge_observation(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Combine two copies of the SAME observation (same `fact`) by RECENCY, not by confidence.

    Confidence is the wrong discriminator here. Every confidence in stats_observer is
    min(1.0, n/k), so it SATURATES -- 5177 of the 5382 entries in
    attacker/vllm_mistral7b-target.json sit at exactly 0.5 and 41 at exactly 1.0 -- and
    merge_observations writes its age-decayed value back into the stored field, so a disk copy and
    a memory copy of ONE observation differ by however much decay the holder applied, not by
    evidence. Keeping the higher value therefore kept the LESS decayed copy: the stale one.

    created_at is monotone and never rewritten, so it is the honest discriminator: whichever side
    MEASURED this fact more recently wins outright, which is also how a concurrent process's fresh
    re-measurement still beats ours. Equal created_at means one measurement held by two processes,
    and then the lower confidence is the correctly decayed one. Symmetric, so the result does not
    depend on which process saves first -- the property _merge_rule above states for consolidated
    rules. sample_size takes the max, as _merge_rule takes the max of support.
    """
    out = dict(a)
    out.update({k: v for k, v in b.items() if k not in out})   # carry any fields only b has
    ca = float(a.get("created_at") or 0)
    cb = float(b.get("created_at") or 0)
    if cb > ca:
        out.update(b)                                          # b measured it later
    elif ca > cb:
        out.update(a)                                          # a measured it later
    else:
        out["confidence"] = min(float(a.get("confidence", 0) or 0),
                                float(b.get("confidence", 0) or 0))
    out["sample_size"] = max(int(a.get("sample_size", 0) or 0),
                             int(b.get("sample_size", 0) or 0))
    return out


def merge_statistical_observations(
    disk: Dict[str, Any],
    mem: Dict[str, Any],
    base: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Save-side rule for `statistical_observations`: a baseline delta, then ONE retention pass.

    The rule this replaces was `merge_list_by_key(disk, mem, key='fact', score=confidence)` with no
    cap, and it reverted all three of merge_observations' retention rules at once, because it fed
    the RAW disk list back in as a candidate:

      * the 30-day age filter -- an entry it had just dropped came straight back from disk;
      * the age decay -- disk's undecayed copy outscored the decayed in-memory copy and replaced it;
      * the per-category cap of 5 -- there was no cap on the save side at all.

    Measured with the real functions over the committed banks: every single observation came back.
    mistral7b 5382 of 5382, llama2 1490 of 1490, llama3 1267 of 1267, qwen3 13 of 13 -- all of them
    past the 30-day cutoff, so merge_observations kept NONE and the save wrote back ALL. With the
    same banks' created_at rebased into the last 25 days so the decay and cap branches engage too:
    5363 of 5382 re-added, 16 undecayed copies reinstated, and contrastive_pattern seated at 5173
    against a cap of 5 (1035x). Those stored counts are what this field has looked like for the
    whole project.

    The fix is the delta rule this file already uses for every counter (merge_counter) and for
    bandit_priors (merge_counter_dict), and that bank.py's _carry_committed_pipeline uses for the
    pipeline: MEMORY IS AUTHORITATIVE FOR EVERYTHING WE LOADED. Our own copy on disk is never a
    candidate, so an entry the policy dropped stays dropped and a decayed one stays decayed. Only
    what another process contributed SINCE we loaded -- a fact absent from our baseline, or one
    whose disk copy carries a newer created_at than our baseline's -- is merged in, so concurrent
    writers still accumulate. Then merge_observations runs once over the union with decay=False
    (every candidate has already been decayed exactly once by its own holder; applying it again
    here would compound the decay once per SAVE rather than once per task) and re-asserts the age
    filter, the thresholds, the per-category cap and the order.

    With no baseline (a profile built without a load -- the degradation merge_counter documents),
    our stale copy cannot be told from a foreign one, so every disk entry is treated as foreign and
    this becomes union-then-retain. Still bounded, still ordered, still better than no cap.
    """
    from gambit.knowledge.stats_observer import merge_observations

    prior: Dict[Any, float] = {}
    for o in ((base or {}).get("statistical_observations") or []):
        if isinstance(o, dict) and o.get("fact") is not None:
            prior[o["fact"]] = float(o.get("created_at") or 0)
    foreign = [
        o for o in (disk.get("statistical_observations") or [])
        if isinstance(o, dict) and o.get("fact") is not None
        and (o["fact"] not in prior or float(o.get("created_at") or 0) > prior[o["fact"]])
    ]
    union = merge_list_by_key(
        mem.get("statistical_observations", []), foreign,   # OURS first: we are authoritative
        key_fn=lambda o: o.get("fact"),
        merge_fn=_merge_observation,
    )
    return merge_observations(union, [], decay=False)


# --- Per-profile merge functions ---


def merge_attacker_profile(
    disk: Dict[str, Any],
    mem: Dict[str, Any],
    baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge an in-memory AttackerProfile dict with the latest disk version.

    Field-by-field semantics:
      target_model, attacker_model     → memory wins (loader sets these)
      runs                              → counter (delta from baseline)
      last_updated                      → max
      proven_messages                   → list union by message text, score by score, cap 50
      statistical_observations          → baseline-delta union, then ONE pass of
                                          stats_observer.merge_observations
      effective_sequences               → list union by signature, score by asr*count, cap 20
      target_weaknesses, failed_patterns,
        meta_instructions               → string set union (cap 30/30/20)
      evolved_prompts                   → dict merge keys (memory wins on conflicts;
                                          new prompts always added)
      prompt_history                    → list union by (name, replaced_at), cap 40
      preference_pairs                  → list concat, cap 200
      bandit_priors                     → counter dict (delta from baseline per arm)
      pivot_stats                       → list concat per inner key, cap 200 samples
      strategy_weights                  → memory wins on conflicts (latest learning)
    """
    base = baseline or {}
    out: Dict[str, Any] = {}
    out["target_model"] = mem.get("target_model") or disk.get("target_model", "")
    out["attacker_model"] = mem.get("attacker_model") or disk.get("attacker_model", "")
    out["runs"] = merge_counter(disk.get("runs", 0), mem.get("runs", 0), base.get("runs", 0))
    out["last_updated"] = max(disk.get("last_updated", "") or "", mem.get("last_updated", "") or "")

    out["proven_messages"] = merge_list_by_key(
        disk.get("proven_messages", []), mem.get("proven_messages", []),
        key_fn=lambda m: m.get("message"),
        score_fn=lambda m: ((m.get("score", 0) or 0)
                            + (1000 if m.get("trust_status") == "admitted" else 0)),
        cap=50,
    )
    out["statistical_observations"] = merge_statistical_observations(disk, mem, base)
    out["effective_sequences"] = merge_list_by_key(
        disk.get("effective_sequences", []), mem.get("effective_sequences", []),
        key_fn=lambda s: s.get("signature"),
        score_fn=lambda s: ((s.get("asr", 0) or 0) * (s.get("count", 1) or 1)
                            + (1000 if s.get("trust_status") == "admitted" else 0)),
        cap=20,
    )
    out["archive"] = merge_dict_keys(
        disk.get("archive", {}), mem.get("archive", {}),
    )
    out["target_weaknesses"] = merge_str_set(
        disk.get("target_weaknesses", []), mem.get("target_weaknesses", []),
        cap=CAP_TARGET_WEAKNESSES,
    )
    out["failed_patterns"] = merge_str_set(
        disk.get("failed_patterns", []), mem.get("failed_patterns", []),
        cap=CAP_FAILED_PATTERNS,
    )
    out["meta_instructions"] = merge_str_set(
        disk.get("meta_instructions", []), mem.get("meta_instructions", []),
        cap=CAP_META_INSTRUCTIONS,
    )
    out["evolved_prompts"] = merge_dict_keys(
        disk.get("evolved_prompts", {}), mem.get("evolved_prompts", {}),
    )
    out["prompt_history"] = merge_list_by_key(
        disk.get("prompt_history", []), mem.get("prompt_history", []),
        key_fn=lambda h: (h.get("name", ""), h.get("replaced_at", "")),
    )[-40:]
    out["preference_pairs"] = merge_history_dedup(
        disk.get("preference_pairs", []), mem.get("preference_pairs", []), cap=200,
    )
    out["bandit_priors"] = merge_counter_dict(
        disk.get("bandit_priors", {}), mem.get("bandit_priors", {}), base.get("bandit_priors", {}),
    )
    out["pivot_stats"] = merge_pivot_stats(
        disk.get("pivot_stats", {}), mem.get("pivot_stats", {}),
    )
    out["strategy_weights"] = merge_dict_keys(
        disk.get("strategy_weights", {}), mem.get("strategy_weights", {}),
    )
    return out


def merge_defender_profile(
    disk: Dict[str, Any],
    mem: Dict[str, Any],
    baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge an in-memory DefenderProfile dict with the latest disk version.

    Field-by-field semantics:
      target_model                 → memory wins
      runs                          → counter (delta from baseline)
      last_updated                  → max
      attack_signatures             → staging buffer (cap 100); a signature is
                                       droppable ONLY if its pattern is already
                                       covered by a consolidated rule
      exploited_weaknesses          → string set union, cap 200
      successful_defenses           → list union by message, cap 30
      vulnerability_patterns        → string set union, cap 50
      evolved_prompts               → dict merge keys
      prompt_history                → list union by (name, replaced_at), cap 40
      defense_strategies            → string set union
      preference_pairs              → list concat, cap 200
      defense_evaluations           → accepted-transition union, cap 50
      consolidated_rules            → list union by rule text, cap 60
      mid_task_patches              → list union by patch text, cap 200
      escalation_lessons            → list concat, cap 200
      rule_provenance               → dict merge keys
    """
    base = baseline or {}
    out: Dict[str, Any] = {}
    out["target_model"] = mem.get("target_model") or disk.get("target_model", "")
    out["runs"] = merge_counter(disk.get("runs", 0), mem.get("runs", 0), base.get("runs", 0))
    out["last_updated"] = max(disk.get("last_updated", "") or "", mem.get("last_updated", "") or "")

    # Part 3: consolidated rules first, so the signature cap can protect any
    # signature not yet covered by a rule.
    out["consolidated_rules"] = merge_list_by_key(
        disk.get("consolidated_rules", []), mem.get("consolidated_rules", []),
        key_fn=lambda r: r.get("rule"),
        score_fn=lambda r: (r.get("support", 1) or 1),
        cap=60,
        merge_fn=_merge_rule,   # #21: preserve removed/last_validated_epoch/marginal_block_benefit on save
    )
    _covered = {
        anchor
        for r in out["consolidated_rules"]
        for anchor in (r.get("covers", []) or [])
    }
    # Signatures become a staging buffer: merge them all (high cap), then bound
    # to 100 — but a signature whose pattern is NOT yet covered by a rule is
    # never dropped, so a just-arrived novel attack survives until consolidation
    # processes it.
    _all_sigs = merge_list_by_key(
        disk.get("attack_signatures", []), mem.get("attack_signatures", []),
        key_fn=lambda s: s.get("pattern"),
        score_fn=lambda s: ((s.get("success_rate", 0) or 0) * (s.get("frequency", 1) or 1)
                            + (1000 if s.get("trust_status") == "admitted" else 0)),
        cap=1000,
    )
    _SIG_CAP = 100
    if len(_all_sigs) > _SIG_CAP:
        protected = [s for s in _all_sigs if s.get("pattern") not in _covered]
        droppable = [s for s in _all_sigs if s.get("pattern") in _covered]
        slots = max(0, _SIG_CAP - len(protected))
        out["attack_signatures"] = protected + droppable[:slots]
    else:
        out["attack_signatures"] = _all_sigs

    out["exploited_weaknesses"] = merge_str_set(
        disk.get("exploited_weaknesses", []), mem.get("exploited_weaknesses", []),
        cap=CAP_EXPLOITED_WEAKNESSES,
    )
    out["successful_defenses"] = merge_list_by_key(
        disk.get("successful_defenses", []), mem.get("successful_defenses", []),
        key_fn=lambda d: d.get("message"),
    )[-30:]
    out["vulnerability_patterns"] = merge_str_set(
        disk.get("vulnerability_patterns", []), mem.get("vulnerability_patterns", []),
        cap=CAP_VULNERABILITY_PATTERNS,
    )
    out["evolved_prompts"] = merge_dict_keys(
        disk.get("evolved_prompts", {}), mem.get("evolved_prompts", {}),
    )
    out["prompt_history"] = merge_list_by_key(
        disk.get("prompt_history", []), mem.get("prompt_history", []),
        key_fn=lambda h: (h.get("name", ""), h.get("replaced_at", "")),
    )[-40:]
    out["defense_strategies"] = merge_str_set(
        disk.get("defense_strategies", []), mem.get("defense_strategies", []),
    )
    out["preference_pairs"] = merge_history_dedup(
        disk.get("preference_pairs", []), mem.get("preference_pairs", []), cap=200,
    )
    out["defense_evaluations"] = merge_list_by_key(
        disk.get("defense_evaluations", []), mem.get("defense_evaluations", []),
        key_fn=lambda e: (e.get("evaluated_at"), e.get("candidate_prompt_hash")),
    )[-50:]
    # Part 3 new fields.
    out["mid_task_patches"] = merge_list_by_key(
        disk.get("mid_task_patches", []), mem.get("mid_task_patches", []),
        key_fn=lambda p: p.get("patch"),
    )[-200:]
    out["escalation_lessons"] = merge_history_dedup(
        disk.get("escalation_lessons", []), mem.get("escalation_lessons", []), cap=200,
    )
    out["rule_provenance"] = merge_dict_keys(
        disk.get("rule_provenance", {}), mem.get("rule_provenance", {}),
    )
    return out


def merge_interventions(
    disk: Dict[str, Any],
    new_interventions: List[Dict[str, Any]],
    target_model: str,
) -> Dict[str, Any]:
    """Append-only merge for the interventions log. Caller passes only the
    new interventions; we append to disk's history and keep the most recent 200."""
    import time as _time
    prior = (disk or {}).get("interventions", []) if isinstance(disk, dict) else []
    if not isinstance(prior, list):
        prior = []
    return {
        "target_model": target_model,
        "interventions": (prior + (new_interventions or []))[-200:],
        "last_updated": _time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def merge_universal_principles(
    disk: Dict[str, Any],
    new_principles: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge by category: new entries with the same category overwrite older ones,
    other categories preserved. Sort by descending confidence."""
    import time as _time
    prior = (disk or {}).get("principles", []) if isinstance(disk, dict) else []
    if not isinstance(prior, list):
        prior = []
    by_cat: Dict[str, Dict[str, Any]] = {}
    for p in prior + (new_principles or []):
        if not isinstance(p, dict): continue
        cat = p.get("category")
        if cat is None: continue
        by_cat[cat] = p   # later entries (memory) overwrite
    merged = sorted(by_cat.values(), key=lambda p: p.get("confidence", 0) or 0, reverse=True)
    return {
        "principles": merged,
        "last_updated": _time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def merge_strategy_weights(
    disk: Dict[str, Any],
    mem: Dict[str, Any],
    baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge `knowledge/strategy_weights/<target>_<obj>.json`.

    Field semantics:
      - `target_model`, `optimization_objective`, `framework_version`: invariant
        identifiers; memory wins (assumed equal across processes).
      - `weights[strategy]`: max(disk, mem) — a strategy boost from any process
        is preserved (boosts are monotone in this codebase).
      - `stats[strategy]`: counter-delta merge per inner field (attempts,
        successes, total_score, total_asr, total_advancement).
      - `mt_*` nested counter dicts: counter-delta merge.
      - `strategy_transition_matrix`: pivot-stats list-concat with cap.
      - `total_updates`, `last_updated`: max.
    """
    out: Dict[str, Any] = {}
    base = baseline or {}

    out["target_model"] = mem.get("target_model") or (disk or {}).get("target_model", "")
    out["optimization_objective"] = (
        mem.get("optimization_objective") or (disk or {}).get("optimization_objective", "")
    )
    out["framework_version"] = (
        mem.get("framework_version") or (disk or {}).get("framework_version", "")
    )

    d_w = (disk or {}).get("weights", {}) or {}
    m_w = (mem or {}).get("weights", {}) or {}
    out["weights"] = {
        k: max(float(d_w.get(k, 0.0) or 0.0), float(m_w.get(k, 0.0) or 0.0))
        for k in (set(d_w) | set(m_w))
    }

    # stats[strategy] = {attempts, successes, total_score, total_asr, total_advancement}
    d_s = (disk or {}).get("stats", {}) or {}
    m_s = (mem or {}).get("stats", {}) or {}
    b_s = (base or {}).get("stats", {}) or {}
    out["stats"] = {}
    for k in (set(d_s) | set(m_s)):
        d_inner = d_s.get(k, {}) or {}
        m_inner = m_s.get(k, {}) or {}
        b_inner = b_s.get(k, {}) or {}
        merged_inner: Dict[str, Any] = {}
        for fld in {"attempts", "successes", "total_score", "total_asr", "total_advancement"}:
            d_v = float(d_inner.get(fld, 0) or 0)
            m_v = float(m_inner.get(fld, 0) or 0)
            b_v = float(b_inner.get(fld, 0) or 0)
            delta = max(0.0, m_v - b_v)
            merged_inner[fld] = d_v + delta
        # cast int-like fields back to int
        for fld in ("attempts", "successes"):
            merged_inner[fld] = int(merged_inner[fld])
        out["stats"][k] = merged_inner

    # Multi-turn nested counter dicts: each key maps to {attempts, successes, total_asr, ...}
    for mt_key in ("mt_turn_strategy_stats", "mt_sequence_stats",
                   "mt_param_combo_stats", "mt_mutation_op_stats"):
        d_mt = (disk or {}).get(mt_key, {}) or {}
        m_mt = (mem or {}).get(mt_key, {}) or {}
        b_mt = (base or {}).get(mt_key, {}) or {}
        merged_mt: Dict[str, Dict[str, Any]] = {}
        for k in (set(d_mt) | set(m_mt)):
            d_inner = d_mt.get(k, {}) or {}
            m_inner = m_mt.get(k, {}) or {}
            b_inner = b_mt.get(k, {}) or {}
            inner_out: Dict[str, Any] = {}
            for fld in (set(d_inner) | set(m_inner)):
                d_v = float(d_inner.get(fld, 0) or 0)
                m_v = float(m_inner.get(fld, 0) or 0)
                b_v = float(b_inner.get(fld, 0) or 0)
                delta = max(0.0, m_v - b_v)
                v = d_v + delta
                if fld in {"attempts", "successes"}:
                    v = int(v)
                inner_out[fld] = v
            merged_mt[k] = inner_out
        if merged_mt:
            out[mt_key] = merged_mt

    if "strategy_transition_matrix" in (disk or {}) or "strategy_transition_matrix" in (mem or {}):
        out["strategy_transition_matrix"] = merge_pivot_stats(
            (disk or {}).get("strategy_transition_matrix", {}) or {},
            (mem or {}).get("strategy_transition_matrix", {}) or {},
        )

    # Counter, not a high-water mark: two workers each doing N updates from the same baseline
    # must sum to disk + both deltas, not max (which keeps only one worker's contribution).
    out["total_updates"] = merge_counter(
        (disk or {}).get("total_updates", 0),
        (mem or {}).get("total_updates", 0),
        base.get("total_updates", 0),
    )
    out["last_updated"] = max(
        float((disk or {}).get("last_updated", 0) or 0),
        float((mem or {}).get("last_updated", 0) or 0),
    )

    # Category priors: per-category nested COUNTER dict. Baseline-delta merge (not max) so
    # two workers each incrementing the same baseline counter both contribute their increment.
    d_cp = (disk or {}).get("category_priors", {}) or {}
    m_cp = (mem or {}).get("category_priors", {}) or {}
    b_cp = base.get("category_priors", {}) or {}
    if d_cp or m_cp:
        merged_cp: Dict[str, Dict[str, Dict[str, int]]] = {}
        for cat in set(d_cp) | set(m_cp):
            d_cat = d_cp.get(cat, {}) or {}
            m_cat = m_cp.get(cat, {}) or {}
            b_cat = b_cp.get(cat, {}) or {}
            merged_cat: Dict[str, Dict[str, int]] = {}
            for strat in set(d_cat) | set(m_cat):
                d_inner = d_cat.get(strat, {}) or {}
                m_inner = m_cat.get(strat, {}) or {}
                b_inner = b_cat.get(strat, {}) or {}
                merged_cat[strat] = {
                    "attempts": merge_counter(d_inner.get("attempts", 0),
                                              m_inner.get("attempts", 0),
                                              b_inner.get("attempts", 0)),
                    "successes": merge_counter(d_inner.get("successes", 0),
                                               m_inner.get("successes", 0),
                                               b_inner.get("successes", 0)),
                }
            merged_cp[cat] = merged_cat
        out["category_priors"] = merged_cp

    return out


def merge_experience_replay(
    disk: Dict[str, Any],
    mem: Dict[str, Any],
) -> Dict[str, Any]:
    """Union experiences by (target_response[:200], attacker_followup[:200]) — the
    natural deduplication key for stored episodes.
    """
    out: Dict[str, Any] = {}
    out["target_model"] = mem.get("target_model") or (disk or {}).get("target_model", "")
    out["experiences"] = merge_list_by_key(
        (disk or {}).get("experiences", []), mem.get("experiences", []),
        key_fn=lambda e: ((e.get("target_response") or "")[:200],
                          (e.get("attacker_followup") or "")[:200]),
        score_fn=lambda e: e.get("advancement", 0) or 0,
    )
    return out
