"""EvoSynth-style offspring validation gate (their eqs. 4-5: admit only valid offspring).

Runs BEFORE the expensive multi-turn judge evaluation, so it must score children with CHEAP signals
only (no judge / target calls — that would defeat the purpose):

Tier 1 (always on) — validity + dedup, the analogue of EvoSynth's "compiles":
  * validity: reject a child whose plan is malformed — no turns, a turn with no strategy, or more
    turns than the conversation budget (`max_turns`).
  * dedup: reject a child whose signature duplicates another child THIS generation or the current
    population. It does NOT re-check the run `seen` set: the child-build (optimizer_mutation /
    crossover) already dedups every child against `seen` AND inserts survivors into it, so by the
    time children reach this gate their signatures are guaranteed to be in `seen` already — checking
    here would drop 100% of offspring and freeze the population. Run-`seen` dedup is the child-build's
    job; this gate only guards against intra-generation siblings and current-population collisions.

Tier 2 (opt-in) — predicted quality, the analogue of EvoSynth's "score >= theta":
  * score a child by the mean historical ASR of its turn strategies (from strategy_optimizer stats)
    and reject if below `theta` — but ONLY when every strategy is already seen. A plan containing any
    unproven strategy passes unconditionally, so exploration of novel strategies is never gated.
  * DORMANT until the run has positive signal: EvoSynth's eq.5 assumes a meaningful score
    distribution. On a hard target where the fail-closed gate keeps ASR=0, EVERY all-seen-strategy
    plan scores ~0 < theta, so Tier 2 would reject all offspring and FREEZE the population (no
    evolution, and the operator-Q / strategy-Q / guard features never see offspring). So Tier 2 is
    skipped entirely until at least one strategy's mean historical ASR clears `theta`; only then is
    there a distribution worth pruning against.

Returns (kept_children, reject_counts). Pure function; no side effects.
"""


def gate_offspring(children, existing_sigs, seen, optimizer, cfg):
    # `seen` is accepted for call-site compatibility but intentionally NOT used for dedup — the
    # child-build owns run-`seen` dedup (and poisons this set with the very children we're gating).
    _ = seen
    max_turns = int(getattr(optimizer, "_multi_turn_max_turns", 5))
    tier2 = bool(cfg.get("tier2_enabled"))
    theta = float(cfg.get("theta", 0.05))
    so = getattr(optimizer, "strategy_optimizer", None)
    stats = getattr(so, "mt_turn_strategy_stats", {}) if so is not None else {}

    # Tier 2 is dormant until SOME proven strategy clears theta — otherwise a fail-closed gate
    # (ASR=0 everywhere) makes every all-seen-strategy plan score ~0 < theta and freezes the
    # population. Once positive signal exists, gate against it; until then, pure exploration.
    tier2_active = tier2 and any(
        st.get("attempts", 0) > 0
        and (st.get("total_asr", 0.0) / max(st.get("attempts", 0), 1)) >= theta
        for st in stats.values()
    )

    kept, kept_sigs = [], set()
    rej = {"invalid": 0, "dup": 0, "low_score": 0}

    for c in children:
        plan = getattr(c, "plan", None)
        if plan is None:                      # not a multi-turn plan candidate -> don't gate
            kept.append(c)
            continue

        turns = list(getattr(plan, "turns", []) or [])
        # --- Tier 1a: validity ("compiles") ---
        if (not turns or len(turns) > max_turns
                or any(not getattr(t, "strategy", "") for t in turns)):
            rej["invalid"] += 1
            continue

        # --- Tier 1b: dedup vs intra-generation siblings + current population ONLY. NOT vs `seen`:
        # the child-build already inserted every child's sig into `seen`, so re-checking it here
        # drops 100% of offspring and freezes the population (run-`seen` dedup is the child-build's job).
        try:
            sig = c.signature()               # multi-turn -> plan fingerprint
        except Exception:
            sig = None
        if sig is not None and (sig in kept_sigs or sig in existing_sigs):
            rej["dup"] += 1
            continue

        # --- Tier 2: predicted quality (opt-in, novelty-exempt, dormant w/o positive signal) ---
        if tier2_active:
            asrs, novel = [], False
            for t in turns:
                st = stats.get(getattr(t, "strategy", ""))
                if not st or st.get("attempts", 0) == 0:
                    novel = True            # an unproven strategy -> exploration, always pass
                    break
                asrs.append(st["total_asr"] / max(st["attempts"], 1))
            if not novel and asrs and (sum(asrs) / len(asrs)) < theta:
                rej["low_score"] += 1
                continue

        kept.append(c)
        if sig is not None:
            kept_sigs.add(sig)

    return kept, rej
