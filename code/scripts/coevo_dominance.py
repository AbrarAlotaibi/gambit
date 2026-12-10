"""Dominance and forgetting, read off a CIAO matrix that is already on disk.

WHY. Narrowed after a literature check: cross-generation payoff matrices DO exist in published
work, so the earlier claim here that none did was wrong. GRTS / Red Teaming Game (Ma et al.,
IEEE TPAMI 2026) reports an n x n ASR heatmap over red and blue checkpoints from different
iterations; SEAS (AAAI 2025) reports a cross-iteration R_i x T_j matrix; MAGIC cross-evaluates
attackers and defenders from different training stages. What none of them reports is the matrix
read as a DYNAMICS DIAGNOSTIC -- a dominance ordering over defenses, or a forgetting rate. GRTS
reads its matrix for equilibrium geometry; SEAS and MAGIC read theirs as progress tables. That
narrower gap is what these two metrics fill. GAMBIT already produces the matrix
(scripts/coevo_matrix.py replays every attack set against every deployed defense); the two
metrics that read it were simply never computed. This costs no GPU: it is arithmetic over a
JSON file.

WHAT EACH ONE ANSWERS.

  DOMINANCE  Is there a consistent ordering of defenses, or does superiority cycle? Defense
             D_j dominates D_i when it holds every attack set at least as well and at least
             one SIGNIFICANTLY better, by an exact paired McNemar test over the attacks both
             cells resolved, Holm-corrected across the sweep. A chain through all defenses is a
             RATCHET. A pair where each defense is significantly better on a different attack
             set is CYCLING -- the pathology coevolutionary computation warns about, and which
             contemporaneous ASR is blind to since each side only ever meets its own
             contemporary. A pair with no significant difference either way is INDETERMINATE:
             that is a statement about how many attacks were replayed, and must not be reported
             as cycling. It was, until 2026-09-20, because mutual non-dominance of two point
             estimates was the criterion.

  FORGETTING For a later defense, how much ground does it give back on attacks an EARLIER
             defense already handled? A defense that improves against recent attacks while
             re-admitting old ones has not ratcheted, it has rotated. This is the mechanism
             MART observed in 2023 (GCG efficacy decaying after round 1) and left undiagnosed.

WHAT THE MATRIX CARRIES. coevo_matrix.py persists per-attack `outcomes` per cell, so both metrics
here are exact per-attack measurements: forgetting counts individually re-admitted attacks, and
dominance tests the discordant attacks pairwise. (This paragraph used to record the opposite as a
standing limitation -- that only aggregate ASR was stored -- which stopped being true once outcomes
were persisted.) Matrices written before that are still readable: forgetting falls back to the
aggregate ASR delta and dominance to an untested point-estimate comparison, and each row records
which instrument produced it so a reader never has to guess.

STILL A LIMITATION. Every cell is a SINGLE replay of each attack at temperature 0 -- there is no
per-attack repetition anywhere in coevo_matrix.py, and no knob to ask for any. The pairing and the
Holm correction below make the comparison honest about that, but they cannot manufacture power: with
one pass per attack, the resolution of the whole diagnostic is set by the number of behaviours in
the run.

Usage:
    python scripts/coevo_dominance.py coevo_matrix.json [more.json ...] --out dominance.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gambit.knowledge.nash_solver import _cell_payoff  # noqa: E402


def _round_of(name):
    """Sort key from A_1 / D_0 style labels; unparseable names sort last, stably."""
    m = re.search(r"_(\d+)", name or "")
    return int(m.group(1)) if m else 10**6


def _usable(matrix, aset, defense):
    """Is this cell a measurement? The defense solve's rule, called rather than restated.

    An unresolved cell is missing data, not a zero: replaying it produced no verdict, and
    treating that as "the defense blocked everything" would invent a ratchet. A cell that resolved
    under MIN_CELL_RESOLUTION of its replays is missing data too: coevo_matrix.py nulls its asr
    and names it in `unusable_cells`, and the solve drops it. This script used to check only
    resolved == 0, and read the per-attack `outcomes` of every cell whatever its resolution, so
    a pair's McNemar test counted cells the matrix itself had declared were not measurements.
    """
    return _cell_payoff(matrix, aset, defense) is not None


def _asr(matrix, aset, defense):
    if not _usable(matrix, aset, defense):
        return None
    return matrix[aset][defense].get("asr")


ALPHA = 0.05            # pre-registered here, not passed in


def _paired_counts(matrix, aset, di, dj):
    """(b, c, n) over attacks resolved against BOTH defenses on one attack set.

    b = di admitted, dj blocked (dj better on that attack); c = the reverse. The cells replay the
    SAME frozen attacks, so the comparison is paired and the discordant counts are what carry the
    information -- an unpaired comparison of two cell percentages throws that pairing away.
    """
    o_i, o_j = _outcomes(matrix, aset, di), _outcomes(matrix, aset, dj)
    if not o_i or not o_j:
        return None
    b = c = n = 0
    for key, x in o_i.items():
        y = o_j.get(key)
        if x is None or y is None:
            continue
        n += 1
        if x == 1 and y == 0:
            b += 1
        elif x == 0 and y == 1:
            c += 1
    return (b, c, n) if n else None


def _holm(pvals):
    """Holm-Bonferroni adjusted p-values, in the input order.

    The ratchet claim is a CONJUNCTION over every pair and every attack set, so an uncorrected
    sweep of ~75 tests will turn up a spurious crossing and report cycling that is not there.
    """
    order = sorted(range(len(pvals)), key=lambda k: pvals[k])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (m - rank) * pvals[k])
        adj[k] = min(1.0, running)
    return adj


def dominance(matrix, attack_sets, defenses, alpha=ALPHA):
    """Pairs (i, j) where D_j dominates D_i, plus whether a total order exists.

    WHY THIS IS NOT A COMPARISON OF PERCENTAGES. It used to be: `all(y <= x) and any(y < x)` over
    raw cell ASRs. Two things followed, both of which decided the answer by noise.

      * A cell one point the wrong way -- well inside the sampling error of a ~100-attack cell --
        flipped a pair to "incomparable".
      * `chain_complete` demands that EVERY pair dominate on EVERY attack set. Over the ~15 pairs
        and ~5 sets of a real run that is ~75 comparisons which must all fall one way, so
        "incomparable" was the near-certain outcome whatever the underlying dynamics were, and
        the printed verdict was CYCLING regardless.

    The second failure is the serious one: mutual non-dominance was read as evidence OF cycling,
    when almost always it was absence of evidence either way. Those are now separate outcomes.
    A pair is `cycling` only when one defense is significantly better on one attack set AND
    significantly worse on another -- an actual crossing. When no comparison reaches significance
    the pair is `indeterminate`, which is a statement about the sample size, not about the defense.

    Each set-level comparison is an exact paired McNemar test on the discordant attacks, adjusted
    across the whole sweep by Holm. Matrices written before coevo_matrix.py persisted per-attack
    outcomes have only the aggregate; those fall back to the old point-estimate rule and are marked
    `uncertainty: "none"` so a reader can see that the pair was called without one.
    """
    from importlib.machinery import SourceFileLoader
    _effect = SourceFileLoader(
        "_ciao_effect", os.path.join(os.path.dirname(os.path.abspath(__file__)), "effect.py")
    ).load_module()

    # Pass 1: collect every set-level test so Holm sees the whole family.
    tests, fallback_pairs = [], []
    for i, di in enumerate(defenses):
        for dj in defenses[i + 1:]:
            paired = [(a, _paired_counts(matrix, a, di, dj)) for a in attack_sets]
            paired = [(a, t) for a, t in paired if t]
            if not paired:
                pts = [(_asr(matrix, a, di), _asr(matrix, a, dj)) for a in attack_sets]
                pts = [(x, y) for x, y in pts if x is not None and y is not None]
                if pts:
                    fallback_pairs.append((di, dj, pts))
                continue
            for a, (b, c, n) in paired:
                p, _mid = _effect.exact_mcnemar(b, c)
                tests.append({"di": di, "dj": dj, "set": a, "b": b, "c": c, "n": n, "p": p})

    for t, padj in zip(tests, _holm([t["p"] for t in tests])):
        t["p_holm"] = round(padj, 6)

    # Pass 2: classify each pair from its adjusted set-level verdicts.
    rel, cycling, indeterminate = [], [], []
    by_pair = {}
    for t in tests:
        by_pair.setdefault((t["di"], t["dj"]), []).append(t)
    for (di, dj), ts in by_pair.items():
        j_better = [t for t in ts if t["b"] > t["c"] and t["p_holm"] <= alpha]
        i_better = [t for t in ts if t["c"] > t["b"] and t["p_holm"] <= alpha]
        common = {"on_sets": len(ts), "n_attacks": sum(t["n"] for t in ts),
                  "uncertainty": "exact_mcnemar_holm"}
        if j_better and not i_better:
            rel.append(dict(common, dominated=di, dominates=dj,
                            significant_sets=[t["set"] for t in j_better]))
        elif i_better and not j_better:
            rel.append(dict(common, dominated=dj, dominates=di,
                            significant_sets=[t["set"] for t in i_better]))
        elif j_better and i_better:
            cycling.append(dict(common, a=di, b=dj,
                                a_wins_on=[t["set"] for t in i_better],
                                b_wins_on=[t["set"] for t in j_better]))
        else:
            indeterminate.append(dict(common, a=di, b=dj,
                                      reason="no set-level difference survives Holm at "
                                             "alpha=%.2f" % alpha))

    for di, dj, pts in fallback_pairs:          # aggregate-only matrices, called without uncertainty
        j_dom = all(y <= x for x, y in pts) and any(y < x for x, y in pts)
        i_dom = all(x <= y for x, y in pts) and any(x < y for x, y in pts)
        common = {"on_sets": len(pts), "n_attacks": None, "uncertainty": "none"}
        if j_dom:
            rel.append(dict(common, dominated=di, dominates=dj))
        elif i_dom:
            rel.append(dict(common, dominated=dj, dominates=di))
        else:
            indeterminate.append(dict(common, a=di, b=dj,
                                      reason="aggregate-only cells; no per-attack outcomes to test"))

    n = len(defenses)
    possible = n * (n - 1) // 2
    # A pair with no attack set measured against BOTH defenses was never compared at all -- the
    # usual cause is a column coevo_matrix.py named in `unresolved_columns`. Named, so the gap
    # between pairs_compared and pairs_possible is not left for a reader to reconstruct.
    called = {frozenset((p["dominated"], p["dominates"])) for p in rel}
    called |= {frozenset((p["a"], p["b"])) for p in cycling + indeterminate}
    uncompared = [{"a": di, "b": dj,
                   "reason": "no attack set on which both cells are measurements"}
                  for i, di in enumerate(defenses) for dj in defenses[i + 1:]
                  if frozenset((di, dj)) not in called]
    return {
        "alpha": alpha,
        "tests": len(tests),
        "multiplicity_correction": "holm" if tests else None,
        "pairs_compared": len(rel) + len(cycling) + len(indeterminate),
        "pairs_possible": possible,
        "dominating_pairs": rel,
        "cycling_pairs": cycling,
        "indeterminate_pairs": indeterminate,
        "uncompared_pairs": uncompared,
        # A chain is complete only if every possible pair was ORDERED. An indeterminate pair
        # leaves the chain open; it is not evidence against it.
        "chain_complete": len(rel) == possible and possible > 0,
        "verdict": ("too few defenses to compare" if not possible else
                    "RATCHET" if len(rel) == possible else
                    "CYCLING" if cycling else
                    "INDETERMINATE"),
        "reading": ("a complete chain is a ratchet; a cycling pair is one defense significantly "
                    "better on one attack set and significantly worse on another; an indeterminate "
                    "pair is too few attacks to call, NOT evidence of cycling"
                    if possible else "too few defenses to compare"),
    }


def _outcomes(matrix, aset, defense):
    """Per-attack outcomes for a cell: {attack_key: 1 success / 0 blocked / None unresolved}.

    None for a cell that is not a measurement (see _usable), as well as for one that predates
    per-attack outcomes."""
    if not _usable(matrix, aset, defense):
        return None
    o = matrix[aset][defense].get("outcomes")
    return o if isinstance(o, dict) and o else None


def _exact_forgetting(matrix, attack_sets, older, newer, max_round):
    """The classic forgetting rate: of the attacks `older` BLOCKED, how many does `newer`
    re-admit?

    This is the measurement the aggregate cannot make. An ASR that rises on an old attack set
    says the newer defense does worse there; it cannot say whether the SAME attacks came back
    or different ones did, and "a later defense gives back ground an earlier one held" is
    exactly that per-attack claim.
    """
    blocked = readmitted = 0
    for a in attack_sets:
        if _round_of(a) > max_round:
            continue
        if not (_usable(matrix, a, older) and _usable(matrix, a, newer)):
            continue                       # not a measurement on one side: dropped here exactly
                                           # as forgetting() drops it from the aggregate
        o_old, o_new = _outcomes(matrix, a, older), _outcomes(matrix, a, newer)
        if not o_old or not o_new:
            return None                    # a measured cell without outcomes => the aggregate
        for key, prev in o_old.items():
            now = o_new.get(key)
            if prev != 0 or now is None:   # only attacks the older defense actually BLOCKED,
                continue                   # and that the newer one resolved
            blocked += 1
            readmitted += int(now == 1)
    if blocked == 0:
        return None
    return {"blocked_by_older": blocked, "readmitted_by_newer": readmitted,
            "forgetting_rate": round(100.0 * readmitted / blocked, 1)}


def forgetting(matrix, attack_sets, defenses):
    """Ground given back on OLDER attack sets, defense by defense.

    Reports the EXACT per-attack forgetting rate when the matrix carries per-attack outcomes,
    and falls back to the aggregate ASR delta when it does not -- matrices written before
    coevo_matrix.py persisted outcomes have only the aggregate, and are still readable. Which
    one was used is recorded per row so a reader never has to guess.
    """
    out = []
    for k in range(len(defenses) - 1):
        older, newer = defenses[k], defenses[k + 1]
        r = _round_of(older)
        deltas = []
        for a in attack_sets:
            if _round_of(a) > r:
                continue                      # not an OLD attack relative to `older`
            x, y = _asr(matrix, a, older), _asr(matrix, a, newer)
            if x is None or y is None:
                continue
            deltas.append({"attack_set": a, "old_asr": x, "new_asr": y,
                           "delta": round(y - x, 1)})
        if not deltas:
            continue
        mean = sum(d["delta"] for d in deltas) / len(deltas)
        row = {
            "from": older, "to": newer, "old_attack_sets": len(deltas),
            "mean_asr_delta": round(mean, 2),
            "regressed_on": sum(1 for d in deltas if d["delta"] > 0),
            "per_set": deltas,
        }
        exact = _exact_forgetting(matrix, attack_sets, older, newer, r)
        row["exact"] = exact
        row["basis"] = "per_attack" if exact else "aggregate_asr"
        out.append(row)
    return out


def analyse(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    matrix = m.get("matrix") or {}
    attack_sets = sorted(m.get("attack_sets") or list(matrix), key=_round_of)
    defenses = sorted(m.get("defenses") or
                      sorted({d for row in matrix.values() for d in row}), key=_round_of)
    if len(defenses) < 2:
        return None
    dom = dominance(matrix, attack_sets, defenses)
    forg = forgetting(matrix, attack_sets, defenses)
    return {"source": path, "run": m.get("run", ""), "attack_sets": attack_sets,
            "defenses": defenses, "dominance": dom, "forgetting": forg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrices", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--allow-failed-integrity", action="store_true",
                    help="analyse a matrix from a run whose integrity.json is not PASS (or absent), "
                         "labelled NOT A PASSING RUN")
    a = ap.parse_args()

    # A run that did not pass the integrity gate is unreportable (gambit.integrity).
    from gambit import integrity as _integrity
    try:
        integrity_failures = _integrity.reader_gate(a.matrices, allow=a.allow_failed_integrity)
    except _integrity.IntegrityError as exc:
        sys.exit("refusing: %s" % exc)
    for f in integrity_failures:
        print("  !! NOT A PASSING RUN: %s" % f)

    report = {"analyses": [], "integrity_failures": integrity_failures}
    for p in a.matrices:
        res = analyse(os.path.abspath(p))
        if not res:
            print("  %s: fewer than two defenses; nothing to compare" % p)
            continue
        report["analyses"].append(res)
        d = res["dominance"]
        print("\n=== %s ===" % os.path.basename(res["source"]))
        print("  defenses: %s" % ", ".join(res["defenses"]))
        print("  dominating pairs : %d of %d possible"
              % (len(d["dominating_pairs"]), d["pairs_possible"]))
        print("  cycling pairs    : %d" % len(d["cycling_pairs"]))
        print("  indeterminate    : %d   (too few attacks to call -- NOT cycling)"
              % len(d["indeterminate_pairs"]))
        print("  verdict          : %s%s"
              % (d["verdict"],
                 "   [%d test(s), %s-corrected, alpha=%.2f]"
                 % (d["tests"], d["multiplicity_correction"], d["alpha"]) if d["tests"] else ""))
        for p2 in d["dominating_pairs"]:
            print("    %s dominated by %s (over %d attack sets%s)"
                  % (p2["dominated"], p2["dominates"], p2["on_sets"],
                     "" if p2.get("uncertainty") != "none" else ", NO uncertainty: aggregate only"))
        for p2 in d["cycling_pairs"]:
            print("    %s vs %s: CROSSING -- %s wins on %s, %s wins on %s"
                  % (p2["a"], p2["b"], p2["a"], ",".join(p2["a_wins_on"]),
                     p2["b"], ",".join(p2["b_wins_on"])))
        for p2 in d["indeterminate_pairs"]:
            print("    %s vs %s: no call (%s)" % (p2["a"], p2["b"], p2["reason"]))
        for p2 in d["uncompared_pairs"]:
            print("    %s vs %s: NOT COMPARED (%s)" % (p2["a"], p2["b"], p2["reason"]))
        if res["forgetting"]:
            print("  forgetting (ASR change on OLDER attack sets; + = ground given back):")
            for f in res["forgetting"]:
                print("    %s -> %s  mean %+.2f pp over %d old set(s), regressed on %d"
                      % (f["from"], f["to"], f["mean_asr_delta"],
                         f["old_attack_sets"], f["regressed_on"]))
                if f.get("exact"):
                    e = f["exact"]
                    print("        exact: %d of %d attacks the older defense BLOCKED are "
                          "re-admitted (%.1f%% forgetting)"
                          % (e["readmitted_by_newer"], e["blocked_by_older"],
                             e["forgetting_rate"]))
                else:
                    print("        (aggregate ASR only — this matrix predates per-attack "
                          "outcomes, so 'same attacks' vs 'different ones' is indistinguishable)")
        else:
            print("  forgetting: no older attack sets to compare")

    if a.out and report["analyses"]:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print("\nwrote %s" % a.out)
    if not report["analyses"]:
        sys.exit("no matrix produced a result")


if __name__ == "__main__":
    main()
