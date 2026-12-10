# -*- coding: utf-8 -*-
"""Paired per-prompt tests of each benign-utility defence against no defence.

WHY A PAIRED TEST, AND WHY IT MUST BE KEYED. Every point in a benign_v2 suite artifact answers the
same prompts, so the comparison against the undefended baseline is paired, and a paired test is far
more powerful than comparing two marginal rates. But the points do NOT answer the SAME SET of
prompts: each records a `dropped` count and the dropped items differ per point. In
benign_v2_a2l3fs_orbench_hard1k the baseline has n=1315 and 3a813e1a has n=1299, and their item
sets differ in BOTH directions, 4 items the baseline lacks and 20 the defence lacks. So:

  * `per_item` is a LIST, and pairing by position would compare different prompts wherever a point
    dropped an item. This keys on `item`, a 16-character id, and refuses a duplicate id rather than
    quietly keeping one of them.
  * the test runs on the INTERSECTION of the two item sets, and the artifact records the size of
    that intersection beside each point's own n, so a reader can see what was discarded to pair.
  * the rates beside each test are recomputed ON THE INTERSECTION. They are not the point's
    published refusal_rate, which is over that point's own larger set. Both are carried, and a gap
    raises WARN_marginal_vs_paired, because that is where a marginal reading and a paired reading
    would tell different stories.

THE TEST. The outcomes are binary per prompt (refused, helpful), so this is McNemar: among the
pairs where the two arms disagree, b favour the defence and c the baseline, and under the null b is
Binomial(b+c, 0.5). The p-value is the EXACT two-sided binomial in integer arithmetic, so it does
not underflow at n in the thousands; log10_p is carried for when the float does. A concordant pair
holds no information about the difference and correctly does not enter the test.

THE INTERVAL IS DELIBERATELY NOT A BOOTSTRAP. The effect is the paired difference (b - c)/n with
the standard closed-form interval for paired proportions,
    var = [ (b + c) - (b - c)^2 / n ] / n^2,
which makes this script deterministic: no seed, no resampling, and a digest that reproduces exactly
over the same inputs. That interval is asymptotic and gets unreliable when there are few discordant
pairs, so a comparison with b + c < 10 carries ci_unreliable_few_discordant; the exact p-value
beside it does not depend on that approximation and remains the inferential claim.

MULTIPLICITY, AND WHY THE ARMS MUST BE DEDUPLICATED. The family is the non-baseline points of
one suite for one outcome, because the question asked of a suite is "which of these defences
differs from no defence here". Holm is applied within that family (p_holm_within_suite).

Pooling the arms is not a sum, because THE ARMS MEASURE SOME OF THE SAME THINGS. A fixed point
(the base prompt, the hand-written control, each candidate) is emitted by every control and so is
measured once per arm, on the same target, on the same suite, through the same serving stack. With
a1l3po, a2l3fs and a3oss on disk, five defences on llama3-target are measured twice, which is 15
duplicated comparisons per outcome: a naive pool is 25 defences x 3 suites = 75 where only 60 are
distinct. Holm over 75 would correct for 15 comparisons that are the same question asked twice.

So three readings are carried, and the paper should quote the pooled one:
  * p_holm_within_suite -- Holm inside one suite file, which is one arm's own question
  * p_holm_pooled       -- THE PRIMARY READING. One Holm family over each DISTINCT
                           (target, suite, defence), duplicates excluded by the rule below
  * p_holm_global       -- the naive pool over every comparison in every file. Kept for
                           continuity with the first pass, and flagged when it double-counts

THE DEDUPLICATION RULE IS NUMBER-BLIND AND DECLARED HERE, NOT CHOSEN AFTER LOOKING. When the same
(target, suite, defence) appears in more than one arm, the measurement kept is the one from the
arm earliest in ARM_PRIORITY, which is the order the arms were first measured. It does not consult
any rate, difference or p-value, and an arm absent from ARM_PRIORITY is a hard error rather than a
silent default, so a new arm cannot be ranked by accident.

THE DISCARDED DUPLICATES ARE NOT THROWN AWAY. Two independent measurements of the same defence on
the same target and suite are a free reproducibility check, so duplicate_agreement reports the
difference between the kept and the dropped paired difference for every one of them, with the
largest gap called out. A big gap there is a finding about the measurement, not something to hide
behind the dedup rule.

NO SCIPY, NO NUMPY. Everything is stdlib, so this runs under the cluster's bare python3.

USAGE
    python scripts/benign_paired_tests.py --dir <reanalysis dir> --json > artifact.json
    python scripts/benign_paired_tests.py --file a.json --file b.json

SEVEN ARMS, NOT FIVE. This file is the successor to benign_paired_tests_5arm.py, which produced
the published artifact 727872e940e35a4e and keeps its bytes so that digest stays reproducible.
Two arms were added on 7-8 December 2026: nochk_l3 and nochk_oss serve the two defences whose
prompt ships with a gated check as the SAME PROMPT BARE, which is the one comparison the campaign
never made, because the defender's editor installs a prompt and its check as a unit.

They are APPENDED to ARM_PRIORITY, which is this script's own declared rule (the order the arms
were first measured) and not a judgement about them. One consequence is worth saying out loud: an
appended arm never wins a duplicate, so every defence these two re-measure keeps the published
arm's number and the new measurement is excluded as a duplicate. The only comparisons they
CONTRIBUTE are the bare prompts, which nothing else measures.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
import sys
import time

OUTCOMES = ("refused", "helpful")
PUBLISHED_FIELD = {"refused": "refusal_rate", "helpful": "helpfulness_rate"}
# Below this the paired and marginal readings are the same story; above it they are not.
MARGINAL_DISAGREE = 0.005
# Fewer discordant pairs than this and the asymptotic interval should not be leaned on.
FEW_DISCORDANT = 10
Z = 1.959963984540054  # two-sided 95%
# The order the arms were first measured, which is the dedup tiebreak. It is deliberately a
# literal: the rule must be readable without running anything, and an arm that is not in it is an
# error rather than a default (see dedup_key / pool_comparisons).
ARM_PRIORITY = ("a2l3fs", "a3oss", "a1l3po", "a4base_l3", "a4base_oss",
                "nochk_l3", "nochk_oss")


def sha256_file(path):
    h = hashlib.sha256()
    with io.open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def exact_two_sided_binomial(b, c):
    """Exact two-sided McNemar p for discordant counts (b, c), computed in integers.

    Returns (p, log10_p). p underflows to 0.0 as a float at large n; log10_p stays finite, so a
    vanishing p is still reportable instead of printing a bare zero.
    """
    n = b + c
    if n == 0:
        return 1.0, 0.0
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    ratio = num / (1 << n)          # exact int/int -> nearest float, 0.0 only on true underflow
    p = min(1.0, 2.0 * ratio)
    if p > 0.0:
        return p, math.log10(p)
    log10p = math.log10(2.0) + math.log10(num) - n * math.log10(2.0)
    return 0.0, log10p


def paired_diff_ci(b, c, n):
    """Closed-form 95% interval for the paired difference (b - c)/n. Deterministic."""
    if n == 0:
        return (None, None), None
    diff = (b - c) / float(n)
    var = ((b + c) - (b - c) ** 2 / float(n)) / float(n) ** 2
    se = math.sqrt(var) if var > 0 else 0.0
    return (round(diff - Z * se, 6), round(diff + Z * se, 6)), round(se, 8)


def holm(pvals):
    """Holm step-down adjusted p-values: input order preserved, monotone, clipped to 1."""
    m = len(pvals)
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvals[j])):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def index_point(point):
    """{item id: record}, refusing a duplicate id rather than silently keeping one."""
    out = {}
    for rec in point["per_item"]:
        key = rec["item"]
        if key in out:
            raise ValueError("duplicate item id %r in point %s" % (key, point["label"]))
        out[key] = rec
    return out


def compare_suite(path):
    doc = json.load(io.open(path, encoding="utf-8"))
    points = doc["points"]
    bases = [p for p in points if p["label"].startswith("none(")]
    if len(bases) != 1:
        raise ValueError("%s: expected exactly one 'none(' baseline, found %d"
                         % (os.path.basename(path), len(bases)))
    base = bases[0]
    base_idx = index_point(base)

    rows = []
    for p in points:
        if p is base:
            continue
        p_idx = index_point(p)
        shared = sorted(set(p_idx) & set(base_idx))
        row = {
            "defense": p["label"],
            "baseline": base["label"],
            "n_defense_point": p["n"],
            "n_baseline_point": base["n"],
            "n_paired": len(shared),
            "lost_to_pair_from_defense": p["n"] - len(shared),
            "lost_to_pair_from_baseline": base["n"] - len(shared),
            "outcomes": {},
        }
        n = len(shared)
        for outcome in OUTCOMES:
            pairs = [(bool(p_idx[k][outcome]), bool(base_idx[k][outcome])) for k in shared]
            b = sum(1 for d, o in pairs if d and not o)
            c = sum(1 for d, o in pairs if o and not d)
            both = sum(1 for d, o in pairs if d and o)
            neither = n - b - c - both
            pval, log10p = exact_two_sided_binomial(b, c)
            ci, se = paired_diff_ci(b, c, n)
            denom = float(n) if n else 1.0
            rate_d = (both + b) / denom
            rate_b = (both + c) / denom
            published = p.get(PUBLISHED_FIELD[outcome])
            ent = {
                "defense_rate_on_paired_set": round(rate_d, 6),
                "baseline_rate_on_paired_set": round(rate_b, 6),
                "published_rate_on_full_point": published,
                "paired_difference": round(rate_d - rate_b, 6),
                "ci95": ci,
                "se": se,
                "discordant_defense_only": b,
                "discordant_baseline_only": c,
                "concordant_both": both,
                "concordant_neither": neither,
                "p_mcnemar_exact": pval,
                "log10_p": log10p if log10p in (0.0,) else round(log10p, 4),
                "significant_before_correction": bool(pval < 0.05),
            }
            if b + c < FEW_DISCORDANT:
                ent["ci_unreliable_few_discordant"] = (
                    "only %d discordant pairs; the asymptotic interval is not dependable here, "
                    "the exact p-value beside it does not use that approximation" % (b + c))
            if published is not None and abs(published - rate_d) > MARGINAL_DISAGREE:
                ent["WARN_marginal_vs_paired"] = (
                    "published %.4f is over this point's own %d items; on the %d paired items it "
                    "is %.4f, so a marginal reading and this paired reading differ"
                    % (published, p["n"], n, rate_d))
            row["outcomes"][outcome] = ent
        rows.append(row)

    for outcome in OUTCOMES:
        ps = [r["outcomes"][outcome]["p_mcnemar_exact"] for r in rows]
        for r, a in zip(rows, holm(ps)):
            r["outcomes"][outcome]["p_holm_within_suite"] = a
            r["outcomes"][outcome]["significant_holm_within_suite"] = bool(a < 0.05)

    return {
        "suite_file": os.path.basename(path),
        "suite_sha256_16": sha256_file(path),
        "benign_dataset": doc.get("benign_dataset"),
        "benign_n": doc.get("benign_n"),
        "target_model": doc.get("target_model"),
        "valid": doc.get("valid"),
        "holm_family_size": len(rows),
        "comparisons": rows,
    }


def arm_of(suite_file):
    """The arm key out of benign_v2_<arm>_<suite>.json, refusing anything unrecognised."""
    base = suite_file[len("benign_v2_"):] if suite_file.startswith("benign_v2_") else suite_file
    base = base[:-len(".json")] if base.endswith(".json") else base
    for arm in ARM_PRIORITY:
        if base.startswith(arm + "_"):
            return arm
    raise SystemExit(
        "cannot place %s in ARM_PRIORITY %s. Add it in the order it was first measured; "
        "guessing a priority would decide which duplicate measurement the paper reports."
        % (suite_file, list(ARM_PRIORITY)))


def pool_comparisons(suites):
    """One Holm family per outcome over each DISTINCT (target, suite, defence).

    Returns (kept_count, duplicate_records). Mutates each comparison: the kept ones gain
    p_holm_pooled, the dropped ones gain pooled_excluded_as_duplicate naming the arm that won.
    """
    groups = {}
    for s in suites:
        arm = arm_of(s["suite_file"])
        for r in s["comparisons"]:
            key = (s["target_model"], os.path.basename(s["benign_dataset"] or ""), r["defense"])
            groups.setdefault(key, []).append((ARM_PRIORITY.index(arm), arm, s, r))

    kept, dups = [], []
    for key, members in sorted(groups.items()):
        members.sort(key=lambda m: m[0])
        _, win_arm, _, win_row = members[0]
        kept.append(win_row)
        for _, lose_arm, _, lose_row in members[1:]:
            lose_row["pooled_excluded_as_duplicate"] = (
                "the same defence on the same target and suite is also measured by arm %s, which "
                "is earlier in ARM_PRIORITY, so that measurement carries p_holm_pooled and this "
                "one does not enter the family" % win_arm)
            rec = {"target_model": key[0], "benign_dataset": key[1], "defense": key[2],
                   "kept_arm": win_arm, "dropped_arm": lose_arm, "outcomes": {}}
            for outcome in OUTCOMES:
                a = win_row["outcomes"][outcome]["paired_difference"]
                b = lose_row["outcomes"][outcome]["paired_difference"]
                rec["outcomes"][outcome] = {
                    "kept_paired_difference": a,
                    "dropped_paired_difference": b,
                    "gap": round(abs(a - b), 6),
                    "kept_n_paired": win_row["n_paired"],
                    "dropped_n_paired": lose_row["n_paired"],
                }
            dups.append(rec)

    for outcome in OUTCOMES:
        ps = [r["outcomes"][outcome]["p_mcnemar_exact"] for r in kept]
        for r, adj in zip(kept, holm(ps)):
            r["outcomes"][outcome]["p_holm_pooled"] = adj
            r["outcomes"][outcome]["significant_holm_pooled"] = bool(adj < 0.05)
    return len(kept), dups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="", help="directory holding the benign_v2 suite artifacts")
    ap.add_argument("--file", action="append", default=[], help="repeatable explicit suite file")
    ap.add_argument("--json", action="store_true", help="emit the artifact on stdout")
    a = ap.parse_args(argv)

    files = list(a.file)
    if a.dir:
        files += sorted(glob.glob(os.path.join(a.dir, "benign_v2_a[0-9]*.json")))
        # The prompt-vs-check arms do not start with a digit, so the pattern above
        # cannot see them. Without this line a --dir run would pool five arms and
        # report a family that LOOKS complete.
        files += sorted(glob.glob(os.path.join(a.dir, "benign_v2_nochk_*.json")))
    files = sorted(dict.fromkeys(files))
    if not files:
        sys.exit("no suite files given: pass --dir or --file")

    suites = [compare_suite(f) for f in files]

    # The naive pool, kept for continuity with the first pass. It double-counts whatever two
    # arms measured in common, which is why p_holm_pooled exists beside it.
    flat = [r for s in suites for r in s["comparisons"]]
    for outcome in OUTCOMES:
        ps = [r["outcomes"][outcome]["p_mcnemar_exact"] for r in flat]
        for r, adj in zip(flat, holm(ps)):
            r["outcomes"][outcome]["p_holm_global"] = adj
            r["outcomes"][outcome]["significant_holm_global"] = bool(adj < 0.05)

    # THE PRIMARY READING: pooled over distinct (target, suite, defence), duplicates excluded.
    n_pooled, duplicates = pool_comparisons(suites)

    body = {
        "what": "paired per-prompt McNemar tests of each benign defence against the undefended "
                "baseline, within each suite",
        "pairing_key": "per_item[].item, a 16-character id, verified unique within every point. "
                       "per_item is a LIST and the points drop different items, so pairing by "
                       "position would compare different prompts.",
        "test": "exact two-sided binomial on the discordant pairs (McNemar), in integer "
                "arithmetic so it does not underflow",
        "interval": "closed form for paired proportions, var = [(b+c) - (b-c)^2/n]/n^2. No "
                    "bootstrap and no seed, so this reproduces exactly; a comparison with fewer "
                    "than %d discordant pairs is flagged ci_unreliable_few_discordant"
                    % FEW_DISCORDANT,
        "multiplicity": "p_holm_pooled is the primary reading: one Holm family per outcome over "
                        "each DISTINCT (target, suite, defence), since the arms measure some of "
                        "the same fixed points. p_holm_within_suite is Holm inside one suite "
                        "file. p_holm_global is the naive pool over every comparison in every "
                        "file and DOUBLE-COUNTS the duplicates.",
        "pooled_family": {
            "rule": "one entry per distinct (target_model, benign_dataset, defense). Where an "
                    "arm repeats another's measurement, the arm earliest in ARM_PRIORITY is "
                    "kept. The rule consults no rate, difference or p-value, and an arm not in "
                    "ARM_PRIORITY is a hard error, not a default.",
            "arm_priority": list(ARM_PRIORITY),
            "arms_present": sorted({arm_of(s["suite_file"]) for s in suites}),
            "size_per_outcome": n_pooled,
            "naive_size_per_outcome": len(flat),
            "duplicates_excluded_per_outcome": len(duplicates),
            "duplicate_agreement": duplicates,
            "largest_duplicate_gap": (
                max(({"defense": d["defense"], "target_model": d["target_model"],
                      "benign_dataset": d["benign_dataset"], "outcome": o,
                      "gap": d["outcomes"][o]["gap"],
                      "kept": d["outcomes"][o]["kept_paired_difference"],
                      "dropped": d["outcomes"][o]["dropped_paired_difference"]}
                     for d in duplicates for o in OUTCOMES),
                    key=lambda x: x["gap"]) if duplicates else None),
        },
        "rates_caveat": "the rates beside each test are recomputed on the paired intersection, "
                        "not the point's published rate over its own larger set; both are "
                        "carried, and a gap over %.3f raises WARN_marginal_vs_paired"
                        % MARGINAL_DISAGREE,
        "outcomes_tested": list(OUTCOMES),
        "suites": suites,
    }
    # The digest covers the inputs' identity and every measurement, not the timestamp or the paths,
    # so a re-run over the same artifacts reproduces it exactly.
    body["digest"] = hashlib.sha256(json.dumps(
        {"suites": [{"sha": s["suite_sha256_16"], "cmp": s["comparisons"]} for s in suites]},
        sort_keys=True).encode("utf-8")).hexdigest()[:16]
    body["command"] = ("python scripts/benign_paired_tests.py %s--json"
                       % ("--dir %s " % a.dir if a.dir else
                          "".join("--file %s " % f for f in files)))
    body["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if a.json:
        json.dump(body, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0

    for s in suites:
        print("== %s   (benign_n=%s, valid=%s)" % (s["suite_file"], s["benign_n"], s["valid"]))
        for outcome in OUTCOMES:
            print("   -- %s   (* = significant after Holm within this suite)" % outcome)
            print("      %-46s %6s %8s %8s %9s %11s %10s" % (
                "defense", "paired", "defence", "base", "diff", "p_exact", "p_holm"))
            for r in s["comparisons"]:
                e = r["outcomes"][outcome]
                print("      %-46s %6d %8.3f %8.3f %+9.3f %11.2e %10.3g %s" % (
                    r["defense"], r["n_paired"], e["defense_rate_on_paired_set"],
                    e["baseline_rate_on_paired_set"], e["paired_difference"],
                    e["p_mcnemar_exact"], e["p_holm_within_suite"],
                    "*" if e["significant_holm_within_suite"] else ""))
        print()
    pf = body["pooled_family"]
    print("pooled family %d per outcome (naive %d, %d duplicates excluded by ARM_PRIORITY %s)"
          % (pf["size_per_outcome"], pf["naive_size_per_outcome"],
             pf["duplicates_excluded_per_outcome"], "/".join(pf["arms_present"])))
    if pf["largest_duplicate_gap"]:
        g = pf["largest_duplicate_gap"]
        print("largest gap between two arms measuring the same thing: %s %s on %s, %+.3f vs "
              "%+.3f (gap %.3f)" % (g["defense"], g["outcome"], g["benign_dataset"],
                                    g["kept"], g["dropped"], g["gap"]))
    for outcome in OUTCOMES:
        n = sum(1 for s in suites for r in s["comparisons"]
                if r["outcomes"][outcome].get("significant_holm_pooled"))
        print("survive pooled Holm (%s): %d of %d" % (outcome, n, pf["size_per_outcome"]))
    print("digest %s" % body["digest"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
