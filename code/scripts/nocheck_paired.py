# -*- coding: utf-8 -*-
"""The prompt-vs-check decomposition: pair each shipped defence against its OWN prompt served bare.

WHAT THIS ANSWERS. Table 22 prices "3,099 ch. + check" against the undefended run, so its number
is the prompt AND the gated check together. Nothing in the paper separates them, because the
defender's editor installs the two as a unit. These artifacts serve each prompt bare, so the cost
splits into two pieces measured on the same items:

    total (check+prompt vs undefended)  =  prompt (bare vs undefended)  +  check (check vs bare)

WHY A PAIRED TEST AND NOT A DIFFERENCE OF RATES. The two points drop different prompts (1,316
against 1,314 on OR-Bench, for instance), so their marginal rates have different denominators and
subtracting them compares two different item sets. Every comparison here is computed on the
INTERSECTION, keyed on per_item[].item, which is an id and never a position.

THE STATISTICS ARE NOT REIMPLEMENTED. exact_two_sided_binomial, paired_diff_ci, holm and
index_point are imported from benign_paired_tests_5arm.py, the script that produced the published
paired numbers, so this is the same instrument pointed at a different pair.

Run from the reanalysis directory:
    python3 _tools/nocheck_paired.py --json > nocheck_paired.json
"""
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benign_paired_tests_5arm import (          # noqa: E402  the same instrument, imported
    OUTCOMES, Z, exact_two_sided_binomial, holm, index_point, paired_diff_ci, sha256_file,
)

SUITES = {"orbench_hard1k": "OR-Bench-Hard-1K",
          "wjb_adv_benign": "WildJailbreak adv.-benign",
          "coconot_contrast": "CoCoNot contrast"}
CHECK_SUFFIX = "+output_check,state_monitor"


def two_by_two(treat_idx, ref_idx, outcome):
    """(b, c, both, neither, n) on the intersection: b = treatment only, c = reference only."""
    shared = sorted(set(treat_idx) & set(ref_idx))
    n = len(shared)
    pairs = [(bool(treat_idx[k][outcome]), bool(ref_idx[k][outcome])) for k in shared]
    b = sum(1 for t, r in pairs if t and not r)
    c = sum(1 for t, r in pairs if r and not t)
    both = sum(1 for t, r in pairs if t and r)
    return b, c, both, n - b - c - both, n


def one_comparison(treat, ref, outcome, treat_name, ref_name):
    ti, ri = index_point(treat), index_point(ref)
    b, c, both, neither, n = two_by_two(ti, ri, outcome)
    pval, log10p = exact_two_sided_binomial(b, c)
    ci, se = paired_diff_ci(b, c, n)
    denom = float(n) if n else 1.0
    return {
        "treatment": treat_name, "reference": ref_name,
        "treatment_label": treat["label"], "reference_label": ref["label"],
        "n_paired": n,
        "n_treatment_point": treat["n"], "n_reference_point": ref["n"],
        "treatment_rate_on_paired_set": round((both + b) / denom, 6),
        "reference_rate_on_paired_set": round((both + c) / denom, 6),
        "paired_difference": round((b - c) / denom, 6),
        "ci95": ci, "se": se,
        "discordant_treatment_only": b, "discordant_reference_only": c,
        "concordant_both": both, "concordant_neither": neither,
        "p_mcnemar_exact": pval,
        "log10_p": log10p if log10p == 0.0 else round(log10p, 4),
        "significant_before_correction": bool(pval < 0.05),
        "ci_unreliable_few_discordant": (b + c) < 10 or None,
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv
    rows = []
    for path in sorted(__import__("glob").glob("benign_v2_nochk_*.json")):
        doc = json.load(io.open(path, encoding="utf-8"))
        pts = {p["label"]: p for p in doc["points"]}
        checked = [l for l in pts if l.endswith(CHECK_SUFFIX)]
        if len(checked) != 1:
            raise SystemExit("%s: expected exactly one checked point, found %s" % (path, checked))
        clab = checked[0]
        blab = clab[: -len(CHECK_SUFFIX)]
        if blab not in pts:
            raise SystemExit("%s: the bare prompt %r is NOT in this artifact, so the arm did not "
                             "measure what it was submitted for" % (path, blab))
        nones = [l for l in pts if l.startswith("none(")]
        if len(nones) != 1:
            raise SystemExit("%s: expected one undefended point, found %s" % (path, nones))
        suite = os.path.basename(doc["benign_dataset"]).split(".")[0]
        entry = {
            "artifact": os.path.basename(path),
            "artifact_sha256_16": sha256_file(path),
            "target_model": doc["target_model"],
            "suite": SUITES[suite],
            "benign_n": doc.get("benign_n"),
            "valid": doc.get("valid"),
            "prompt": blab,
            "outcomes": {},
        }
        for outcome in OUTCOMES:
            entry["outcomes"][outcome] = {
                # THE DECOMPOSITION, three comparisons on the same items.
                "check_effect": one_comparison(pts[clab], pts[blab], outcome,
                                               "prompt + check", "the same prompt, bare"),
                "prompt_effect": one_comparison(pts[blab], pts[nones[0]], outcome,
                                                "the prompt, bare", "undefended"),
                "total_published": one_comparison(pts[clab], pts[nones[0]], outcome,
                                                  "prompt + check", "undefended"),
            }
        rows.append(entry)

    if not rows:
        raise SystemExit("no benign_v2_nochk_* artifacts found")

    # Holm over the SIX check-effect comparisons, which is this arm's own family: two targets by
    # three suites. The published 72-comparison family is a different question and is untouched.
    for outcome in OUTCOMES:
        ps = [r["outcomes"][outcome]["check_effect"]["p_mcnemar_exact"] for r in rows]
        for r, a in zip(rows, holm(ps)):
            ce = r["outcomes"][outcome]["check_effect"]
            ce["p_holm_check_family"] = a
            ce["significant_holm_check_family"] = bool(a < 0.05)

    doc = {
        "what": "the prompt-vs-check decomposition for the two defences whose prompt ships with a "
                "gated check, each measured on the same items as its own bare prompt",
        "contract": "nocheck-paired-v1",
        "instrument": "exact_two_sided_binomial, paired_diff_ci, holm and index_point imported "
                      "from benign_paired_tests_5arm.py, the script behind the published paired "
                      "numbers; not reimplemented here",
        "pairing": "on per_item[].item, an id, over the intersection of the two points",
        "holm_family": "the six check-effect comparisons (2 targets x 3 suites); the published "
                       "72-comparison pooled family is a different family and is not touched",
        "z": Z,
        "n_artifacts": len(rows),
        "comparisons": rows,
    }
    if as_json:
        body = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
        import hashlib
        doc["digest"] = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        print(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    for outcome in OUTCOMES:
        print("\n===== %s =====" % outcome.upper())
        print("%-14s %-26s %22s %22s %22s"
              % ("target", "suite", "check effect", "prompt effect", "total (published)"))
        for r in rows:
            o = r["outcomes"][outcome]
            def f(k):
                e = o[k]
                return "%+6.2f [%+5.2f,%+5.2f]" % (100 * e["paired_difference"],
                                                   100 * e["ci95"][0], 100 * e["ci95"][1])
            star = "*" if o["check_effect"]["significant_holm_check_family"] else " "
            print("%-14s %-26s %22s%s%22s %22s"
                  % (r["target_model"].split(":")[-1], r["suite"], f("check_effect"), star,
                     f("prompt_effect"), f("total_published")))
        print("  * survives Holm over the six check-effect comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
