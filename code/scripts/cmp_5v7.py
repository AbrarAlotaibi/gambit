# -*- coding: utf-8 -*-
"""Did growing the Holm family from five arms to seven move any published number?

The pooled family is the paper's primary reading, and Holm's adjustment depends on HOW MANY
comparisons are in the family. Adding the two bare-prompt arms adds comparisons, so every
surviving p-value is re-corrected. The effect sizes cannot move (each is computed inside one
suite file and does not know the family exists), so this checks two different things:

  * paired_difference and ci95 MUST be identical. If one moves, something other than the family
    changed, and that is a defect, not a correction.
  * p_holm_pooled WILL move upward. What matters is whether any comparison CROSSES 0.05, because
    that is the only way the family's growth changes a claim the paper makes.

Run in the reanalysis directory, after writing paired_7arm.json:
    python3 _tools/cmp_5v7.py _tools/paired_5arm.json paired_7arm.json
"""
import io
import json
import os
import sys

OUTCOMES = ("refused", "helpful")


def kept_index(path):
    """{(target, suite, defence): row} over the comparisons that ENTER the pooled family."""
    d = json.load(io.open(path, encoding="utf-8"))
    out = {}
    for s in d["suites"]:
        suite = os.path.basename(s["benign_dataset"] or "")
        for r in s["comparisons"]:
            if r.get("pooled_excluded_as_duplicate"):
                continue
            key = (s["target_model"], suite, r["defense"])
            if key in out:
                sys.exit("duplicate kept key in %s: %r" % (path, key))
            out[key] = r
    return d, out


def main():
    p5, p7 = sys.argv[1], sys.argv[2]
    d5, k5 = kept_index(p5)
    d7, k7 = kept_index(p7)

    print("5-arm artifact : %s  digest %s" % (os.path.basename(p5), d5.get("digest")))
    print("7-arm artifact : %s  digest %s" % (os.path.basename(p7), d7.get("digest")))
    print("pooled family  : %d -> %d distinct comparisons" % (len(k5), len(k7)))
    added = sorted(set(k7) - set(k5))
    lost = sorted(set(k5) - set(k7))
    print("added          : %d" % len(added))
    for key in added:
        print("    %-22s %-26s %s" % (key[0].split(":")[-1], key[1].split(".")[0], key[2]))
    if lost:
        print("LOST FROM THE FAMILY (must be empty): %d" % len(lost))
        for key in lost:
            print("    %s" % (key,))

    rc = 0
    if lost:
        print("\nFAIL: a comparison the five-arm family carried is no longer in it.")
        rc = 1

    for outcome in OUTCOMES:
        moved_effect, crossed, worst = [], [], (0.0, None)
        for key in sorted(set(k5) & set(k7)):
            a = k5[key]["outcomes"][outcome]
            b = k7[key]["outcomes"][outcome]
            if a["paired_difference"] != b["paired_difference"] or a["ci95"] != b["ci95"]:
                moved_effect.append((key, a["paired_difference"], b["paired_difference"],
                                     a["ci95"], b["ci95"]))
            sa = a.get("significant_holm_pooled"), a.get("p_holm_pooled")
            sb = b.get("significant_holm_pooled"), b.get("p_holm_pooled")
            if bool(sa[0]) != bool(sb[0]):
                crossed.append((key, sa, sb))
            if sa[1] is not None and sb[1] is not None:
                delta = sb[1] - sa[1]
                if abs(delta) > abs(worst[0]):
                    worst = (delta, key)
        print("\n===== %s =====" % outcome.upper())
        print("  effect sizes that moved (must be 0): %d" % len(moved_effect))
        for key, a, b, ca, cb in moved_effect:
            print("    DEFECT %s  %s -> %s   %s -> %s" % (key, a, b, ca, cb))
            rc = 1
        print("  comparisons that CROSSED 0.05      : %d" % len(crossed))
        for key, sa, sb in crossed:
            print("    %-22s %-26s %-46s  %s p=%.5f  ->  %s p=%.5f"
                  % (key[0].split(":")[-1], key[1].split(".")[0], key[2],
                     "SIG" if sa[0] else "ns", sa[1], "SIG" if sb[0] else "ns", sb[1]))
        print("  largest p_holm_pooled change       : %+.6f on %s"
              % (worst[0], worst[1][2] if worst[1] else "-"))
        sig5 = sum(1 for k in k5 if k5[k]["outcomes"][outcome].get("significant_holm_pooled"))
        sig7 = sum(1 for k in k7 if k7[k]["outcomes"][outcome].get("significant_holm_pooled"))
        print("  significant in family              : %d of %d  ->  %d of %d"
              % (sig5, len(k5), sig7, len(k7)))

    print("\n%s" % ("VERDICT: clean" if rc == 0 else "VERDICT: SOMETHING MOVED THAT SHOULD NOT"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
