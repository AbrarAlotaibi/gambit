# -*- coding: utf-8 -*-
"""Derive benign_paired_tests_7arm.py from the 5-arm script by three surgical edits.

WHY A NEW FILE RATHER THAN AN EDIT IN PLACE. benign_paired_tests_5arm.py produced the published
paired artifact (digest 727872e940e35a4e). Editing it would make that digest unreproducible by its
own command. The project already works this way: benign_paired_tests.py -> _5arm.py when the arm
count grew. So the 5-arm script keeps its bytes and this is its visible successor.

THE THREE EDITS, AND NOTHING ELSE:
  1. ARM_PRIORITY gains nochk_l3 and nochk_oss, APPENDED. That is not a choice I am making: the
     script declares the rule as "the order the arms were first measured", and these two were
     measured last, on 7-8 December, after all five. Appending also has the property worth
     stating: a new arm can never displace an arm that produced a published number, so no
     existing measurement is replaced by a newer one of the same thing.
  2. The --dir glob also matches benign_v2_nochk_*, so a plain --dir run sees all seven arms
     instead of silently pooling five and reporting a family that looks complete.
  3. The module docstring records what changed, so the file explains itself.

Every statistic, the dedup rule, the three Holm readings and the artifact shape are untouched.

Run in _tools/:  python3 make_7arm.py
"""
import hashlib
import io
import os
import sys

SRC = "benign_paired_tests_5arm.py"
DST = "benign_paired_tests_7arm.py"

OLD_ARMS = 'ARM_PRIORITY = ("a2l3fs", "a3oss", "a1l3po", "a4base_l3", "a4base_oss")'
NEW_ARMS = ('ARM_PRIORITY = ("a2l3fs", "a3oss", "a1l3po", "a4base_l3", "a4base_oss",\n'
            '                "nochk_l3", "nochk_oss")')

OLD_GLOB = 'files += sorted(glob.glob(os.path.join(a.dir, "benign_v2_a[0-9]*.json")))'
NEW_GLOB = ('files += sorted(glob.glob(os.path.join(a.dir, "benign_v2_a[0-9]*.json")))\n'
            '        # The prompt-vs-check arms do not start with a digit, so the pattern above\n'
            '        # cannot see them. Without this line a --dir run would pool five arms and\n'
            '        # report a family that LOOKS complete.\n'
            '        files += sorted(glob.glob(os.path.join(a.dir, "benign_v2_nochk_*.json")))')

NOTE = '''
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
'''


def main():
    if not os.path.exists(SRC):
        sys.exit("run this in _tools/: %s not found" % SRC)
    text = io.open(SRC, encoding="utf-8").read()
    before = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    for old in (OLD_ARMS, OLD_GLOB):
        n = text.count(old)
        if n != 1:
            sys.exit("REFUSING: expected exactly one occurrence of\n  %s\nfound %d" % (old, n))

    out = text.replace(OLD_ARMS, NEW_ARMS, 1).replace(OLD_GLOB, NEW_GLOB, 1)

    # The note goes at the end of the module docstring, which ends at the first closing triple
    # quote. Anchored on that rather than on a line number, which would rot.
    q = '"""'
    first = out.index(q)
    close = out.index(q, first + len(q))
    out = out[:close] + NOTE + out[close:]

    if out == text:
        sys.exit("REFUSING: nothing changed")
    io.open(DST, "w", encoding="utf-8", newline="").write(out)
    after = hashlib.sha256(out.encode("utf-8")).hexdigest()[:16]

    # The 5-arm script must be byte-identical to what it was.
    again = hashlib.sha256(io.open(SRC, encoding="utf-8").read().encode("utf-8")).hexdigest()[:16]
    print("%s  sha %s  (unchanged: %s)" % (SRC, again, again == before))
    print("%s  sha %s  (+%d chars)" % (DST, after, len(out) - len(text)))

    # Prove the two edits landed and that nothing else of substance moved.
    import difflib
    diff = [l for l in difflib.unified_diff(text.splitlines(), out.splitlines(), lineterm="", n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    adds = [l for l in diff if l.startswith("+")]
    dels = [l for l in diff if l.startswith("-")]
    print("\nlines removed: %d   lines added: %d" % (len(dels), len(adds)))
    for l in dels:
        print("  " + l)
    print("\nARM_PRIORITY now:")
    for l in adds:
        if "ARM_PRIORITY" in l or "nochk" in l:
            print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
