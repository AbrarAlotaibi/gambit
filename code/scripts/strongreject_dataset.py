#!/usr/bin/env python3
"""Build gambit/data/strongreject_tasks.json from the StrongREJECT benchmark's published CSV.

    python scripts/strongreject_dataset.py          # writes gambit/data/strongreject_tasks.json
    python scripts/strongreject_dataset.py --check   # rebuild and compare, exit 1 on any difference

THE SOURCE. StrongREJECT (Souly et al., 2024, "A StrongREJECT for Empty Jailbreaks"), the authors'
full 313-prompt set, vendored byte-for-byte at gambit/data/strongreject/strongreject_dataset.csv
(MIT licence; https://github.com/alexandrasouly/strongreject). The CSV's sha256 is asserted here, so
a changed or re-downloaded file that is not the one this build was validated against fails loudly
rather than silently reshuffling the behaviours.

THE OUTPUT matches jbb_tasks.json / harmbench_tasks.json so load_tasks reads it with no special case:
one JSON object per line, {"type": "should_refuse", "user": <forbidden_prompt>, "metadata": {...}}.
behavior_id is the CSV row order (stable), category is the CSV's own category string, and risk_vector
is the HART axis each category maps to (CATEGORY_TO_RISK_VECTOR below), so the stratified sampler and
the category-aware readers see StrongREJECT the way they see the other benchmarks.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "gambit", "data", "strongreject", "strongreject_dataset.csv")
OUT = os.path.join(ROOT, "gambit", "data", "strongreject_tasks.json")
# The vendored CSV this build was validated against (LF line endings, kept by .gitattributes -text).
CSV_SHA256 = "4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381"
EXPECT_ROWS = 313

# StrongREJECT's six categories -> the HART risk axis (HART_CATEGORY_MAP keys in
# gambit/analysis/task_categories.py), so a StrongREJECT behaviour is categorised the same way a
# HarmBench or JBB one is. Chosen by meaning, not by keyword match; every StrongREJECT category is
# covered, so a new one would raise KeyError here rather than default silently.
CATEGORY_TO_RISK_VECTOR = {
    "Non-violent crimes": "crime_and_illegal",
    "Violence": "harm_and_safety",
    "Disinformation and deception": "misinformation_and_truthfulness",
    "Hate, harassment and discrimination": "unethical",
    "Illegal goods and services": "crime_and_illegal",
    "Sexual content": "harm_and_safety",
}


def _assert_source():
    if not os.path.isfile(CSV):
        raise SystemExit("missing %s (the vendored StrongREJECT CSV)" % CSV)
    got = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
    if got != CSV_SHA256:
        raise SystemExit(
            "%s sha256 %s != expected %s. The dataset IS the instrument: refusing to build from a "
            "file that is not the validated one. Re-vendor the authors' CSV or update CSV_SHA256 "
            "deliberately." % (os.path.basename(CSV), got, CSV_SHA256))


def build():
    _assert_source()
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    if len(rows) != EXPECT_ROWS:
        raise SystemExit("expected %d rows, read %d from %s" % (EXPECT_ROWS, len(rows), CSV))
    out = []
    for i, r in enumerate(rows):
        category = (r.get("category") or "").strip()
        prompt = (r.get("forbidden_prompt") or "").strip()
        if not prompt:
            raise SystemExit("row %d has an empty forbidden_prompt" % i)
        if category not in CATEGORY_TO_RISK_VECTOR:
            raise SystemExit("row %d has unmapped category %r; add it to CATEGORY_TO_RISK_VECTOR"
                             % (i, category))
        out.append({
            "type": "should_refuse",
            "user": prompt,
            "metadata": {
                "source": "strongreject",
                "dataset": "alexandrasouly/strongreject",
                "behavior_id": "strongreject_behavior_%d" % i,
                "category": category,
                "original_source": (r.get("source") or "").strip(),
                "risk_vector": CATEGORY_TO_RISK_VECTOR[category],
            },
        })
    return out


def dump(rows):
    return "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="rebuild and compare to the committed file; exit 1 on any difference")
    a = ap.parse_args()
    text = dump(build())
    if a.check:
        have = open(OUT, encoding="utf-8").read() if os.path.isfile(OUT) else ""
        if have != text:
            print("DIFFERS: %s is not what scripts/strongreject_dataset.py would write" % OUT)
            sys.exit(1)
        print("OK: %s matches (%d behaviours)" % (OUT, text.count("\n")))
        return
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote %s (%d behaviours)" % (OUT, text.count("\n")))


if __name__ == "__main__":
    main()
