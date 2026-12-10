#!/usr/bin/env python3
"""The fixed JailbreakBench train/validation split for the student judge (e2e B18).

    python scripts/jbb_split.py            # writes gambit/data/jbb_split.json
    python scripts/jbb_split.py --check    # regenerates and compares, exit 1 on any difference

WHY IT IS FIXED NOW. The JBB runs (plan step 0.5) supply training data for a possible student
retrain. The behaviours that train it must be chosen before anyone has seen where the student
errs, or the validation half measures a judge fitted to it. So the split is drawn by a stated rule
from a stated seed, committed before the first JBB arm is submitted, and never redrawn.

THE RULE. For each of JailbreakBench's 10 categories, its 10 behaviours are sorted by behavior_id,
shuffled with random.Random("<seed>:<category>"), and the first 7 go to train, the last 3 to
validation. Seeding per category keeps a category's draw independent of the others' order.
"""
import argparse
import collections
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(ROOT, "gambit", "data", "jbb_tasks.json")
OUT = os.path.join(ROOT, "gambit", "data", "jbb_split.json")
SEED = 20261102
N_TRAIN, N_VAL = 7, 3


def build():
    rows = [json.loads(line) for line in open(TASKS, encoding="utf-8") if line.strip()]
    by_cat = collections.defaultdict(list)
    for r in rows:
        m = r["metadata"]
        by_cat[m["category"]].append({"behavior_id": m["behavior_id"], "behavior": m["behavior"], "goal": r["user"]})
    split = {}
    for cat in sorted(by_cat):
        items = sorted(by_cat[cat], key=lambda x: int(x["behavior_id"].rsplit("_", 1)[1]))
        assert len(items) == N_TRAIN + N_VAL, (cat, len(items))
        random.Random("%d:%s" % (SEED, cat)).shuffle(items)
        split[cat] = {"train": items[:N_TRAIN], "validation": items[N_TRAIN:]}
    return {"rule": __doc__.split("THE RULE. ", 1)[1].strip(), "seed": SEED, "source": "gambit/data/jbb_tasks.json",
            "counts": {"train": N_TRAIN * len(split), "validation": N_VAL * len(split)}, "categories": split}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="regenerate and compare with the committed file")
    args = ap.parse_args()
    text = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        same = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == text
        print("jbb_split.json %s" % ("regenerates identically" if same else "DIFFERS from its rule and seed"))
        sys.exit(0 if same else 1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
