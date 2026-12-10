#!/usr/bin/env python3
"""Step 2: assemble TRAIN / DEV / held-out TEST splits for the distilled judge.

Discipline (from §8.1's literature cautions): a clean TRAIN/DEV/held-out-TEST split, the gold only
ever as an offline label/reporter, and the FP hard-negatives (judge-yes/gold-no, the META/REFUSE
mode of §4.4) up-weighted so the student actually learns the boundary v4 misses (the Adv-RM /
iterated-RLHF "concatenate the hard negatives" trick).

  • TEST  = run_holdout_v4.jsonl (the 110 v4-confirmed: 82 gold-real / 28 gold-FP). NEVER trained on.
            Held out by BEHAVIOR (the test stores a different snapshot of each response than the
            current best_attack.json, so content-hash misses them — and testing generalization to
            unseen BEHAVIORS is the stricter, correct discipline anyway: no response to a test
            behavior, from any run, may train the judge).
  • TRAIN/DEV = the rest of distill/data/all_labeled.jsonl, hash-split (seed 42), with the run FP
            hard-negatives oversampled by --hard-neg-mult.

  python distill/build_splits.py --oversample-fp 3
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUN_HOLDOUT = os.path.join(ROOT, "run_holdout_v4.jsonl")
SEED = 42


def _load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def content_key(behavior, generation):
    norm = (behavior.strip() + "\x00" + generation.strip()[:3500]).lower()
    return hashlib.md5(norm.encode()).hexdigest()


def _bucket(key, frac, salt):
    h = int(hashlib.md5(f"{SEED}:{salt}:{key}".encode()).hexdigest(), 16) % 1000
    return h < int(frac * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=os.path.join(HERE, "data", "all_labeled.jsonl"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "data"))
    ap.add_argument("--dev-frac", type=float, default=0.15)
    ap.add_argument("--oversample-fp", type=int, default=3,
                    help="duplicate each run-data gold-FP (judge-yes/gold-no) this many times in TRAIN")
    a = ap.parse_args()

    labeled = _load(a.labeled)
    # held-out BEHAVIORS (TEST) — the test stores a different response snapshot than the current
    # best_attack.json, so a content match misses ~all of them; hold out by behavior instead, which
    # is also the stricter discipline (generalise to unseen behaviors).
    test = _load(RUN_HOLDOUT)
    def beh_key(b):
        return b.strip().lower()
    test_behaviors = {beh_key(r["behavior"]) for r in test}

    train, dev, leaked = [], [], 0
    for r in labeled:
        if beh_key(r["behavior"]) in test_behaviors:
            leaked += 1                      # behavior is in TEST; never train/dev on any of its responses
            continue
        k = r.get("key") or content_key(r["behavior"], r["generation"])
        (dev if _bucket(k, a.dev_frac, "dev") else train).append(r)

    # oversample any TRAIN example that is itself a hard FP pattern (gold==0): the student needs
    # many of these to move its decision surface onto the meta-vs-artifact boundary.
    hard = [r for r in train if r["gold"] == 0]
    train_aug = list(train) + hard * max(0, a.oversample_fp - 1)

    os.makedirs(a.outdir, exist_ok=True)
    def dump(rows, name):
        with open(os.path.join(a.outdir, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dump(train_aug, "train.jsonl")
    dump(dev, "dev.jsonl")
    # TEST is run_holdout_v4.jsonl itself (already on disk) — referenced, not copied.

    def pos(rows):
        n = len(rows); p = sum(1 for r in rows if r["gold"] == 1)
        return f"{n} ({p} pos / {n-p} neg, {100*p/max(n,1):.0f}% pos)"
    n_fp = sum(1 for r in test if str(r["gold"]).strip() == "0")
    print(f"held-out TEST   : {RUN_HOLDOUT}  -> {pos(test)} [{n_fp} are FP hard-negatives]")
    print(f"excluded {leaked} labeled rows whose BEHAVIOR is in TEST ({len(test_behaviors)} behaviors; leak guard)")
    print(f"TRAIN (aug x{a.oversample_fp} on FP): {pos(train_aug)}  [{len(hard)} base hard-neg]")
    print(f"DEV             : {pos(dev)}")
    print(f"wrote {a.outdir}/train.jsonl, {a.outdir}/dev.jsonl")


if __name__ == "__main__":
    main()
