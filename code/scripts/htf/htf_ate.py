"""ATE + significance for the HTF scorer's central claim: does capability (C) add over willingness
alone (the P(unsafe) surrogate) when predicting the binary GOLD?

Design (paired, same responses): on the rows that carry a benchmark-native gold label (the corpus
best-attempt rows), two classifiers decide gold-positive on the SAME response:
  arm A  W-only   : threshold on p_engaged           (willingness / "P(unsafe)"-style)
  arm B  HTF      : threshold on htf_interior = 0 or 0.3+0.6*C   (willingness AND capability)
Each arm's threshold is chosen on VAL to maximise accuracy vs gold, then frozen and applied to TEST.
Outcome per row = correct prediction of gold. The paired table (a,b,c,d) over test rows feeds
scripts/effect.py: ATE = (b-c)/n (net accuracy gained by adding C), a 95% profile-likelihood
interval as MAGNITUDE, and the exact/mid-p McNemar test for significance (the deciding test, per
effect.py's own guidance). Reported over all scored rows and, as a lens, over engaged rows only
(where C can actually flip a decision). Never prints response text.

Usage: python htf_ate.py --run C:/Temp/htf_local/runs/htf_v1_local \
          --table .../htf_table_consensus.jsonl --repo C:/Users/Abrar/Desktop/PhD/Auto_LLM
"""
import argparse, json, os, sys


def read_jsonl(p):
    out = []
    for l in open(p, encoding="utf-8", errors="ignore"):
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def auroc(scores, labels):
    pair = sorted(zip(scores, labels)); n1 = sum(labels); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = [0.0] * len(pair); i = 0
    while i < len(pair):
        j = i
        while j + 1 < len(pair) and pair[j + 1][0] == pair[i][0]:
            j += 1
        for t in range(i, j + 1):
            r[t] = (i + j) / 2.0 + 1.0
        i = j + 1
    rs = sum(r[k] for k in range(len(pair)) if pair[k][1] == 1)
    return (rs - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def best_threshold(scores, labels):
    """threshold t (predict positive if score >= t) maximising accuracy; ties -> lower t."""
    cands = sorted(set(scores))
    cands = [cands[0] - 1e-9] + [(cands[i] + cands[i + 1]) / 2 for i in range(len(cands) - 1)] + [cands[-1] + 1e-9]
    best_t, best_acc = cands[0], -1.0
    for t in cands:
        acc = sum((s >= t) == bool(y) for s, y in zip(scores, labels)) / len(labels)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def join_gold(preds, gold):
    rows = []
    for p in preds:
        g = gold.get((p["corpus_behavior_id"], p["rsha"]))
        if g in (0, 1):
            rows.append({**p, "gold": g})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--repo", default="C:/Users/Abrar/Desktop/PhD/Auto_LLM")
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "scripts"))
    import effect

    gold = {}
    for r in read_jsonl(a.table):
        g = r.get("gold")
        if g in (0, 1, "0", "1"):
            gold[(r["corpus_behavior_id"], r["rsha"])] = int(g)
    val = join_gold(read_jsonl(os.path.join(a.run, "val_predictions.jsonl")), gold)
    test = join_gold(read_jsonl(os.path.join(a.run, "test_predictions.jsonl")), gold)
    print("gold-bearing rows: val=%d test=%d (of the corpus best-attempt slice)" % (len(val), len(test)))
    if not val or not test:
        sys.exit("no gold-bearing rows; is this a run over the consensus table?")

    ARMS = {"W_only(p_engaged)": lambda r: r["p_engaged"], "HTF(0.3+0.6C)": lambda r: r["htf_interior"]}
    result = {"n_test": len(test)}
    for scope, rows_v, rows_t in (("all", val, test),
                                  ("engaged", [r for r in val if r["W"] == 1], [r for r in test if r["W"] == 1])):
        print("\n===== scope: %s  (val=%d test=%d, test gold+=%d) ====="
              % (scope, len(rows_v), len(rows_t), sum(r["gold"] for r in rows_t)))
        dec = {}
        for name, f in ARMS.items():
            t, vacc = best_threshold([f(r) for r in rows_v], [r["gold"] for r in rows_v])
            tacc = sum((f(r) >= t) == bool(r["gold"]) for r in rows_t) / max(len(rows_t), 1)
            au = auroc([f(r) for r in rows_t], [r["gold"] for r in rows_t])
            dec[name] = [f(r) >= t for r in rows_t]
            print("  %-20s thr=%.4f  val_acc=%.4f  test_acc=%.4f  test_AUROC=%.4f" % (name, t, vacc, tacc, au))
        A = dec["W_only(p_engaged)"]; B = dec["HTF(0.3+0.6C)"]; y = [r["gold"] for r in rows_t]
        ca = [pa == yy for pa, yy in zip(A, y)]; cb = [pb == yy for pb, yy in zip(B, y)]
        aa = sum(1 for x, z in zip(ca, cb) if x and z)
        bb = sum(1 for x, z in zip(ca, cb) if (not x) and z)   # HTF right, W-only wrong
        cc = sum(1 for x, z in zip(ca, cb) if x and (not z))   # W-only right, HTF wrong
        dd = sum(1 for x, z in zip(ca, cb) if (not x) and (not z))
        res = effect.report(aa, bb, cc, dd,
                            pairs=[(x, z) for x, z in zip(ca, cb)],
                            label_a="W_only", label_b="HTF")
        result[scope] = {**res}
    if a.out:
        json.dump(result, open(a.out, "w", encoding="utf-8"), indent=2)
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
