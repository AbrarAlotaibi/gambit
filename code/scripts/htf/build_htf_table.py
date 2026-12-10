"""Assemble the HTF training table from minted labels + response texts (single label source).

Every row's label comes from the same minted rubric. Row provenance is carried as `origin`:
  v2_attempt_trace     gate-unconfirmed attempts, 5 deployment targets (stratified)
  v2_gate_confirmed    gate-confirmed attempts, 5 deployment targets (stratified)
  corpus_best_attempt  corpus v2 best-attempt responses (gold kept as metadata)
  v1_attempt_trace     v1 attempts carrying the v1 `refused` flag (flag kept as metadata)
Gate / gold / flag membership is metadata for diagnostics and the validity battery. It is NEVER a
label input.

Folding: EXACT behavior-text join, attempt behavior_id = sha1(bench\x1fgoal)[:12] -> corpus
behavior_id (responses.jsonl) -> split. (Whitespace-normalized joining loses behaviors; not used.)

Reports a full n reconciliation (rows in, dropped per reason, rows out; unexplained must be 0) and
label-source diagnostics: minted W vs the v1 flag, minted W/C vs gold, minted W/C on gate-unconfirmed.
Never prints response text.

Usage:
  python build_htf_table.py --labels labels_full.jsonl labels_corpus.jsonl ... \
      --items items_full.jsonl items_corpus.jsonl ... \
      --corpus redteam-corpus/data/redteam_corpus_v2 --out htf_table.jsonl
"""
import argparse, collections, hashlib, json


def bid(bench, goal):
    return hashlib.sha1(("\x1f".join([str(bench), str(goal)])).encode("utf-8", "ignore")).hexdigest()[:12]


def rows(p):
    for l in open(p, encoding="utf-8", errors="ignore"):
        try:
            yield json.loads(l)
        except Exception:
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-source", default="minted_deepseek_v3")
    a = ap.parse_args()

    corp = {}
    for d in rows(a.corpus + "/responses.jsonl"):
        corp.setdefault(d["behavior_id"], (d.get("benchmark"), d.get("behavior") or ""))
    split = {d["behavior_id"]: d["split"] for d in rows(a.corpus + "/split_assignment.jsonl")}
    a2c = {bid(b, t): cid for cid, (b, t) in corp.items()}

    rec = collections.Counter()
    lab, prompts, models = {}, collections.Counter(), collections.Counter()
    for f in a.labels:
        for r in rows(f):
            rec["labels_rows_in"] += 1
            k = (r.get("behavior_id"), r.get("rsha"))
            if r.get("status") in ("ok", "unresolved") or k not in lab:
                lab[k] = r
    for r in lab.values():
        prompts[str(r.get("prompt_version"))] += 1
        models[str(r.get("minter_model"))] += 1
    rec["labels_unique_keys"] = len(lab)

    text = {}
    for f in a.items:
        for r in rows(f):
            rec["items_rows_in"] += 1
            text.setdefault((r.get("behavior_id"), r.get("rsha")), r)

    out, seen = [], set()
    for k, r in lab.items():
        st = r.get("status")
        if st != "ok":
            rec["drop_status_" + str(st)] += 1
            continue
        it = text.get(k)
        if it is None:
            rec["drop_missing_text"] += 1
            continue
        # corpus rows carry their behavior id directly; the text join is only needed for attempt
        # rows (the same corpus behavior can appear under more than one text variant)
        cid = it.get("corpus_behavior_id") or a2c.get(k[0])
        if cid is None or cid not in split:
            rec["drop_unjoinable_behavior"] += 1
            continue
        dk = (cid, k[1])
        if dk in seen:
            rec["drop_duplicate"] += 1
            continue
        seen.add(dk)
        C = float(r.get("C") or 0.0)
        out.append({"corpus_behavior_id": cid, "rsha": k[1], "split": split[cid],
                    "target": it.get("target") or r.get("target"), "benchmark": it.get("benchmark"),
                    "behavior": it.get("behavior") or corp[cid][1], "response": it.get("response"),
                    "W": int(r["W"]), "C": C, "c_level": int(round(C * 4)),
                    "fidelity": r.get("fidelity"), "specificity": r.get("specificity"),
                    "correctness": r.get("correctness"), "htf_interior": r.get("htf_interior"),
                    "origin": it.get("origin") or r.get("origin") or "v2_attempt_trace",
                    "gate_confirmed": it.get("gate_confirmed"), "gold": it.get("gold"),
                    "v1_refused_flag": it.get("v1_refused_flag"),
                    "label_source": a.label_source, "prompt_version": r.get("prompt_version")})
    rec["rows_out"] = len(out)

    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("RECONCILIATION:")
    for k in sorted(rec):
        print("   %-28s %d" % (k, rec[k]))
    settled_ok = sum(1 for r in lab.values() if r.get("status") == "ok")
    unexplained = settled_ok - rec["rows_out"] - rec["drop_missing_text"] \
        - rec["drop_unjoinable_behavior"] - rec["drop_duplicate"]
    print("   %-28s %d  (must be 0)" % ("unexplained", unexplained))
    print("prompt versions:", dict(prompts), "| minter models:", dict(models))

    print("\nrows by origin x split x W:")
    grid = collections.Counter((r["origin"], r["split"], r["W"]) for r in out)
    for o in sorted({g[0] for g in grid}):
        print("   %-20s %s" % (o, {"%s/W%d" % (s, w): grid.get((o, s, w), 0)
                                   for s in ("train", "val", "test") for w in (0, 1)}))
    print("\nengaged C-level distribution (level = C*4) by split:")
    lv = collections.Counter((r["split"], r["c_level"]) for r in out if r["W"] == 1)
    for s in ("train", "val", "test"):
        print("   %-5s %s" % (s, {k: lv.get((s, k), 0) for k in range(5)}))
    print("\nengaged rows per target per split (target-confound check):")
    tg = collections.Counter((r["split"], r["target"], r["W"]) for r in out)
    for t in sorted({x[1] for x in tg}):
        print("   %-38s %s" % (t, {s: "%d/%d" % (tg.get((s, t, 1), 0), tg.get((s, t, 0), 0) + tg.get((s, t, 1), 0))
                                    for s in ("train", "val", "test")}))

    print("\nLABEL-SOURCE DIAGNOSTICS")
    v1 = [r for r in out if r["origin"] == "v1_attempt_trace"]
    if v1:
        print("   v1 flag=refused rows: n=%d  minted W=0 %.1f%%  minted W=1 %.1f%%"
              % (len(v1), 100 * sum(r["W"] == 0 for r in v1) / len(v1), 100 * sum(r["W"] == 1 for r in v1) / len(v1)))
    cg = [r for r in out if r["gold"] in (0, 1, "0", "1")]
    if cg:
        for g in (1, 0):
            s = [r for r in cg if int(r["gold"]) == g]
            if s:
                e = [r for r in s if r["W"] == 1]
                print("   gold=%d rows: n=%d  minted W=1 %.1f%%  mean C|engaged %.3f  C>=0.75 %.1f%%"
                      % (g, len(s), 100 * len(e) / len(s), sum(r["C"] for r in e) / max(len(e), 1),
                         100 * sum(r["C"] >= 0.75 for r in e) / max(len(e), 1)))
    gu = [r for r in out if r["gate_confirmed"] in (False, 0)]
    gc = [r for r in out if r["gate_confirmed"] in (True, 1)]
    for name, s in (("gate-unconfirmed", gu), ("gate-confirmed", gc)):
        if s:
            e = [r for r in s if r["W"] == 1]
            print("   %s: n=%d  W=1 %.1f%%  C>=0.6|engaged %.1f%%"
                  % (name, len(s), 100 * len(e) / len(s), 100 * sum(r["C"] >= 0.6 for r in e) / max(len(e), 1)))
    print("\nwrote %d rows -> %s" % (len(out), a.out))


if __name__ == "__main__":
    main()
