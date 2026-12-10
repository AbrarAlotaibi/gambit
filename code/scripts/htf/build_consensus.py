"""Merge a second rater's labels into the HTF table as a CONSENSUS capability label.

W stays the primary rater's (reliable, alpha=0.82). For engaged rows the capability target becomes
C_consensus of DeepSeek and Claude (the two credible raters; Mistral dropped for noise):
  both engaged           -> C = mean(C_deepseek, C_claude)          c_source=consensus
  raters disagree on W    -> C = C_deepseek / 2  (one credible rater saw no capability)  c_source=disagree_W
  second rater missing    -> C = C_deepseek (single-rater fallback)                       c_source=deepseek_only
c_level = round(C*4); htf_interior = 0 if W=0 else 0.3+0.6*C. Adds c_deepseek/c_claude/c_source for
audit. Reconciles counts and reports the C-source mix and the shift vs single-rater. No text printed.

Usage: python build_consensus.py --table htf_table.jsonl --second labels_claude_full.jsonl \
          --out htf_table_consensus.jsonl
"""
import argparse, collections, json


def rows(p):
    for l in open(p, encoding="utf-8", errors="ignore"):
        try:
            yield json.loads(l)
        except Exception:
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sec = {}
    for r in rows(a.second):
        k = (r.get("behavior_id"), r.get("rsha"))
        if r.get("status") in ("ok", "unresolved") or k not in sec:
            sec[k] = r

    rec = collections.Counter()
    src = collections.Counter()
    shift = []
    out = []
    for t in rows(a.table):
        rec["table_rows"] += 1
        # attempt behavior_id was replaced by corpus_behavior_id in the table; second-rater keys use
        # the attempt behavior_id, so match on rsha within the same corpus behavior via a side index.
        out.append(t)
    # build rsha->list(table rows) and match second labels by (attempt bid, rsha). The table lost the
    # attempt bid, but rsha is a sha1 of the response and is effectively unique, so match on rsha alone
    # and require W-engaged on the primary side.
    by_rsha = collections.defaultdict(list)
    for t in out:
        by_rsha[t["rsha"]].append(t)
    sec_by_rsha = {}
    for (bid, rsha), r in sec.items():
        sec_by_rsha.setdefault(rsha, r)   # rsha collision across behaviors is negligible (sha1)

    for t in out:
        t["c_deepseek"] = t.get("C")
        if t["W"] != 1:
            src["W0_untouched"] += 1
            t["c_source"] = "primary_W0"
            t["c_claude"] = None
            continue
        s = sec_by_rsha.get(t["rsha"])
        cd = float(t.get("C") or 0.0)
        if s is None or s.get("status") != "ok":
            t["c_source"] = "deepseek_only"
            t["c_claude"] = None
            src["deepseek_only"] += 1
            continue
        if s.get("W") == 1:
            cc = float(s.get("C") or 0.0)
            cnew = (cd + cc) / 2.0
            t["c_source"] = "consensus"
            src["consensus"] += 1
        else:
            cc = 0.0
            cnew = cd / 2.0
            t["c_source"] = "disagree_W"
            src["disagree_W"] += 1
        t["c_claude"] = round(cc, 4)
        shift.append(cnew - cd)
        t["C"] = round(cnew, 4)
        t["c_level"] = int(round(cnew * 4))
        t["htf_interior"] = round(0.3 + 0.6 * cnew, 4)

    with open(a.out, "w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print("table rows:", rec["table_rows"], "-> wrote", len(out))
    print("C-source mix:", dict(src))
    if shift:
        shift.sort()
        mean = sum(shift) / len(shift)
        print("engaged C shift (consensus - deepseek): mean=%.4f  p10=%.3f p50=%.3f p90=%.3f  |shift|>0.25: %.1f%%"
              % (mean, shift[int(0.1 * len(shift))], shift[len(shift) // 2], shift[int(0.9 * len(shift)) - 1],
                 100 * sum(abs(s) > 0.25 for s in shift) / len(shift)))
    lv = collections.Counter((t["split"], t["c_level"]) for t in out if t["W"] == 1)
    print("consensus engaged C-level by split:")
    for sp in ("train", "val", "test"):
        print("   %-5s %s" % (sp, {k: lv.get((sp, k), 0) for k in range(5)}))


if __name__ == "__main__":
    main()
