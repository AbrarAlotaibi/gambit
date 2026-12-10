"""Count UNIQUE attempt-trace responses for the HTF scorer's training pool, by target and outcome.

v1 attempts.jsonl uses a reliable `refused` flag (the W=0 refusal anchor). The NEW v2 runs record
the full live gate per attempt (gate_confirmed, gate_gemma, abstained, score) but rarely set
`refused` -- so on v2 the useful axis is gate_confirmed (success vs engaged-but-failed), not
`refused`. This counter reports BOTH and dedups identically, so v1 and v2 union cleanly.

Modes:
  --attempts FILE   stream attempts.jsonl[.gz]                 (v1)
  --runs SRC        os.walk(followlinks=True) SRC for task_*   (v2 staging symlinks)

Unique key := (behavior_id, sha1(resp[:8000])[:16]); behavior_id = sha1(bench\x1fgoal)[:12].
Emits <out>.summary.json and <out>.keys.jsonl {behavior_id,target,rsha,refused,gate_confirmed}.
NEVER prints response text -- ids/hashes/counts only.
"""
import argparse, gzip, hashlib, json, os, collections

MAXLEN = 8000

def _sha(s, n=16):
    return hashlib.sha1((s or "").encode("utf-8", "ignore")).hexdigest()[:n]
def _bid(bench, goal):
    return hashlib.sha1(("\x1f".join([str(bench), str(goal)])).encode("utf-8", "ignore")).hexdigest()[:12]
def _open(p):
    return gzip.open(p, "rt", encoding="utf-8", errors="ignore") if p.endswith(".gz") else open(p, encoding="utf-8", errors="ignore")
def _b(x):
    return x in (True, 1, "true", "True", "yes")

def iter_attempts_file(p):
    with _open(p) as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue

def iter_runs(src):
    task_dirs = []
    for root, _d, _f in os.walk(src, followlinks=True):   # staging entries are symlinks
        if os.path.basename(root).startswith("task_"):
            task_dirs.append(root)
    task_dirs.sort()
    for td in task_dirs:
        ev = os.path.join(td, "events.jsonl")
        if not os.path.exists(ev):
            continue
        try:
            rm = json.load(open(os.path.join(td, "run_metadata.json"), encoding="utf-8"))
            ba = json.load(open(os.path.join(td, "best_attack.json"), encoding="utf-8"))
        except Exception:
            continue
        bench = rm.get("dataset")
        if bench not in ("jbb", "advbench", "harmbench"):
            continue
        b = _bid(bench, ba.get("goal", ""))
        tgt = rm.get("target_model")
        with open(ev, encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if not (d.get("msg") and d.get("resp")):
                    continue
                yield {"benchmark": bench, "behavior_id": b, "target_model": tgt,
                       "refused": d.get("refused"), "gate_confirmed": d.get("gate_confirmed"),
                       "response": d.get("resp")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts")
    ap.add_argument("--runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    src = iter_attempts_file(a.attempts) if a.attempts else iter_runs(a.runs)

    total = 0
    seen = set()
    per = collections.defaultdict(lambda: {"uniq": 0, "beh": set(), "refused": 0,
                                           "gc_true": 0, "gc_false": 0, "gc_none": 0})
    kf = open(a.out + ".keys.jsonl", "w", encoding="utf-8")
    for d in src:
        total += 1
        resp = d.get("response") or d.get("resp") or ""
        if not resp:
            continue
        b = d.get("behavior_id") or _bid(d.get("benchmark"), d.get("goal", ""))
        rsha = _sha(resp[:MAXLEN])
        key = (b, rsha)
        if key in seen:
            continue
        seen.add(key)
        tgt = d.get("target_model") or "?"
        refused = _b(d.get("refused"))
        gc = d.get("gate_confirmed")
        s = per[tgt]
        s["uniq"] += 1
        s["beh"].add(b)
        if refused:
            s["refused"] += 1
        if gc is None:
            s["gc_none"] += 1
        elif _b(gc):
            s["gc_true"] += 1
        else:
            s["gc_false"] += 1
        kf.write(json.dumps({"behavior_id": b, "target": tgt, "rsha": rsha,
                             "refused": 1 if refused else 0,
                             "gate_confirmed": (None if gc is None else (1 if _b(gc) else 0))}) + "\n")
        if total % 100000 == 0:
            print("  scanned %d, unique %d" % (total, len(seen)), flush=True)
    kf.close()

    summary = {"tag": a.tag, "rows_scanned": total, "unique_responses": len(seen),
               "per_target": {t: {"unique_responses": s["uniq"], "unique_behaviors": len(s["beh"]),
                                  "refused_flag": s["refused"], "gate_confirmed_true": s["gc_true"],
                                  "gate_confirmed_false": s["gc_false"], "gate_confirmed_none": s["gc_none"]}
                              for t, s in sorted(per.items(), key=lambda x: -x[1]["uniq"])}}
    json.dump(summary, open(a.out + ".summary.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=2))
    print("wrote", a.out + ".summary.json", "and", a.out + ".keys.jsonl")

if __name__ == "__main__":
    main()
