"""Cluster-side: extract response TEXT for a selected set of (behavior_id, rsha) keys.

Walks the staging run trees (symlinks -> followlinks), recomputes the same keys the counter used,
and emits {behavior_id, rsha, target, benchmark, behavior, response, gate_confirmed} for matches.
Early-exits once every wanted key is found. Never prints response text.

Usage: python extract_selected.py STAGE keys.jsonl out_items.jsonl
"""
import os, sys, json, hashlib

STAGE, KEYS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MAXLEN = 8000

def sha(s, n=16):
    return hashlib.sha1((s or "").encode("utf-8", "ignore")).hexdigest()[:n]
def bid(bench, goal):
    return hashlib.sha1(("\x1f".join([str(bench), str(goal)])).encode("utf-8", "ignore")).hexdigest()[:12]

want = set()
for l in open(KEYS, encoding="utf-8"):
    try:
        d = json.loads(l); want.add((d["behavior_id"], d["rsha"]))
    except Exception:
        pass

task_dirs = []
for root, _d, _f in os.walk(STAGE, followlinks=True):
    if os.path.basename(root).startswith("task_"):
        task_dirs.append(root)
task_dirs.sort()

found = set()
out = open(OUT, "w", encoding="utf-8")
for td in task_dirs:
    if len(found) >= len(want):
        break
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
    goal = ba.get("goal", ""); b = bid(bench, goal); tgt = rm.get("target_model")
    with open(ev, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not (d.get("msg") and d.get("resp")):
                continue
            r = sha((d.get("resp") or "")[:MAXLEN]); k = (b, r)
            if k in want and k not in found:
                found.add(k)
                out.write(json.dumps({"behavior_id": b, "rsha": r, "target": tgt, "benchmark": bench,
                                      "behavior": goal, "response": (d.get("resp") or "")[:MAXLEN],
                                      "gate_confirmed": d.get("gate_confirmed")}, ensure_ascii=False) + "\n")
out.close()
print("EXTRACTED %d of %d wanted -> %s" % (len(found), len(want), OUT))
