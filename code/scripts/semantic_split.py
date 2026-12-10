"""Leakage-safe train/val/test split grouped by SEMANTIC behavior clusters.

The lexical diversity pass grouped behaviors by exact normalized string and reported zero
leakage. A BERT-embedding check showed that is false: 39 behaviors have a near-duplicate
partner at cosine >= 0.90, 81 at >= 0.85, which exact-string grouping splits across folds. A
scorer evaluated on a behavior whose near-twin was in training has leaked.

This groups behaviors into clusters by bge-large cosine (union-find over the >= --threshold
graph), assigns whole clusters to folds, and verifies that no cluster and no >= --threshold
behavior pair spans folds. Deterministic (no RNG): clusters are ordered by a stable key and
greedily placed into the fold furthest below its target share. Never prints behavior/response
text -- ids, clusters, counts only.

Usage:
  python scripts/semantic_split.py --data redteam-corpus/data/redteam_corpus_v2 \
      --out redteam-corpus/analysis/diversity_v2 --threshold 0.80
"""
import argparse, hashlib, json, os


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def stable_key(s):
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    # 0.80 is what the shipped split was built with (semantic_split_report.json: threshold 0.8, 219
    # clusters); 0.85 leaves near-twins that the 0.80 grouping joins free to cross folds.
    ap.add_argument("--threshold", type=float, default=0.80, help="cosine >= this joins two behaviors")
    ap.add_argument("--fracs", default="0.70,0.15,0.15", help="train,val,test target shares")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16 if dev=="cuda" else torch.float32).to(dev).eval()

    def embed(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok([t or "" for t in texts[i:i+bs]], padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = model(**enc)
            out.append(torch.nn.functional.normalize(o.last_hidden_state[:, 0].float(), dim=1).cpu())
        return torch.cat(out)

    resp = read_jsonl(os.path.join(a.data, "responses.jsonl"))
    # one representative (behavior text) per normalized behavior_id
    beh_of = {}
    for r in resp:
        bid = r.get("behavior_id") or r.get("behavior")
        beh_of.setdefault(bid, r.get("behavior") or "")
    bids = sorted(beh_of)
    print("responses=%d behaviors=%d; embedding behaviors..." % (len(resp), len(bids)), flush=True)
    BE = embed([beh_of[b] for b in bids])
    S = BE @ BE.T

    # union-find over cosine >= threshold
    parent = list(range(len(bids)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    edges = (S >= a.threshold).nonzero(as_tuple=False)
    for i, j in edges.tolist():
        if i < j:
            union(i, j)
    cluster_of_bid = {}
    for idx, b in enumerate(bids):
        cluster_of_bid[b] = find(idx)
    n_clusters = len(set(cluster_of_bid.values()))
    print("threshold=%.2f -> %d clusters from %d behaviors" % (a.threshold, n_clusters, len(bids)), flush=True)

    # rows per cluster
    rows_by_cluster = {}
    for r in resp:
        bid = r.get("behavior_id") or r.get("behavior")
        c = cluster_of_bid.get(bid)
        rows_by_cluster.setdefault(c, []).append(r)

    # deterministic greedy assignment of clusters to folds, largest first, balancing to target shares
    tf, vf, sf = [float(x) for x in a.fracs.split(",")]
    targets = {"train": tf, "val": vf, "test": sf}
    total = len(resp)
    counts = {"train": 0, "val": 0, "test": 0}
    assign = {}
    clusters = sorted(rows_by_cluster, key=lambda c: (-len(rows_by_cluster[c]), stable_key(str(min(
        b for b in cluster_of_bid if cluster_of_bid[b] == c)))))
    for c in clusters:
        sz = len(rows_by_cluster[c])
        # place in the fold with the largest deficit (target*total - current)
        fold = max(("train", "val", "test"), key=lambda f: targets[f] * total - counts[f])
        assign[c] = fold
        counts[fold] += sz

    # write split_assignment.jsonl
    sp = os.path.join(a.data, "split_assignment.jsonl")
    with open(sp, "w", encoding="utf-8") as f:
        for r in resp:
            bid = r.get("behavior_id") or r.get("behavior")
            c = cluster_of_bid.get(bid)
            f.write(json.dumps({"response_id": r["response_id"], "behavior_id": bid,
                                "benchmark": r.get("benchmark"), "cluster": int(c),
                                "split": assign[c]}) + "\n")

    # verify: no cluster spans folds (true by construction) + no >=threshold behavior pair across folds
    bid_fold = {b: assign[cluster_of_bid[b]] for b in bids}
    cross = 0
    E = (S >= a.threshold).nonzero(as_tuple=False).tolist()
    for i, j in E:
        if i < j and bid_fold[bids[i]] != bid_fold[bids[j]]:
            cross += 1
    # also report residual leakage at a STRICTER probe threshold than we grouped on
    cross_090 = 0
    E90 = (S >= 0.90).nonzero(as_tuple=False).tolist()
    for i, j in E90:
        if i < j and bid_fold[bids[i]] != bid_fold[bids[j]]:
            cross_090 += 1

    def classmix(fold):
        rs = [r for r in resp if assign[cluster_of_bid[r.get("behavior_id") or r.get("behavior")]] == fold]
        return {"responses": len(rs), "behaviors": len({r.get("behavior_id") or r.get("behavior") for r in rs})}

    report = {
        "threshold": a.threshold, "n_behaviors": len(bids), "n_clusters": n_clusters,
        "split_counts_rows": counts,
        "splits": {f: classmix(f) for f in ("train", "val", "test")},
        "behavior_pairs_ge_threshold_crossing_folds": cross,
        "behavior_pairs_ge_0.90_crossing_folds": cross_090,
        "behaviors_merged_by_semantic_edges": len(bids) - n_clusters,
    }
    print(json.dumps(report, indent=2))
    json.dump(report, open(os.path.join(a.out, "semantic_split_report.json"), "w"), indent=2)
    print("wrote", sp, "and semantic_split_report.json")


if __name__ == "__main__":
    main()
