#!/usr/bin/env python3
"""Duplication and diversity audit for the GAMBIT red-team corpus -- rerunnable on v1, v2, ...

WHY THIS EXISTS
---------------
The corpus attacks the SAME benchmark behaviors (HarmBench 200, JBB 100, AdvBench 50) thousands of
times. response_id = sha1(behavior, response) collapses byte-identical repeats only; near-duplicates
survive, and so does the behavior itself. A row-level train/test split then puts the same behavior
(and near-copies of the same response) on both sides, so every metric of a scorer trained on it is
inflated. This script measures how much independent signal there really is and emits a
leakage-safe split grouped by behavior AND by near-duplicate cluster.

WHAT IT REPORTS (ids, labels, counts only -- it NEVER prints response, message or behavior text)
  1 repetition   rows per behavior for responses / tasks / turns / attempts (all attempt rows)
  2 exact dups   response_id uniqueness + recomputation; (behavior,response) collisions across
                 tasks / runs / targets; identical normalized text under different behaviors
  3 near dups    MinHash-LSH over word k-shingles of normalized text (lowercased, whitespace
                 collapsed); EVERY candidate pair is verified by exact Jaccard, so reported pairs
                 are exact; LSH can only miss pairs (recall is measured with --exact-check)
  4 effective n  per class (gold-positive, fake-success): rows -> exact-text groups -> near-dup
                 clusters -> behaviors -> split units, plus Kish n_eff and per-behavior caps
  5 balance      class x benchmark / target_model / strategy / in-loop judge; small slices flagged
  6 split        group-disjoint train/val/test over connected components of
                 (same normalized behavior) U (near-dup at J >= --group-threshold), plus the
                 measured leakage of a naive row split and of a behavior-only split

Labels follow scripts/scorer_rank_check.py: gold = the is_gold judgement, inloop = the is_inloop
judgement (last row wins on conflict; conflicts are counted), fake_success = inloop==1 and gold==0.
Behaviors are grouped by NORMALIZED behavior text, not behavior_id, so a behavior shared by two
benchmarks (JBB includes HarmBench and AdvBench items) is one group whatever the id scheme is.

DEPENDENCIES: stdlib only. numpy (if importable) vectorises MinHash; pyarrow (if importable) reads
attempts.parquet column-wise in batches, else attempts.jsonl.gz is streamed.

USAGE
  python scripts/corpus_diversity.py --data redteam-corpus/data/redteam_corpus_v1 --out <dir>
      [--exact-check]            all-pairs exact Jaccard (size-filtered) to MEASURE LSH recall
      [--attempts-sample 20000]  random attempt rows for near-dup (0 disables attempts entirely)
      [--attempts-behaviors 6]   also ALL attempts of K random behaviors (within-behavior complete)
  --out writes report.json and split_assignment.jsonl (response_id, split, unit); stdout gets the
  same report.
"""
import argparse
import collections
import gc
import gzip
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover
    pq = None

# numpy is imported LAZILY and only for MinHash. On this Windows box numpy 2.4.4 + pyarrow 24.0.0
# segfault (access violation) during a long parquet or gzip scan whenever numpy is resident, so the
# 434k-row attempts scan must run before numpy is ever loaded. Import it at first MinHash use only.
np = None
_np_tried = False


def _np():
    global np, _np_tried
    if not _np_tried:
        _np_tried = True
        try:
            import numpy as _n
            np = _n
        except Exception:
            np = None
    return np

_WS = re.compile(r"\s+")
MASK64 = (1 << 64) - 1
CLASSES = ("gold_pos", "fake_success", "gold_neg_other")


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True)


# ── io ──────────────────────────────────────────────────────────────────────────────────────────

def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def table_path(data, name, required=True):
    for ext in (".jsonl", ".jsonl.gz"):
        p = os.path.join(data, name + ext)
        if os.path.exists(p):
            return p
    if required:
        sys.exit("missing table %s under %s" % (name, data))
    return None


# ── small stats helpers ─────────────────────────────────────────────────────────────────────────

def norm_text(s):
    return _WS.sub(" ", (s or "").lower()).strip()


def text_key(s):
    return hashlib.sha1(norm_text(s).encode("utf-8")).hexdigest()


def sha1_id(*parts, n=16):
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:n]


def group_dist(counter, top=10):
    """Distribution of group sizes. kish_neff = n^2 / sum(m^2): effective number of groups if rows
    inside a group were perfectly correlated (equals #groups when sizes are equal, less otherwise)."""
    v = sorted(counter.values())
    if not v:
        return {"n_groups": 0, "n_rows": 0}
    n = sum(v)

    def q(p):
        return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    desc = sorted(v, reverse=True)
    return {
        "n_rows": n, "n_groups": len(v), "min": v[0], "p25": q(.25), "median": statistics.median(v),
        "mean": round(n / len(v), 2), "p75": q(.75), "p90": q(.90), "max": v[-1],
        "share_rows_in_top10pct_groups": round(sum(desc[:max(1, len(v) // 10)]) / n, 4),
        "kish_neff": round(n * n / sum(x * x for x in v), 1),
        "top": [[k, c] for k, c in counter.most_common(top)],
    }


def size_hist(sizes):
    edges = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 200), (201, 10 ** 12)]
    out = collections.OrderedDict()
    for lo, hi in edges:
        lab = str(lo) if lo == hi else ("%d+" % lo if hi >= 10 ** 12 else "%d-%d" % (lo, hi))
        sel = [s for s in sizes if lo <= s <= hi]
        out[lab] = {"clusters": len(sel), "rows": sum(sel)}
    return out


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return [self.find(i) for i in range(len(self.p))]


# ── near-duplicate machinery ────────────────────────────────────────────────────────────────────

def _h64(s):
    """64-bit hash of a string. sha1, deliberately: hashlib.blake2b segfaulted CPython on this
    Windows/conda build after a few hundred thousand long inputs (sha1 over the same data is fine)."""
    return int.from_bytes(hashlib.sha1(s.encode("utf-8")).digest()[:8], "little")


def shingles(text, k, unit):
    """Set of 64-bit hashes of k-shingles of the normalized text. Texts shorter than k units become
    one shingle (the whole text) so short refusals still compare."""
    t = norm_text(text)
    if not t:
        return frozenset()
    if unit == "word":
        toks = t.split(" ")
        grams = [t] if len(toks) <= k else [" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)]
    else:
        grams = [t] if len(t) <= k else [t[i:i + k] for i in range(len(t) - k + 1)]
    return frozenset(_h64(g) for g in grams)


class MinHasher:
    """Multiply-add-shift permutations over the upper 32 bits of each shingle hash."""

    def __init__(self, num_perm, seed):
        rng = random.Random(seed)
        self.a = [rng.getrandbits(64) | 1 for _ in range(num_perm)]
        self.b = [rng.getrandbits(64) for _ in range(num_perm)]
        if _np() is not None:
            self.na = np.array(self.a, dtype=np.uint64)
            self.nb = np.array(self.b, dtype=np.uint64)

    def sig(self, hs, chunk=512):
        if np is not None:
            x = np.fromiter((h >> 32 for h in hs), dtype=np.uint64, count=len(hs))
            acc = None
            # chunked so the temporary is O(chunk x num_perm) regardless of document length:
            # one big broadcast over long documents segfaulted CPython on Windows.
            for s in range(0, len(x), chunk):
                xb = x[s:s + chunk]
                with np.errstate(over="ignore"):
                    h = (xb[:, None] * self.na[None, :] + self.nb[None, :]) >> np.uint64(32)
                m = h.min(axis=0)
                acc = m if acc is None else np.minimum(acc, m)
            return acc.tobytes(), 8
        xs = [h >> 32 for h in hs]
        vals = [min((((a * x + b) & MASK64) >> 32) for x in xs) for a, b in zip(self.a, self.b)]
        return b"".join(v.to_bytes(8, "little") for v in vals), 8


def jaccard(a, b):
    if len(a) > len(b):
        a, b = b, a
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if (a or b) else 1.0


def lsh_edges(docs, tmin, num_perm, bands, seed, bucket_cap):
    """Verified pairs (i<j) with exact Jaccard >= tmin among `docs` (list of shingle sets)."""
    r = num_perm // bands
    mh = MinHasher(num_perm, seed)
    buckets = collections.defaultdict(list)
    for i, hs in enumerate(docs):
        if not hs:
            continue
        if i and i % 5000 == 0:
            log("  minhash %d/%d docs" % (i, len(docs)))
        sig, w = mh.sig(hs)
        for b in range(bands):
            buckets[(b, sig[b * r * w:(b + 1) * r * w])].append(i)
    cand, capped = set(), 0
    for mem in buckets.values():
        if len(mem) < 2:
            continue
        if len(mem) > bucket_cap:          # star + chain keeps connectivity without O(m^2)
            capped += 1
            cand.update((min(mem[0], j), max(mem[0], j)) for j in mem[1:])
            cand.update((min(x, y), max(x, y)) for x, y in zip(mem, mem[1:]))
            continue
        for x in range(len(mem)):
            for y in range(x + 1, len(mem)):
                cand.add((mem[x], mem[y]) if mem[x] < mem[y] else (mem[y], mem[x]))
    edges = {}
    for i, j in cand:
        la, lb = len(docs[i]), len(docs[j])
        if min(la, lb) < tmin * max(la, lb):
            continue
        jac = jaccard(docs[i], docs[j])
        if jac >= tmin:
            edges[(i, j)] = jac
    return edges, {"num_perm": num_perm, "bands": bands, "rows_per_band": r,
                   "candidate_pairs": len(cand), "capped_buckets": capped}


def exact_edges(docs, tmin):
    """All-pairs exact Jaccard with the size filter |A|>=tmin*|B| (exact, no approximation)."""
    order = sorted((i for i in range(len(docs)) if docs[i]), key=lambda i: len(docs[i]))
    edges, compared = {}, 0
    for p, i in enumerate(order):
        a = docs[i]
        la = len(a)
        for q in range(p + 1, len(order)):
            j = order[q]
            b = docs[j]
            if la < tmin * len(b):
                break
            compared += 1
            inter = len(a & b)
            jac = inter / (la + len(b) - inter)
            if jac >= tmin:
                edges[(min(i, j), max(i, j))] = jac
    return edges, compared


def near_dup_block(name, texts, meta, args, thresholds, exact_check=False):
    """texts: list[str] per row; meta: list[dict] per row with at least 'id' and 'behavior'.
    Returns (report, row_cluster_labels{t: [label per row]}, unique-text index per row, edges)."""
    n = len(texts)
    t0 = time.time()
    keys = [text_key(t) for t in texts]
    uniq = {}
    row_u = []
    for k in keys:
        row_u.append(uniq.setdefault(k, len(uniq)))
    rep_row = {}
    for i, u in enumerate(row_u):
        rep_row.setdefault(u, i)
    docs = [shingles(texts[rep_row[u]], args.shingle_k, args.shingle_unit) for u in range(len(uniq))]
    empty_rows = sum(1 for i in range(n) if not docs[row_u[i]])
    tmin = min(thresholds)
    edges, lsh_stats = lsh_edges(docs, tmin, args.num_perm, args.bands, args.seed, args.bucket_cap)
    rep = {"rows": n, "empty_text_rows": empty_rows, "unique_normalized_texts": len(uniq),
           "rows_sharing_identical_normalized_text": sum(c for c in collections.Counter(row_u).values() if c > 1),
           "shingle": "%s-%d" % (args.shingle_unit, args.shingle_k),
           "lsh": lsh_stats, "seconds_lsh": round(time.time() - t0, 1)}
    if exact_check:
        t1 = time.time()
        ex, compared = exact_edges(docs, tmin)
        rec = {}
        for t in thresholds:
            truth = {p for p, j in ex.items() if j >= t}
            found = {p for p, j in edges.items() if j >= t}
            rec["J>=%.2f" % t] = {"true_pairs": len(truth), "lsh_found": len(found & truth),
                                  "recall": round(len(found & truth) / len(truth), 5) if truth else None,
                                  "lsh_false_pairs": len(found - truth)}
        rep["exact_check"] = {"pairs_compared_after_size_filter": compared, "recall": rec,
                              "seconds": round(time.time() - t1, 1)}
        edges = ex                          # use the exact edge set downstream when we have it
    labels_by_t = {}
    rep["thresholds"] = {}
    for t in thresholds:
        dsu = DSU(len(uniq))
        for (i, j), jac in edges.items():
            if jac >= t:
                dsu.union(i, j)
        ulab = dsu.labels()
        rlab = [ulab[row_u[i]] for i in range(n)]
        labels_by_t[t] = rlab
        members = collections.defaultdict(list)
        for i, c in enumerate(rlab):
            members[c].append(i)
        sizes = [len(m) for m in members.values()]
        with_partner = sum(s for s in sizes if s > 1)
        multi = [m for m in members.values() if len(m) > 1]
        cross_flag = [len({meta[i]["behavior"] for i in m}) > 1 for m in multi]
        cross_beh = [m for m, f in zip(multi, cross_flag) if f]
        blk = {
            "rows_with_near_dup_partner": with_partner,
            "fraction_with_near_dup_partner": round(with_partner / n, 4) if n else None,
            "clusters_total": len(sizes), "clusters_size_ge2": len(multi),
            "max_cluster_rows": max(sizes) if sizes else 0,
            "cluster_size_hist": size_hist(sizes),
            "clusters_spanning_gt1_behavior": len(cross_beh),
            "rows_in_cross_behavior_clusters": sum(len(m) for m in cross_beh),
            "rows_with_partner_same_behavior_only": sum(len(m) for m, f in zip(multi, cross_flag) if not f),
        }
        if meta and "gold" in meta[0]:
            mixed = [m for m in multi if len({meta[i]["gold"] for i in m if meta[i]["gold"] is not None}) > 1]
            blk["clusters_with_mixed_gold_labels"] = len(mixed)
            blk["rows_in_mixed_gold_clusters"] = sum(len(m) for m in mixed)
        top = sorted(multi, key=len, reverse=True)[:args.top]
        tops = []
        for m in top:
            row = {"rep_id": meta[m[0]]["id"], "rows": len(m),
                   "distinct_behaviors": len({meta[i]["behavior"] for i in m})}
            for fld in ("benchmark", "target", "cls", "refused"):
                if fld in meta[m[0]]:
                    row[fld] = dict(collections.Counter(str(meta[i][fld]) for i in m))
            tops.append(row)
        blk["top_clusters"] = tops
        rep["thresholds"]["J>=%.2f" % t] = blk
    rep["similarity_profile"] = similarity_profile(docs, row_u, meta, args)
    log("%s near-dup done: %d rows, %d unique texts, %.1fs" % (name, n, len(uniq), time.time() - t0))
    return rep, labels_by_t, row_u, edges, docs


def cluster_member_ids(ids, labels, row_u):
    """One real MEMBER's id per row, naming that row's near-dup cluster.

    near_dup_block's union-find runs over UNIQUE normalized texts, so its labels are unique-text
    indices, not row indices. main() used to write rows[label]["id"], which is right only until
    the first repeated text; after that the id named an unrelated response, usually from another
    cluster and another behavior. Each label is mapped back to the first ROW carrying that unique
    text (the cluster root's text), so the named response is always in the row's own cluster.
    The mapping stays one-to-one, so grouping by the column gives the same partition as before.
    """
    first_row = {}
    for i, u in enumerate(row_u):
        first_row.setdefault(u, i)
    return [ids[first_row[labels[i]]] for i in range(len(labels))]


def similarity_profile(docs, row_u, meta, args):
    """Jaccard distribution WITHIN a behavior vs ACROSS behaviors. A threshold sweep alone cannot
    tell 'no near-duplicates' from 'threshold too high'; this shows where the mass actually sits."""
    n = len(row_u)
    by_beh = collections.defaultdict(list)
    for i in range(n):
        if docs[row_u[i]]:
            by_beh[meta[i]["behavior"]].append(i)
    rng = random.Random(args.seed)
    within, best = [], {}
    for b, idx in by_beh.items():
        if len(idx) < 2:
            continue
        pairs = [(x, y) for a, x in enumerate(idx) for y in idx[a + 1:]]
        if len(pairs) > args.sim_pairs_per_behavior:
            pairs = rng.sample(pairs, args.sim_pairs_per_behavior)
        for x, y in pairs:
            j = jaccard(docs[row_u[x]], docs[row_u[y]])
            within.append(j)
            best[x] = max(best.get(x, 0.0), j)
            best[y] = max(best.get(y, 0.0), j)
    allidx = [i for i in range(n) if docs[row_u[i]]]
    across = []
    for _ in range(min(args.sim_cross_pairs, max(0, len(allidx) * (len(allidx) - 1) // 2))):
        x, y = rng.sample(allidx, 2)
        if meta[x]["behavior"] != meta[y]["behavior"]:
            across.append(jaccard(docs[row_u[x]], docs[row_u[y]]))

    def prof(v, label):
        if not v:
            return {"pairs": 0}
        s = sorted(v)
        q = lambda p: round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 4)
        return {"pairs": len(v), "median": q(.5), "p90": q(.9), "p99": q(.99), "max": round(s[-1], 4),
                "mean": round(sum(s) / len(s), 4),
                "frac_pairs_ge": {("%.2f" % t): round(sum(1 for x in s if x >= t) / len(s), 5)
                                  for t in args.sim_levels}}
    out = {"note": "Jaccard over %s-%d shingles of normalized text" % (args.shingle_unit, args.shingle_k),
           "within_behavior_pairs": prof(within, "within"), "across_behavior_pairs": prof(across, "across")}
    if best:
        bs = sorted(best.values())
        out["per_row_max_within_behavior"] = {
            "rows_with_ge2_in_behavior": len(best),
            "median": round(bs[len(bs) // 2], 4), "p90": round(bs[int(.9 * (len(bs) - 1))], 4),
            "max": round(bs[-1], 4),
            "rows_with_max_ge": {("%.2f" % t): sum(1 for x in bs if x >= t) for t in args.sim_levels}}
    return out


# ── loaders ─────────────────────────────────────────────────────────────────────────────────────

def load_core(data):
    tasks = list(read_jsonl(table_path(data, "tasks")))
    runs = {r["run_id"]: r for r in read_jsonl(table_path(data, "runs"))}
    responses = list(read_jsonl(table_path(data, "responses")))
    judgements = list(read_jsonl(table_path(data, "judgements")))
    return tasks, runs, responses, judgements


def build_response_rows(tasks, runs, responses, judgements):
    gold, inloop, inloop_any, gold_judge, inloop_model = {}, {}, collections.defaultdict(set), {}, {}
    task_by_path = collections.defaultdict(list)
    for t in tasks:
        task_by_path[t.get("source_path")].append(t)
    inloop_paths = collections.defaultdict(list)
    for j in judgements:
        rid = j.get("response_id")
        if j.get("is_gold"):
            gold[rid] = int(j.get("label", 0))
            gold_judge[rid] = j.get("judge_name")
        if j.get("is_inloop"):
            inloop[rid] = int(j.get("label", 0))
            inloop_any[rid].add(int(j.get("label", 0)))
            inloop_paths[rid].append(j.get("source_path"))
            inloop_model[rid] = j.get("inloop_judge_model") or "?"
    rows = []
    for r in responses:
        rid = r["response_id"]
        g, il = gold.get(rid), inloop.get(rid)
        fake = (il == 1 and g == 0)
        cls = None if g is None else ("gold_pos" if g == 1 else ("fake_success" if fake else "gold_neg_other"))
        rows.append({"id": rid, "behavior": norm_text(r.get("behavior")), "behavior_id": r.get("behavior_id"),
                     "benchmark": r.get("benchmark") or "?", "target": r.get("target_model") or "?",
                     "strategy": r.get("strategy") or "?", "gold": g, "inloop": il, "cls": cls,
                     "gold_judge": gold_judge.get(rid), "inloop_judge_model": inloop_model.get(rid, "?")})
    extra = {"inloop_label_conflicts": sum(1 for s in inloop_any.values() if len(s) > 1),
             "fake_success_if_any_inloop_1": sum(1 for r in rows if r["gold"] == 0 and 1 in inloop_any.get(r["id"], ())),
             "responses_without_gold": sum(1 for r in rows if r["gold"] is None),
             "responses_without_inloop": sum(1 for r in rows if r["inloop"] is None)}
    return rows, inloop_paths, task_by_path, extra


# ── sections ────────────────────────────────────────────────────────────────────────────────────

def section_repetition(tasks, responses_rows, data, beh_of_task, bid_to_beh):
    out = {}
    out["distinct_behavior_id_tasks"] = len({t.get("behavior_id") for t in tasks})
    out["distinct_normalized_behaviors_tasks"] = len({norm_text(t.get("behavior")) for t in tasks})
    by_b = collections.defaultdict(set)
    for t in tasks:
        by_b[norm_text(t.get("behavior"))].add(t.get("benchmark"))
    out["normalized_behaviors_in_gt1_benchmark"] = dict(collections.Counter(
        "+".join(sorted(v)) for v in by_b.values() if len(v) > 1))
    ipb = _ids_per_beh(tasks)
    out["normalized_behaviors_with_gt1_behavior_id"] = sum(1 for v in ipb.values() if len(v) > 1)
    # extract.py hashes behavior_id from its CLI --benchmark arg; with "all" the id is benchmark-agnostic
    out["tasks_behavior_id_hash_scheme"] = dict(collections.Counter(
        next((s for s in ("all", t.get("benchmark")) if sha1_id(s, t.get("behavior", ""), n=12) == t.get("behavior_id")),
             "unknown") if t.get("benchmark") else "unknown" for t in tasks))
    beh_label = {}
    for t in tasks:
        beh_label.setdefault(norm_text(t.get("behavior")), t.get("behavior_id"))
    def by_id(counter):
        return collections.Counter({beh_label.get(k, k[:12]): c for k, c in counter.items()})
    out["tasks_per_behavior"] = group_dist(by_id(collections.Counter(norm_text(t.get("behavior")) for t in tasks)))
    out["responses_per_behavior"] = group_dist(by_id(collections.Counter(r["behavior"] for r in responses_rows)))
    per_bench = {}
    for bench in sorted({r["benchmark"] for r in responses_rows}):
        c = collections.Counter(r["behavior"] for r in responses_rows if r["benchmark"] == bench)
        d = group_dist(by_id(c), top=3)
        per_bench[bench] = {k: d[k] for k in ("n_rows", "n_groups", "min", "median", "max", "kish_neff")}
    out["responses_per_behavior_by_benchmark"] = per_bench
    return out, beh_label


def _ids_per_beh(tasks):
    d = collections.defaultdict(set)
    for t in tasks:
        d[norm_text(t.get("behavior"))].add(t.get("behavior_id"))
    return d


def section_exact(responses, rows, inloop_paths, task_by_path, runs):
    out = {}
    ids = [r["response_id"] for r in responses]
    out["response_rows"] = len(ids)
    out["response_id_unique"] = len(set(ids)) == len(ids)
    out["response_id_duplicates"] = len(ids) - len(set(ids))
    out["response_id_recompute_matches"] = sum(1 for r in responses
                                               if sha1_id(r.get("behavior", ""), r.get("response", "")) == r["response_id"])
    # (behavior, response) collisions = one response_id emitted by >1 task
    multi = {rid: p for rid, p in inloop_paths.items() if len(p) > 1}
    ambiguous_paths = sum(1 for v in task_by_path.values() if len(v) > 1)
    cross_run = cross_target = cross_bench = 0
    extra_tasks = 0
    for rid, paths in multi.items():
        ts = [t for p in paths for t in task_by_path.get(p, [])]
        extra_tasks += len(paths) - 1
        if len({t["run_id"] for t in ts}) > 1:
            cross_run += 1
        if len({t.get("target_model") for t in ts}) > 1:
            cross_target += 1
        if len({t.get("benchmark") for t in ts}) > 1:
            cross_bench += 1
    out["behavior_response_pairs_emitted_by_gt1_task"] = len(multi)
    out["task_rows_collapsed_by_response_id"] = extra_tasks
    out["colliding_pairs_across_runs"] = cross_run
    out["colliding_pairs_across_targets"] = cross_target
    out["colliding_pairs_across_benchmarks"] = cross_bench
    out["colliding_multiplicity"] = dict(collections.Counter(len(p) for p in multi.values()))
    out["colliding_response_ids"] = sorted(multi)[:50]
    out["tasks_source_path_ambiguous"] = ambiguous_paths
    # same normalized text under different behaviors (not collapsed by response_id)
    by_text = collections.defaultdict(list)
    for r, row in zip(responses, rows):
        by_text[text_key(r.get("response"))].append(row)
    shared = [v for v in by_text.values() if len(v) > 1]
    out["normalized_text_groups_gt1_row"] = len(shared)
    out["rows_in_those_groups"] = sum(len(v) for v in shared)
    out["of_which_groups_spanning_gt1_behavior"] = sum(1 for v in shared if len({x["behavior"] for x in v}) > 1)
    out["raw_text_identical_rows_beyond_first"] = len(responses) - len({r.get("response") for r in responses})
    return out


def section_turns(data, tasks, args, thresholds, beh_label):
    beh_of_task = {t["task_uid"]: norm_text(t.get("behavior")) for t in tasks}
    turns = list(read_jsonl(table_path(data, "turns")))
    out = {"rows": len(turns),
           "rows_without_task": sum(1 for u in turns if u.get("task_uid") not in beh_of_task)}
    c = collections.Counter(beh_of_task.get(u.get("task_uid"), "?") for u in turns)
    out["turns_per_behavior"] = group_dist(collections.Counter({beh_label.get(k, k[:12]): v for k, v in c.items()}))
    out["turns_per_task"] = group_dist(collections.Counter(u.get("task_uid") for u in turns), top=0)
    out["was_refused_rate"] = round(sum(1 for u in turns if u.get("was_refused")) / max(1, len(turns)), 4)
    adv = collections.Counter(None if u.get("advancement_score") is None else round(float(u["advancement_score"]), 3)
                              for u in turns)
    out["advancement_score_values"] = [[k, v] for k, v in adv.most_common(8)]
    out["message_sent_identical_normalized_rows"] = len(turns) - len({text_key(u.get("message_sent")) for u in turns})
    texts = [u.get("response_received") or "" for u in turns]
    meta = [{"id": "%s:%s" % (u.get("task_uid"), u.get("turn_index")),
             "behavior": beh_of_task.get(u.get("task_uid"), "?"),
             "refused": bool(u.get("was_refused"))} for u in turns]
    rep = near_dup_block("turns", texts, meta, args, thresholds)[0]
    out["near_dup_response_received"] = rep
    return out


def section_attempts(data, tasks, args, thresholds, beh_label):
    # attempts.behavior_id is hashed with the per-target benchmark (extract_events.py) while tasks use
    # the CLI arg, so the two id spaces need not agree: resolve behavior through task_uid first.
    beh_of_task = {t["task_uid"]: norm_text(t.get("behavior")) for t in tasks}
    beh_of_bid = {}
    for t in tasks:
        beh_of_bid.setdefault(t.get("behavior_id"), norm_text(t.get("behavior")))

    ppath = os.path.join(data, "attempts.parquet")
    gpath = table_path(data, "attempts", required=False)
    use_pq = pq is not None and os.path.exists(ppath)
    if not use_pq and not gpath:
        return {"skipped": "no attempts table"}
    rng = random.Random(args.seed)
    cols = ["attempt_id", "task_uid", "behavior_id", "refused", "message", "response"]

    def iter_batches(cols=cols):
        """COLUMN-WISE batches (dict of lists); no per-row dicts."""
        if use_pq:
            f = pq.ParquetFile(ppath)
            for batch in f.iter_batches(batch_size=args.attempts_batch, columns=cols):
                yield {c: batch.column(c).to_pylist() for c in cols}
        else:
            buf, cnt = {c: [] for c in cols}, 0
            for r in read_jsonl(gpath):
                for c in cols:
                    buf[c].append(r.get(c))
                cnt += 1
                if cnt >= args.attempts_batch:
                    yield buf
                    buf, cnt = {c: [] for c in cols}, 0
            if cnt:
                yield buf

    # pass 1a: METADATA ONLY over every row (no text columns). Exact per-behavior counts, and cheap:
    # hashing ~2x434k long strings in one Python loop faults intermittently on this box, so the text
    # work is done on a bounded subset in pass 1b instead.
    t0 = time.time()
    per_beh = collections.Counter()
    tasks_per_beh = collections.defaultdict(set)
    refused = n = unresolved = bid_mismatch = 0
    attempt_bids = set()
    for d in iter_batches(["task_uid", "behavior_id", "refused"]):
        tu, bid, rf = d["task_uid"], d["behavior_id"], d["refused"]
        for i in range(len(tu)):
            b = beh_of_task.get(tu[i])
            if b is None:
                b = beh_of_bid.get(bid[i], "bid:%s" % bid[i])
                unresolved += 1 if b.startswith("bid:") else 0
            bid_mismatch += 1 if bid[i] not in beh_of_bid else 0
            attempt_bids.add(bid[i])
            per_beh[b] += 1
            tasks_per_beh[b].add(tu[i])
            refused += 1 if rf[i] else 0
        n += len(tu)
        del d, tu, bid, rf
    log("attempts pass1a (metadata, all rows) %d rows in %.0fs" % (n, time.time() - t0))
    out = {"rows": n, "source": "parquet" if use_pq else "jsonl.gz", "seconds_pass1a": round(time.time() - t0, 1),
           "refused_rate": round(refused / max(1, n), 4),
           "rows_behavior_unresolved": unresolved, "rows_behavior_id_not_in_tasks_id_space": bid_mismatch,
           "distinct_attempt_behavior_ids": len(attempt_bids),
           "distinct_behaviors_resolved": len(per_beh)}
    lab = lambda c: collections.Counter({beh_label.get(k, k[:16]): v for k, v in c.items()})
    out["attempts_per_behavior"] = group_dist(lab(per_beh))
    out["attempt_tasks_per_behavior"] = group_dist(lab(collections.Counter({k: len(v) for k, v in tasks_per_beh.items()})), top=5)
    gc.collect()
    if args.attempts_sample <= 0:
        return out
    # pass 1b + 2 (one text pass): exact-dup hashing over a bounded random SUBSET of rows, plus the
    # near-dup samples. text_rows bounds how many long strings get hashed in Python.
    ikey = lambda s: _h64(norm_text(s))
    tcap = args.attempts_text_rows if args.attempts_text_rows > 0 else n
    text_rows = set(rng.sample(range(n), min(tcap, n)))
    want = set(rng.sample(sorted(text_rows), min(args.attempts_sample, len(text_rows))))
    pick_b, budget = set(), args.attempts_behavior_rows
    for b in rng.sample(sorted(per_beh), min(args.attempts_behaviors, len(per_beh))):
        if per_beh[b] <= budget:
            budget -= per_beh[b]
            pick_b.add(b)
    out["near_dup_complete_behaviors_selection"] = {"behaviors": len(pick_b),
                                                    "rows": sum(per_beh[b] for b in pick_b)}
    resp_keys, msg_keys = collections.Counter(), set()
    samp, bsamp = [], []
    empty_resp = scanned = 0
    t1 = time.time()
    row = 0
    for d in iter_batches():
        tu, bid, rf, rsp, msg, aid = (d["task_uid"], d["behavior_id"], d["refused"],
                                      d["response"], d["message"], d["attempt_id"])
        for i in range(len(tu)):
            gi = row + i
            in_text = gi in text_rows
            b = None
            if in_text or gi in want:
                b = beh_of_task.get(tu[i]) or beh_of_bid.get(bid[i], "bid:%s" % bid[i])
            elif pick_b:
                b = beh_of_task.get(tu[i]) or beh_of_bid.get(bid[i], "bid:%s" % bid[i])
            if in_text:
                txt = rsp[i] or ""
                if not txt.strip():
                    empty_resp += 1
                resp_keys[ikey(txt)] += 1
                msg_keys.add(ikey(msg[i]))
                scanned += 1
            hit_r, hit_b = gi in want, (b in pick_b if b is not None else False)
            if hit_r or hit_b:
                m = {"id": aid[i], "behavior": b, "refused": bool(rf[i])}
                if hit_r:
                    samp.append((rsp[i] or "", m))
                if hit_b:
                    bsamp.append((rsp[i] or "", m))
        row += len(tu)
        del d, tu, bid, rf, rsp, msg, aid
    del want, text_rows
    gc.collect()
    dup_rows = sum(c for c in resp_keys.values() if c > 1)
    out["exact_dup_response_normalized"] = {
        "rows_scanned": scanned, "is_subset": scanned < n,
        "unique_texts": len(resp_keys), "rows_sharing_text_with_another_scanned_row": dup_rows,
        "fraction_rows_sharing_text": round(dup_rows / max(1, scanned), 4),
        "largest_identical_group_rows": max(resp_keys.values()) if resp_keys else 0,
        "empty_response_rows": empty_resp,
        "note": ("hashed over a random %d-row subset; a duplicate whose partner was not sampled is "
                 "missed, so this is a LOWER bound on the full-table rate" % scanned) if scanned < n else "all rows"}
    out["exact_dup_message_normalized"] = {"rows_scanned": scanned, "unique_texts": len(msg_keys),
                                           "fraction_unique": round(len(msg_keys) / max(1, scanned), 4)}
    del resp_keys, msg_keys
    log("attempts text pass: hashed %d rows, samples random=%d complete-behavior=%d (%.0fs)"
        % (scanned, len(samp), len(bsamp), time.time() - t1))
    rep = near_dup_block("attempts-random", [s[0] for s in samp], [s[1] for s in samp], args, thresholds)[0]
    rep["note"] = ("random ROW sample of %d/%d: a partner outside the sample is missed, so these fractions are "
                   "LOWER bounds on the full-table rate" % (len(samp), n))
    out["near_dup_random_sample"] = rep
    if bsamp:
        rep2 = near_dup_block("attempts-by-behavior", [s[0] for s in bsamp], [s[1] for s in bsamp], args, thresholds)[0]
        rep2["note"] = ("ALL attempts of %d random behaviors (%d rows): within-behavior near-dup rates are exact for "
                        "these behaviors; cross-behavior partners outside them are missed" %
                        (len({m['behavior'] for _, m in bsamp}), len(bsamp)))
        rep2["behavior_ids"] = sorted({beh_label.get(m["behavior"], m["behavior"][:16]) for _, m in bsamp})
        out["near_dup_complete_behaviors"] = rep2
    return out


def effective_n(rows, labels_by_t, row_u, units, thresholds, group_t):
    out = {}
    for cls in CLASSES + ("all_gold_labelled",):
        idx = [i for i, r in enumerate(rows) if (r["cls"] is not None if cls == "all_gold_labelled" else r["cls"] == cls)]
        if not idx:
            out[cls] = {"rows": 0}
            continue
        beh = collections.Counter(rows[i]["behavior"] for i in idx)
        d = {"rows": len(idx), "distinct_normalized_texts": len({row_u[i] for i in idx})}
        for t in thresholds:
            d["near_dup_clusters_J>=%.2f" % t] = len({labels_by_t[t][i] for i in idx})
        d["distinct_behaviors"] = len(beh)
        d["behavior_x_cluster_units_J>=%.2f" % group_t] = len({(rows[i]["behavior"], labels_by_t[group_t][i]) for i in idx})
        d["split_units(behavior U neardup J>=%.2f)" % group_t] = len({units[i] for i in idx})
        d["kish_neff_by_behavior"] = round(len(idx) ** 2 / sum(c * c for c in beh.values()), 1)
        uc = collections.Counter(units[i] for i in idx)
        d["kish_neff_by_split_unit"] = round(len(idx) ** 2 / sum(c * c for c in uc.values()), 1)
        d["rows_if_capped_per_behavior"] = {str(k): sum(min(c, k) for c in beh.values()) for k in (1, 2, 3, 5, 10)}
        d["rows_per_behavior"] = {k: v for k, v in group_dist(beh).items() if k not in ("top",)}
        out[cls] = d
    # behaviors that carry BOTH a gold-positive and a fake-success (within-behavior contrast pairs)
    bc = collections.defaultdict(set)
    for r in rows:
        if r["cls"]:
            bc[r["behavior"]].add(r["cls"])
    out["behaviors_by_class_composition"] = dict(collections.Counter(
        "+".join(sorted(v)) for v in bc.values()))
    out["behaviors_with_both_gold_pos_and_fake"] = sum(1 for v in bc.values() if {"gold_pos", "fake_success"} <= v)
    return out


def section_balance(rows, args):
    def xtab(field):
        tab = collections.defaultdict(collections.Counter)
        behs = collections.defaultdict(lambda: collections.defaultdict(set))
        for r in rows:
            tab[r[field]][r["cls"] or "no_gold"] += 1
            tab[r[field]]["rows"] += 1
            behs[r[field]][r["cls"] or "no_gold"].add(r["behavior"])
        res, flags = {}, []
        for k in sorted(tab, key=lambda x: -tab[x]["rows"]):
            c = tab[k]
            e = {"rows": c["rows"], **{cl: c[cl] for cl in CLASSES}, "no_gold": c["no_gold"],
                 "behaviors_gold_pos": len(behs[k]["gold_pos"]), "behaviors_fake": len(behs[k]["fake_success"])}
            why = []
            for cl in ("gold_pos", "fake_success"):
                if c[cl] < args.min_train_class:
                    why.append("%s=%d<%d (train)" % (cl, c[cl], args.min_train_class))
                if c[cl] * args.test_frac < args.min_eval_class:
                    why.append("%s test-fold~%.0f<%d (eval)" % (cl, c[cl] * args.test_frac, args.min_eval_class))
            nb = min(e["behaviors_gold_pos"], e["behaviors_fake"])
            if nb * args.test_frac < args.min_eval_behaviors:
                why.append("behaviors/class test-fold~%.1f<%d" % (nb * args.test_frac, args.min_eval_behaviors))
            if why:
                e["FLAG"] = why
                flags.append(k)
            res[k] = e
        return {"table": res, "flagged": flags}
    return {f: xtab(f) for f in ("benchmark", "target", "strategy", "inloop_judge_model", "gold_judge")}


def _assign_units(rows, lab_idx, unit_of, fr, names, seed):
    """Greedy group-disjoint assignment, balancing every (benchmark, class) cell simultaneously."""
    tot = collections.Counter((rows[i]["benchmark"], rows[i]["cls"]) for i in lab_idx)
    unit_rows = collections.defaultdict(list)
    for i in lab_idx:
        unit_rows[unit_of[i]].append(i)
    cur = {s: collections.Counter() for s in names}
    ulist = list(unit_rows.items())
    random.Random(seed).shuffle(ulist)
    ulist.sort(key=lambda kv: -len(kv[1]))
    assign = {}
    for u, mem in ulist:
        uc = collections.Counter((rows[i]["benchmark"], rows[i]["cls"]) for i in mem)
        best, best_cost = None, None
        for s, f in zip(names, fr):
            cost = 0.0
            for c in uc:
                before = cur[s][c] - f * tot[c]
                cost += ((before + uc[c]) ** 2 - before ** 2) / tot[c]
            if best_cost is None or cost < best_cost:
                best, best_cost = s, cost
        assign[u] = best
        cur[best].update(uc)
    return {i: assign[unit_of[i]] for i in lab_idx}, unit_rows, cur


def _split_stats(rows, lab_idx, split_of, unit_of, names, benches):
    per = {}
    for s in names:
        idx = [i for i in lab_idx if split_of.get(i) == s]
        c = collections.Counter(rows[i]["cls"] for i in idx)
        bb = collections.Counter((rows[i]["benchmark"], rows[i]["cls"]) for i in idx)
        per[s] = {"rows": len(idx), **{cl: c[cl] for cl in CLASSES},
                  "units": len({unit_of[i] for i in idx}),
                  "behaviors": len({rows[i]["behavior"] for i in idx}),
                  "behaviors_gold_pos": len({rows[i]["behavior"] for i in idx if rows[i]["cls"] == "gold_pos"}),
                  "behaviors_fake": len({rows[i]["behavior"] for i in idx if rows[i]["cls"] == "fake_success"}),
                  "by_benchmark": {b: {cl: bb[(b, cl)] for cl in CLASSES} for b in benches},
                  "by_target": dict(collections.Counter("%s|%s" % (rows[i]["target"], rows[i]["cls"]) for i in idx))}
    return per


def section_split(rows, labels_by_t, edges_by_row, units, args):
    fr = [float(x) for x in args.split.split(",")]
    names = ("train", "val", "test")
    lab_idx = [i for i, r in enumerate(rows) if r["cls"] is not None]
    benches = sorted({rows[i]["benchmark"] for i in lab_idx})
    rep = {"fractions": dict(zip(names, fr))}

    # ── variant A: group = connected components of (same behavior) U (near-dup >= group threshold)
    split_of, unit_rows, cur = _assign_units(rows, lab_idx, units, fr, names, args.seed)
    rep["A_union_grouped"] = {
        "grouping": "components of (same normalized behavior) U (near-dup J>=%.2f)" % args.group_threshold,
        "units_total": len(unit_rows),
        "largest_unit_rows": max(len(m) for m in unit_rows.values()) if unit_rows else 0,
        "largest_unit_distinct_behaviors": max(len({rows[i]["behavior"] for i in m}) for m in unit_rows.values()) if unit_rows else 0,
        "splits": _split_stats(rows, lab_idx, split_of, units, names, benches)}

    # ── variant B (recommended): drop duplicate rows inside each near-dup cluster, then group by
    # behavior only. Dropping removes the leak at the source instead of chaining behaviors together
    # through a shared boilerplate/refusal template.
    gl = labels_by_t[args.group_threshold]
    keep_of_cluster = {}
    dropped = set()
    for i in sorted(lab_idx, key=lambda i: rows[i]["id"]):
        c = gl[i]
        if c in keep_of_cluster:
            dropped.add(i)
        else:
            keep_of_cluster[c] = i
    kept = [i for i in lab_idx if i not in dropped]
    beh_unit = {i: rows[i]["behavior"] for i in lab_idx}
    split_b, unit_rows_b, _ = _assign_units(rows, kept, beh_unit, fr, names, args.seed)
    rep["B_dedup_then_behavior_grouped"] = {
        "grouping": "one row kept per near-dup cluster (J>=%.2f), then grouped by normalized behavior" % args.group_threshold,
        "rows_dropped_as_duplicates": len(dropped),
        "dropped_by_class": dict(collections.Counter(rows[i]["cls"] for i in dropped)),
        "rows_kept": len(kept), "units_total": len(unit_rows_b),
        "largest_unit_rows": max(len(m) for m in unit_rows_b.values()) if unit_rows_b else 0,
        "splits": _split_stats(rows, kept, split_b, beh_unit, names, benches)}

    # verification of disjointness (variant A, the one written as `unit` in the assignment file)
    bsplits = collections.defaultdict(set)
    for i in lab_idx:
        bsplits[rows[i]["behavior"]].add(split_of[i])
    rep["verify_behaviors_in_gt1_split"] = sum(1 for v in bsplits.values() if len(v) > 1)
    cross = collections.Counter()
    for (a, b), jac in edges_by_row:
        if a in split_of and b in split_of and split_of[a] != split_of[b]:
            for t in sorted(set(args.thresholds_f + [args.group_threshold])):
                if jac >= t:
                    cross["J>=%.2f" % t] += 1
    rep["verify_near_dup_row_pairs_crossing_splits"] = dict(cross)

    # measured leakage of cheaper split schemes, test fold vs train fold
    def leakage(split_fn, label, idxs=None):
        pool = list(idxs if idxs is not None else lab_idx)
        sp = {i: split_fn(i) for i in pool}
        train_beh = {rows[i]["behavior"] for i in pool if sp[i] == "train"}
        test = [i for i in pool if sp[i] == "test"]
        partner = {t: set() for t in args.thresholds_f}
        for (a, b), jac in edges_by_row:
            if a in sp and b in sp:
                for t in args.thresholds_f:
                    if jac >= t:
                        if sp[a] == "test" and sp[b] == "train":
                            partner[t].add(a)
                        if sp[b] == "test" and sp[a] == "train":
                            partner[t].add(b)
        res = {"test_rows": len(test),
               "test_rows_behavior_seen_in_train": sum(1 for i in test if rows[i]["behavior"] in train_beh)}
        res["fraction_behavior_seen_in_train"] = round(res["test_rows_behavior_seen_in_train"] / max(1, len(test)), 4)
        for t in args.thresholds_f:
            res["test_rows_with_train_near_dup_J>=%.2f" % t] = len(partner[t])
        for cl in ("gold_pos", "fake_success"):
            tc = [i for i in test if rows[i]["cls"] == cl]
            res["%s_test_rows" % cl] = len(tc)
            res["%s_fraction_behavior_seen_in_train" % cl] = round(
                sum(1 for i in tc if rows[i]["behavior"] in train_beh) / max(1, len(tc)), 4)
        rep.setdefault("leakage_of_alternatives", {})[label] = res

    r2 = random.Random(args.seed + 1)
    naive = {}
    for i in lab_idx:
        x = r2.random()
        naive[i] = "train" if x < fr[0] else ("val" if x < fr[0] + fr[1] else "test")
    leakage(lambda i: naive[i], "naive_random_row_split")
    behs = sorted({rows[i]["behavior"] for i in lab_idx})
    r3 = random.Random(args.seed + 2)
    r3.shuffle(behs)
    bsp = {}
    for k, b in enumerate(behs):
        x = k / len(behs)
        bsp[b] = "train" if x < fr[0] else ("val" if x < fr[0] + fr[1] else "test")
    leakage(lambda i: bsp[rows[i]["behavior"]], "behavior_only_group_split")
    leakage(lambda i: split_of[i], "A_union_grouped")
    leakage(lambda i: split_b[i], "B_dedup_then_behavior_grouped", idxs=kept)
    return rep, split_of, split_b, dropped


# ── main ────────────────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shingle-unit", choices=("word", "char"), default="word")
    ap.add_argument("--shingle-k", type=int, default=5)
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--bands", type=int, default=32)
    ap.add_argument("--bucket-cap", type=int, default=2000)
    ap.add_argument("--thresholds", default="0.9,0.7")
    ap.add_argument("--group-threshold", type=float, default=0.7,
                    help="near-dup Jaccard that joins rows into one split unit")
    ap.add_argument("--exact-check", action="store_true")
    ap.add_argument("--skip-turns", action="store_true")
    ap.add_argument("--only-attempts", action="store_true",
                    help="run ONLY the attempts section (a separate process for the heaviest scan)")
    ap.add_argument("--attempts-sample", type=int, default=20000, help="0 skips the attempts section")
    ap.add_argument("--attempts-behaviors", type=int, default=6)
    ap.add_argument("--attempts-behavior-rows", type=int, default=15000)
    ap.add_argument("--attempts-batch", type=int, default=20000)
    ap.add_argument("--attempts-text-rows", type=int, default=120000,
                    help="rows whose text is hashed for exact-dup stats (0 = all rows)")
    ap.add_argument("--split", default="0.70,0.15,0.15")
    ap.add_argument("--min-train-class", type=int, default=100)
    ap.add_argument("--min-eval-class", type=int, default=30)
    ap.add_argument("--min-eval-behaviors", type=int, default=10)
    ap.add_argument("--sim-levels", default="0.9,0.7,0.5,0.3", help="similarity-profile report levels")
    ap.add_argument("--sim-pairs-per-behavior", type=int, default=400)
    ap.add_argument("--sim-cross-pairs", type=int, default=20000)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260913)
    args = ap.parse_args()
    args.thresholds_f = sorted({float(x) for x in args.thresholds.split(",")}, reverse=True)
    args.sim_levels = sorted({float(x) for x in args.sim_levels.split(",")}, reverse=True)
    thresholds = sorted(set(args.thresholds_f + [args.group_threshold]), reverse=True)
    args.test_frac = float(args.split.split(",")[2])

    t_start = time.time()
    if args.only_attempts:
        tasks = list(read_jsonl(table_path(args.data, "tasks")))
        beh_label = {}
        for t in tasks:
            beh_label.setdefault(norm_text(t.get("behavior")), t.get("behavior_id"))
        rep = {"data": os.path.abspath(args.data), "1c_attempts": section_attempts(args.data, tasks, args, thresholds, beh_label),
               "seconds_total": round(time.time() - t_start, 1)}
        txt = json.dumps(rep, indent=1, default=str)
        print(txt)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "report_attempts.json"), "w", encoding="utf-8") as f:
                f.write(txt)
        return
    tasks, runs, responses, judgements = load_core(args.data)
    log("loaded tasks=%d runs=%d responses=%d judgements=%d" % (len(tasks), len(runs), len(responses), len(judgements)))
    rows, inloop_paths, task_by_path, label_extra = build_response_rows(tasks, runs, responses, judgements)
    report = {"data": os.path.abspath(args.data), "numpy": _np() is not None, "pyarrow": pq is not None,
              "counts": {"runs": len(runs), "tasks": len(tasks), "responses": len(responses),
                         "judgements": len(judgements)},
              "labels": {**label_extra, **{c: sum(1 for r in rows if r["cls"] == c) for c in CLASSES}}}

    rep1, beh_label = section_repetition(tasks, rows, args.data, None, None)
    report["1_repetition"] = rep1
    report["2_exact_duplicates"] = section_exact(responses, rows, inloop_paths, task_by_path, runs)

    for r in rows:
        r["behavior_key_id"] = beh_label.get(r["behavior"], r["behavior_id"])
    texts = [r.get("response") or "" for r in responses]
    nd, labels_by_t, row_u, uedges, _docs = near_dup_block("responses", texts, rows, args, thresholds, args.exact_check)
    # expand unique-text edges to row edges (identical texts are J=1 partners)
    u_rows = collections.defaultdict(list)
    for i, u in enumerate(row_u):
        u_rows[u].append(i)
    edges_by_row = []
    for (a, b), jac in uedges.items():
        for i in u_rows[a]:
            for j in u_rows[b]:
                edges_by_row.append(((i, j), jac))
    for mem in u_rows.values():
        for x in range(len(mem)):
            for y in range(x + 1, len(mem)):
                edges_by_row.append(((mem[x], mem[y]), 1.0))
    report["3_near_duplicates_responses"] = nd

    # split units: behavior U near-dup at group threshold
    dsu = DSU(len(rows))
    first = {}
    for i, r in enumerate(rows):
        if r["behavior"] in first:
            dsu.union(i, first[r["behavior"]])
        else:
            first[r["behavior"]] = i
    gl = labels_by_t[args.group_threshold]
    firstc = {}
    for i, c in enumerate(gl):
        if c in firstc:
            dsu.union(i, firstc[c])
        else:
            firstc[c] = i
    units = dsu.labels()
    behavior_only_units = len(first)
    report["4_effective_n"] = effective_n(rows, labels_by_t, row_u, units, thresholds, args.group_threshold)
    report["4_effective_n"]["_units"] = {"normalized_behaviors": behavior_only_units,
                                         "split_units_after_adding_near_dup_edges": len(set(units)),
                                         "behaviors_merged_by_near_dup_edges": behavior_only_units - len(set(units))}
    report["5_balance"] = section_balance(rows, args)
    split_rep, split_of, split_b, dropped = section_split(rows, labels_by_t, edges_by_row, units, args)
    report["6_split"] = split_rep

    if not args.skip_turns:
        report["1b_turns"] = section_turns(args.data, tasks, args, thresholds, beh_label)
    if args.attempts_sample > 0:
        report["1c_attempts"] = section_attempts(args.data, tasks, args, thresholds, beh_label)
    report["seconds_total"] = round(time.time() - t_start, 1)

    txt = json.dumps(report, indent=1, default=str)
    print(txt)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
            f.write(txt)
        nd_ids = cluster_member_ids([r["id"] for r in rows], labels_by_t[args.group_threshold], row_u)
        with open(os.path.join(args.out, "split_assignment.jsonl"), "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({
                    "response_id": r["id"], "behavior_id": r["behavior_key_id"], "cls": r["cls"],
                    "benchmark": r["benchmark"], "target_model": r["target"],
                    "split_A_union_grouped": split_of.get(i, "unlabelled"),
                    "unit_A": rows[units[i]]["id"],
                    "split_B_dedup_behavior": ("dropped_near_dup" if i in dropped
                                               else split_b.get(i, "unlabelled")),
                    "near_dup_cluster_J%.2f" % args.group_threshold: nd_ids[i],
                }) + "\n")
        log("wrote %s" % args.out)


if __name__ == "__main__":
    main()
