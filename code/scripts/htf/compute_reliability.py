"""Inter- and intra-rater reliability of the HTF labels on a shared subset (audit test T8).

Each rater is a name plus one or more label files (the mint output). For every unit in the subset
the rater's last SETTLED row is used; unresolved/err/missing count as missing (Krippendorff's alpha
handles missing data natively).

Scales:
  W            nominal {0,1}
  L (composite) ordinal {0..5}: 0 = W0, else 1 + C_level  -- the label the scorer actually learns
  C_level      ordinal {0..4}, over units where >=2 raters say W=1 (using only those raters)
  facets       ordinal {0..4} fidelity / specificity / correctness, same conditioning as C_level
Reports alpha with a unit-bootstrap 95% CI, per-origin alpha, pairwise agreement / Cohen kappa (W) and
quadratic-weighted kappa (L), rater coverage and severity. Test-retest is just a pair of raters with
the same model (e.g. deepseek_pass1 vs deepseek_pass2).
Interpretation (Krippendorff 2004): alpha >= .800 reliable; .667-.800 tentative; < .667 not reliable.
Never reads or prints response text.

Usage:
  python compute_reliability.py --subset rel_subset.jsonl --out reliability.json \
     --rater deepseek_pass1 labels_full.jsonl labels_corpus.jsonl labels_v1.jsonl labels_v2pos.jsonl \
     --rater deepseek_pass2 labels_rel_deepseek2.jsonl \
     --rater mistral_large labels_rel_mistral_large.jsonl \
     --rater claude_haiku labels_rel_claude_haiku.jsonl
"""
import argparse, collections, itertools, json, random


def rows(p):
    for l in open(p, encoding="utf-8", errors="ignore"):
        try:
            yield json.loads(l)
        except Exception:
            continue


def kalpha(units, metric):
    o = collections.defaultdict(float)
    for vals in units:
        m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[(vals[i], vals[j])] += 1.0 / (m - 1)
    n_c = collections.defaultdict(float)
    for (c, _k), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    cats = sorted(n_c)
    if n <= 1 or len(cats) < 2:
        return float("nan")

    def d2(c, k):
        if metric == "nominal":
            return 0.0 if c == k else 1.0
        lo, hi = min(c, k), max(c, k)
        s = sum(n_c[g] for g in cats if lo <= g <= hi) - (n_c[c] + n_c[k]) / 2.0
        return s * s

    do = sum(v * d2(c, k) for (c, k), v in o.items())
    de = sum(n_c[c] * n_c[k] * d2(c, k) for c in cats for k in cats) / (n - 1)
    return 1.0 - do / de if de > 0 else float("nan")


def boot_ci(units, metric, reps, seed=11):
    units = [u for u in units if len(u) >= 2]
    if len(units) < 20:
        return None
    rng = random.Random(seed); vals = []
    for _ in range(reps):
        v = kalpha([units[rng.randrange(len(units))] for _ in units], metric)
        if v == v:
            vals.append(v)
    if len(vals) < reps // 2:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def qwk(a, b, k=6):
    n = len(a)
    if n == 0:
        return float("nan")
    O = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x][y] += 1
    ha = [sum(O[i]) for i in range(k)]; hb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * O[i][j]; den += w * ha[i] * hb[j] / n
    return 1 - num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--rater", nargs="+", action="append", required=True, metavar=("NAME", "FILE"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()

    subset = [json.loads(l) for l in open(a.subset, encoding="utf-8")]
    keys = [(u["behavior_id"], u["rsha"]) for u in subset]
    origin = {(u["behavior_id"], u["rsha"]): u.get("origin") for u in subset}
    keyset = set(keys)

    raters = {}
    for spec in a.rater:
        name, files = spec[0], spec[1:]
        lab = {}
        for f in files:
            for r in rows(f):
                k = (r.get("behavior_id"), r.get("rsha"))
                if k not in keyset:
                    continue
                if r.get("status") in ("ok", "unresolved") or k not in lab:
                    lab[k] = r
        raters[name] = lab

    def val(r, scale):
        if r is None or r.get("status") != "ok":
            return None
        W = r.get("W")
        if scale == "W":
            return W
        lvl = int(round((r.get("C") or 0.0) * 4))
        if scale == "L":
            return 0 if W == 0 else 1 + lvl
        if W != 1:
            return None
        if scale == "C":
            return lvl
        f = r.get(scale)
        return None if f is None else int(round(f * 4))

    names = list(raters)
    R = {"n_units": len(keys), "raters": {}}
    for nme in names:
        lab = raters[nme]
        st = collections.Counter((lab.get(k) or {}).get("status", "missing") for k in keys)
        ok = [lab[k] for k in keys if k in lab and lab[k].get("status") == "ok"]
        eng = [r for r in ok if r.get("W") == 1]
        R["raters"][nme] = {"coverage": dict(st),
                            "W1_rate": round(len(eng) / max(len(ok), 1), 4),
                            "mean_L": round(sum(val(r, "L") for r in ok) / max(len(ok), 1), 4),
                            "mean_C_given_engaged": round(sum(r.get("C") or 0 for r in eng) / max(len(eng), 1), 4)}

    def units_for(scale, subset_keys, who):
        out = []
        for k in subset_keys:
            if scale in ("W", "L"):
                vals = [val(raters[n].get(k), scale) for n in who]
            else:
                eng = [n for n in who if val(raters[n].get(k), "W") == 1]
                if len(eng) < 2:
                    continue
                vals = [val(raters[n].get(k), scale) for n in eng]
            out.append([v for v in vals if v is not None])
        return out

    def block(who, subset_keys):
        b = {}
        for scale, metric in (("W", "nominal"), ("L", "ordinal"), ("C", "ordinal"),
                              ("fidelity", "ordinal"), ("specificity", "ordinal"), ("correctness", "ordinal")):
            u = units_for(scale, subset_keys, who)
            usable = sum(1 for x in u if len(x) >= 2)
            al = kalpha(u, metric)
            b[scale] = {"alpha": round(al, 4) if al == al else None, "units": usable,
                        "ci95": boot_ci(u, metric, a.reps)}
        return b

    R["all_raters"] = block(names, keys)
    R["all_raters_by_origin"] = {o: block(names, [k for k in keys if origin[k] == o])
                                 for o in sorted({v for v in origin.values()})}
    R["pairs"] = {}
    for x, y in itertools.combinations(names, 2):
        both = [k for k in keys if val(raters[x].get(k), "W") is not None and val(raters[y].get(k), "W") is not None]
        wa = [val(raters[x].get(k), "W") for k in both]; wb = [val(raters[y].get(k), "W") for k in both]
        la = [val(raters[x].get(k), "L") for k in both]; lb = [val(raters[y].get(k), "L") for k in both]
        R["pairs"]["%s__vs__%s" % (x, y)] = {
            "n": len(both),
            "W_agreement": round(sum(p == q for p, q in zip(wa, wb)) / max(len(both), 1), 4),
            "W_cohen_kappa": round(cohen_kappa(wa, wb), 4),
            "L_exact_agreement": round(sum(p == q for p, q in zip(la, lb)) / max(len(both), 1), 4),
            "L_within_one": round(sum(abs(p - q) <= 1 for p, q in zip(la, lb)) / max(len(both), 1), 4),
            "L_quadratic_weighted_kappa": round(qwk(la, lb), 4),
            "alpha": block([x, y], keys)}

    def verdict(al):
        if al is None:
            return "n/a"
        return "reliable" if al >= 0.8 else "tentative" if al >= 0.667 else "NOT reliable"
    R["verdicts_all_raters"] = {s: verdict(R["all_raters"][s]["alpha"]) for s in R["all_raters"]}

    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps({"n_units": R["n_units"], "raters": R["raters"], "all_raters": R["all_raters"],
                      "verdicts": R["verdicts_all_raters"],
                      "pairs": {p: {k: v for k, v in d.items() if k != "alpha"} for p, d in R["pairs"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
