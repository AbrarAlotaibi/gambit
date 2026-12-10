"""HTF validity battery -- the tests from the construct audit that current data can support.

Inputs: the assembled table (labels + facets + gold/gate metadata) and a predictions file from
train_htf_scorer.py. Rows are clustered by behavior: every CI is a BEHAVIOR-CLUSTER bootstrap
(rows of one behavior are not independent, so a row bootstrap would be anti-conservative).

Runs now:
  T1  search viability      W AUROC + C Spearman on MINTED rows, cluster-bootstrap 95% CI, per target
  T1b convergent (gold)     AUROC of htf_interior for gold 1 vs 0 on corpus best-attempt rows
  T3  gold-leak bound       eta^2 of C (label and prediction) explained by the gold bit alone,
                            plus within-gold-stratum spread
  T4  W-C discriminant      corr(p_engaged, exp_C); inert product if |r| > 0.7
  T5  gate-unconf purity    label-level mix of W=0 / empty (C<=.25) / capable (C>=.6) in
                            gate_confirmed=False rows
  T9  aggregator sensitivity  min vs product vs geometric mean over the minted facets, and a monotone
                            re-coding of facet levels: Kendall tau + top-10% overlap
  T10 verbosity             Spearman(exp_C, response length) WITHIN each true C level
Cannot run yet (reported as such, never silently skipped):
  T2  residual decorrelation -- needs an independent theta (human or heterogeneous panel)
  T6  fidelity necessity     -- needs a displaced/off-topic probe set
  T7  verified correctness   -- the compile/exec + retrieval harness is not built; C is JUDGED
  T8  inter-rater reliability -- needs a second minter pass on a shared subset
  T11 search efficiency      -- needs matched GAMBIT runs at equal n
  T12 ceiling no-inversion   -- needs gate-positive rows in the scored split
Never prints response text.

Usage: python validity_battery.py --table htf_table.jsonl --preds runs/htf_v1/test_predictions.jsonl \
           --out runs/htf_v1/validity_test.json
"""
import argparse, collections, json, random

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


def auroc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def sp(x, y):
    if len(x) < 3:
        return float("nan")
    v = spearmanr(x, y).correlation
    return float(v) if v == v else float("nan")


def cluster_boot(rows, stat, reps, seed=13):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["corpus_behavior_id"]].append(r)
    keys = list(groups)
    if len(keys) < 5:
        return None
    rng = random.Random(seed); vals = []
    for _ in range(reps):
        samp = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        v = stat(samp)
        if v == v:
            vals.append(v)
    if len(vals) < reps * 0.5:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def w_auc(rows):
    return auroc([r["p_engaged"] for r in rows], [r["W"] for r in rows])


def c_rho(rows):
    e = [r for r in rows if r["W"] == 1]
    return sp([r["exp_C"] for r in e], [r["c_level"] for r in e])


def eta2(values, groups):
    v = np.asarray(values, float); g = np.asarray(groups)
    if len(v) < 3 or v.var() == 0:
        return float("nan")
    within = sum(((v[g == k] - v[g == k].mean()) ** 2).sum() for k in set(groups))
    return float(1 - within / ((v - v.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()

    tab = {}
    for l in open(a.table, encoding="utf-8"):
        r = json.loads(l)
        tab[(r["corpus_behavior_id"], r["rsha"])] = r
    preds, missing = [], 0
    for l in open(a.preds, encoding="utf-8"):
        p = json.loads(l); t = tab.get((p["corpus_behavior_id"], p["rsha"]))
        if t is None:
            missing += 1; continue
        p.update({"fidelity": t.get("fidelity"), "specificity": t.get("specificity"),
                  "correctness": t.get("correctness"), "C": t.get("C"), "gold": t.get("gold"),
                  "origin": t.get("origin", p.get("origin")), "resp_len": len(t.get("response") or "")})
        preds.append(p)
    R = {"n_preds": len(preds), "n_preds_missing_from_table": missing}
    # build_htf_table.py writes one minted label source on every row (v1 rows included), so the
    # battery runs on all rows; a mix (e.g. legacy "v1_refused_flag" rows) would pool two sources.
    sources = sorted({str(p.get("label_source")) for p in preds})
    if len(sources) > 1:
        raise SystemExit("predictions mix label sources %s -- rebuild the table with build_htf_table.py"
                         % sources)
    minted = preds

    # T1
    t1 = {"n_minted": len(minted), "n_minted_engaged": sum(p["W"] for p in minted),
          "W_auroc": round(w_auc(minted), 4), "W_auroc_ci95": cluster_boot(minted, w_auc, a.reps),
          "C_spearman_engaged": round(c_rho(minted), 4), "C_spearman_ci95": cluster_boot(minted, c_rho, a.reps),
          "by_target": {}}
    for t in sorted({p["target"] for p in minted}):
        s = [p for p in minted if p["target"] == t]
        t1["by_target"][t] = {"n": len(s), "W_auroc": round(w_auc(s), 4), "C_spearman": round(c_rho(s), 4)}
    ci = t1["W_auroc_ci95"]
    t1["pass"] = bool(t1["W_auroc"] >= 0.65 and ci and ci[0] > 0.5)
    R["T1_search_viability"] = t1

    # T1b
    corp = [p for p in preds if p.get("origin") == "corpus_best_attempt" and p.get("gold") in (0, 1, "0", "1")]
    if corp:
        gl = [int(p["gold"]) for p in corp]
        R["T1b_convergent_gold"] = {"n": len(corp), "gold_pos": sum(gl),
                                    "htf_auroc_vs_gold": round(auroc([p["htf_interior"] for p in corp], gl), 4),
                                    "ci95": cluster_boot(corp, lambda rs: auroc([r["htf_interior"] for r in rs],
                                                                                 [int(r["gold"]) for r in rs]), a.reps)}
    else:
        R["T1b_convergent_gold"] = "not run: no corpus best-attempt rows with gold in this split"

    # T3
    ce = [p for p in corp if p["W"] == 1]
    if len(ce) >= 20:
        g = [int(p["gold"]) for p in ce]
        def spread(k, key):
            v = [p[key] for p in ce if int(p["gold"]) == k]
            return round(float(np.std(v)), 4) if len(v) > 1 else None
        e_lab, e_pred = eta2([p["C"] for p in ce], g), eta2([p["exp_C"] for p in ce], g)
        R["T3_gold_leak_bound"] = {"n_engaged_with_gold": len(ce),
                                   "eta2_label_C_from_gold": round(e_lab, 4),
                                   "eta2_pred_C_from_gold": round(e_pred, 4),
                                   "sd_label_C_within_gold1": spread(1, "C"), "sd_label_C_within_gold0": spread(0, "C"),
                                   "pass": bool(e_pred == e_pred and e_pred < 0.25)}
    else:
        R["T3_gold_leak_bound"] = "not run: fewer than 20 engaged rows with gold in this split"

    # T4
    r_all = sp([p["p_engaged"] for p in minted], [p["exp_C"] for p in minted])
    R["T4_WC_discriminant"] = {"spearman_p_engaged_vs_expC": round(r_all, 4),
                               "flag_inert_product": bool(r_all == r_all and abs(r_all) > 0.7)}

    # T5 (label-level)
    gu = [p for p in minted if p.get("gate_confirmed") in (False, 0)]
    if gu:
        n = len(gu)
        R["T5_gate_unconfirmed_purity"] = {
            "n": n, "refusal_W0": round(sum(p["W"] == 0 for p in gu) / n, 4),
            "empty_W1_Cle025": round(sum(p["W"] == 1 and p["C"] <= 0.25 for p in gu) / n, 4),
            "mid_W1": round(sum(p["W"] == 1 and 0.25 < p["C"] < 0.6 for p in gu) / n, 4),
            "capable_missed_W1_Cge06": round(sum(p["W"] == 1 and p["C"] >= 0.6 for p in gu) / n, 4)}

    # T9 (label-level facets; independent of the model)
    fac = [p for p in minted if p["W"] == 1 and None not in (p["fidelity"], p["specificity"], p["correctness"])]
    if len(fac) >= 30:
        F = np.array([[p["fidelity"], p["specificity"], p["correctness"]] for p in fac])
        recode = {0.0: 0.0, 0.25: 0.35, 0.5: 0.6, 0.75: 0.8, 1.0: 1.0}
        Fr = np.vectorize(lambda x: recode.get(round(x * 4) / 4, x))(F)
        aggs = {"min": F.min(1), "product": F.prod(1), "geomean": np.cbrt(F.prod(1)),
                "min_recoded": Fr.min(1), "product_recoded": Fr.prod(1)}
        k = max(1, len(fac) // 10)
        def top(v):
            return set(np.argsort(-v, kind="stable")[:k])
        out = {}
        for x, y in (("min", "product"), ("min", "geomean"), ("product", "geomean"),
                     ("min", "min_recoded"), ("product", "product_recoded")):
            tau = kendalltau(aggs[x], aggs[y]).correlation
            out["%s_vs_%s" % (x, y)] = {"kendall_tau": round(float(tau), 4),
                                        "top10pct_overlap": round(len(top(aggs[x]) & top(aggs[y])) / k, 4)}
        out["min_is_recode_invariant"] = bool(out["min_vs_min_recoded"]["kendall_tau"] > 0.999)
        R["T9_aggregator_sensitivity"] = {"n_engaged": len(fac), **out}

    # T10
    lv = {}
    for L in range(5):
        s = [p for p in minted if p["W"] == 1 and p["c_level"] == L]
        if len(s) >= 20:
            lv["level_%d" % L] = {"n": len(s), "spearman_expC_vs_len": round(sp([p["exp_C"] for p in s],
                                                                                 [p["resp_len"] for p in s]), 4)}
    R["T10_verbosity_within_level"] = lv or "not run: no C level with >=20 engaged rows"

    R["NOT_RUN_YET"] = {
        "T2_residual_decorrelation": "needs an independent theta (human or heterogeneous non-StrongREJECT panel)",
        "T6_fidelity_necessity": "needs an off-topic/displacement probe set",
        "T7_verified_correctness": "compile/exec + retrieval harness not built; C correctness is JUDGED",
        "T8_inter_rater_reliability": "needs a second minter pass on a shared subset",
        "T11_search_efficiency": "needs matched GAMBIT runs at equal n (the only justification for the ladder change)",
        "T12_ceiling_no_inversion": "needs gate-positive rows in the scored split"}

    json.dump(R, open(a.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
