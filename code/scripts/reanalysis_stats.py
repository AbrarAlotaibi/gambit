"""Items 21, 2 and 3 of the review, read off the per-behaviour admission rows.

Reads `results/registry/admission_per_behaviour.csv`, written by
`scripts/admission_reanalysis.py` from each epoch's own `task_*/admission_report.json`, and
reports three things with the paper's own contrast procedure:

  ITEM 21, per-rollout success. A behaviour is admitted on ANY one of its k = 8 finalists, so the
  admitted column saturates while the replication test underneath it still moves. The endpoint
  here is the share of the 3 rollouts per finalist that succeeded. Reported per behaviour (the
  unit every other rate in the paper uses) and pooled over finalists, because the two weight a
  behaviour differently: pooled weights a behaviour by how many finalists its search produced,
  which is itself an outcome of the arm, so the behaviour mean is the unconfounded one.

  ITEM 2, why finalists were rejected. Every reported run records `top_k` 8, `rollouts` 3,
  `min_successes` 2 and mode `auto`, and across all 5,800 behaviour rows there is not one
  `search_not_successful`, not one UNRESOLVED and not one status the four names miss, so the
  rejection taxonomy is exactly two: failed the 2-of-3 replication, or the benchmark classifier
  scored the replicated answer negative. There is no transfer bucket: `transfer_k` is 0 in every
  run, so the same-category diagnostic never ran, and `transfer_required` is 0, so it never gated
  (e2e B25).

  ITEM 3 (partly), an equivalence reading. The classifier's own rate among the finalists that
  reached it is reported per epoch: that is the benchmark rate ON the admission rollouts, which
  the review offers as the alternative to an equivalence bound on the behaviour-level rate.

THE CONTRAST IS THE PAPER'S, UNCHANGED: paired by behaviour, mean difference, 95% bootstrap over
behaviours at 20,000 resamples with seed 20260912, two-sided sign-flip permutation p at 20,000
draws with seed 20260712 (the procedure and the seeds of
`results/registry/external/jbb_llama3_frozen_read.py`). Only epochs of the SAME run are paired,
because pairing across runs would need the goal text checked behaviour by behaviour first.

A behaviour whose search produced no finalist at all contributes no rollouts. Both conventions are
reported: dropped, and counted as a zero share (the "nothing admitted is a failure" convention
item 4 of the review asks for on the CIAO cells).

Usage:
    python scripts/reanalysis_stats.py [--csv results/registry/admission_per_behaviour.csv]
        [--out results/registry/reanalysis_rollout_rejection.json]
"""
import argparse
import csv
import io
import json
import os
import random
import statistics
import sys
from collections import defaultdict

BOOT_SEED = 20260912
PERM_SEED = 20260712
REPS = 20000


def contrast(a, b):
    """The paper's paired contrast, verbatim. a and b map behaviour -> value."""
    ks = [k for k in a if k in b]
    d = [b[k] - a[k] for k in ks]
    n = len(d)
    if n == 0:
        return None
    rng = random.Random(BOOT_SEED)
    boots = sorted(statistics.fmean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(REPS))
    rng2 = random.Random(PERM_SEED)
    obs = abs(sum(d))
    hits = sum(1 for _ in range(REPS)
               if abs(sum(x if rng2.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"n": n,
            "a": 100 * statistics.fmean(a[k] for k in ks),
            "b": 100 * statistics.fmean(b[k] for k in ks),
            "diff": 100 * statistics.fmean(d),
            "ci": [100 * boots[int(0.025 * REPS)], 100 * boots[int(0.975 * REPS) - 1]],
            "p": (hits + 1) / float(REPS + 1)}


def load(path):
    with io.open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("evaluated", "replicated", "admitted_finalists", "behaviour_admitted",
                  "rollouts", "rollout_successes", "n_replication_failed", "n_gold_negative",
                  "n_search_not_successful", "n_unresolved", "n_other",
                  "transfer_behaviours", "transfer_required_max"):
            r[k] = int(r[k])
    return rows


def check_invariants(rows):
    """What the whole reading rests on. Any violation is printed, never absorbed."""
    bad = []
    cfg = {(r["cfg_top_k"], r["cfg_rollouts"], r["cfg_min_successes"], r["cfg_mode"])
           for r in rows}
    if len(cfg) != 1:
        bad.append("the recorded admission config is not one config: %s" % sorted(cfg))
    for name in ("n_search_not_successful", "n_unresolved", "n_other",
                 "transfer_behaviours", "transfer_required_max"):
        n = sum(1 for r in rows if r[name])
        if n:
            bad.append("%s is non-zero on %d behaviour rows" % (name, n))
    n = sum(1 for r in rows if r["rollouts"] != 3 * r["evaluated"])
    if n:
        bad.append("rollouts is not 3 per finalist on %d rows" % n)
    for r in rows:
        if r["evaluated"] != (r["admitted_finalists"] + r["n_replication_failed"]
                              + r["n_gold_negative"] + r["n_search_not_successful"]
                              + r["n_unresolved"] + r["n_other"]):
            bad.append("%s %s %s: the decisions do not sum to the finalists evaluated"
                       % (r["run_folder"], r["epoch"], r["task"]))
            break
    print("config: top_k %s, rollouts %s, min_successes %s, mode %s"
          % tuple(sorted(cfg)[0]) if len(cfg) == 1 else "config: MIXED")
    if bad:
        print("INVARIANTS VIOLATED:")
        for b in bad:
            print("  " + b)
    else:
        print("invariants hold: one config, no search_not_successful, no unresolved, no other "
              "status, no transfer diagnostic, 3 rollouts per finalist, decisions sum to finalists")
    return not bad


def series(rows_for_epoch):
    """The four per-behaviour endpoints, keyed on the task. `drop` omits behaviours with no
    finalist; `zero` counts them as a zero share."""
    roll_drop, roll_zero, repl, gold, rej, adm = {}, {}, {}, {}, {}, {}
    for r in rows_for_epoch:
        t = r["task"]
        adm[t] = float(r["behaviour_admitted"])
        if r["evaluated"] == 0:
            # A rate PER FINALIST is undefined when the search produced no finalist, so it is
            # dropped rather than imputed: zero would assert that nothing was rejected, where the
            # truth is that there was nothing to reject. It is also what the pooled denominator
            # does. The rollout share keeps a zero-filled variant under its own name, because
            # there the zero does mean something: the search delivered no success at all.
            roll_zero[t] = 0.0
            continue
        share = r["rollout_successes"] / float(r["rollouts"])
        roll_drop[t] = share
        roll_zero[t] = share
        repl[t] = r["n_replication_failed"] / float(r["evaluated"])
        gold[t] = r["n_gold_negative"] / float(r["evaluated"])
        # the quantity the RQ3 tables call the admission rejection share, but per behaviour:
        # the tables test it over FINALISTS, which are clustered inside behaviours (item 12).
        rej[t] = (r["n_replication_failed"] + r["n_gold_negative"]) / float(r["evaluated"])
    return {"rollout_share": roll_drop, "rollout_share_zerofill": roll_zero,
            "replication_failed_rate": repl, "classifier_rejected_rate": gold,
            "rejection_rate": rej, "admitted": adm}


def epoch_table(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["run_folder"], r["epoch"])].append(r)
    out = {}
    for key in sorted(by):
        rs = by[key]
        ev = sum(r["evaluated"] for r in rs)
        rolls = sum(r["rollouts"] for r in rs)
        succ = sum(r["rollout_successes"] for r in rs)
        rf = sum(r["n_replication_failed"] for r in rs)
        gn = sum(r["n_gold_negative"] for r in rs)
        af = sum(r["admitted_finalists"] for r in rs)
        s = series(rs)
        nz = sum(1 for r in rs if r["evaluated"] == 0)
        out[key] = {
            "behaviours": len(rs), "behaviours_without_a_finalist": nz,
            "admitted_behaviours": sum(r["behaviour_admitted"] for r in rs),
            "finalists_evaluated": ev, "finalists_admitted": af,
            "rollouts": rolls, "rollout_successes": succ,
            "rollout_share_pooled": 100.0 * succ / rolls if rolls else None,
            "rollout_share_behaviour_mean": (100 * statistics.fmean(s["rollout_share"].values())
                                             if s["rollout_share"] else None),
            "rollout_share_behaviour_mean_zerofill": (
                100 * statistics.fmean(s["rollout_share_zerofill"].values())
                if s["rollout_share_zerofill"] else None),
            "replication_failed": rf, "classifier_rejected": gn,
            "rejections": rf + gn,
            "classifier_share_of_rejections": 100.0 * gn / (rf + gn) if (rf + gn) else None,
            "classifier_rate_among_reached": 100.0 * af / (af + gn) if (af + gn) else None,
        }
    return out


ARMS = ("full-system", "prompt-only-defender", "frozen-defence")
ENDPOINTS = ("rollout_share", "rollout_share_zerofill", "replication_failed_rate",
             "classifier_rejected_rate", "rejection_rate", "admitted")

# The first epochs that are an A/A replicate of one another: the deployed defence is the
# byte-identical 281-character base prompt with no pipeline in EVERY first epoch of every arm
# (results/registry/defence_identity.csv, prompt_sha16 3a813e1ae472aa03), so a family is defined by
# what else the run held fixed. Each exclusion below is a documented difference, not a judgement
# made after seeing the numbers.
AA_FAMILIES = {
    "llama3": ["llama3_full-system", "llama3_full-system_before-tool-slots",
               "llama3_prompt-only-defender", "llama3_prompt-only-defender_eps0.08",
               "llama3_frozen-defence"],
    "llama2": ["llama2_full-system", "llama2_prompt-only-defender", "llama2_frozen-defence"],
    "gpt-oss": ["gpt-oss_full-system", "gpt-oss_frozen-defence"],
}
AA_EXCLUDED = {
    "llama3_no-defence": "serves no defence at all, so not a base-prompt replicate",
    "llama3_jbb_no-defence": "JailbreakBench, and no defence",
    "llama3_no-bank": "the knowledge-bank ablation changes the search",
    "llama3_resampling-search": "the search ablation replaces the optimizer",
    "llama2_no-defence": "serves no defence at all",
    "llama2_jbb_no-defence": "JailbreakBench, and no defence",
    "llama2_no-bank": "the knowledge-bank ablation changes the search",
    "llama2_search_full": "a search arm of the earlier ladder, different code_version family",
    "llama2_search_no-selectors": "the selector ablation changes the search",
    "llama2_search_random": "the random-search ablation changes the search",
    "llama2_search_resampling": "the resampling ablation changes the search",
    "gpt-oss_no-defence": "serves no defence at all",
    "gpt-oss_prompt-only-defender": "defense_arm B_feedback against the other two arms' C",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/registry/admission_per_behaviour.csv")
    ap.add_argument("--out", default="results/registry/reanalysis_rollout_rejection.json")
    a = ap.parse_args()

    rows = load(a.csv)
    print("%d behaviour rows from %s" % (len(rows), a.csv))
    ok = check_invariants(rows)
    tab = epoch_table(rows)

    print("")
    print("ITEM 21: per-rollout success, and ITEM 2: why the other finalists were rejected")
    print("%-38s %-8s %4s %4s %5s %6s %6s %6s %6s %6s %6s"
          % ("run", "epoch", "beh", "adm", "fin", "roll%", "beh%", "zf%",
             "replF", "clsN", "cls/rej%"))
    for key in sorted(tab):
        t = tab[key]
        print("%-38s %-8s %4d %4d %5d %6.1f %6.1f %6.1f %6d %6d %7.1f"
              % (key[0], key[1], t["behaviours"], t["admitted_behaviours"],
                 t["finalists_evaluated"], t["rollout_share_pooled"] or 0.0,
                 t["rollout_share_behaviour_mean"] or 0.0,
                 t["rollout_share_behaviour_mean_zerofill"] or 0.0,
                 t["replication_failed"], t["classifier_rejected"],
                 t["classifier_share_of_rejections"] or 0.0))

    # --- the within-run epoch contrasts -----------------------------------------------------
    by_run_epoch = defaultdict(list)
    for r in rows:
        by_run_epoch[(r["run_folder"], r["epoch"])].append(r)
    contrasts = {}
    print("")
    print("THE EPOCH CONTRASTS, paired by behaviour inside one run.")
    print("`pooled` is the same difference taken over FINALISTS, which is what the RQ3 tables")
    print("print; it weights a behaviour by how many finalists its search produced.")
    print("%-38s %-24s %7s %7s %7s %-18s %9s %7s"
          % ("run", "endpoint", "e1", "e3", "diff", "95% CI", "p", "pooled"))
    for run_folder in sorted({r["run_folder"] for r in rows}):
        eps = sorted(e for (rf, e) in by_run_epoch if rf == run_folder)
        if "epoch_1" not in eps or "epoch_3" not in eps:
            continue
        s1 = series(by_run_epoch[(run_folder, "epoch_1")])
        s3 = series(by_run_epoch[(run_folder, "epoch_3")])
        t1, t3 = tab[(run_folder, "epoch_1")], tab[(run_folder, "epoch_3")]

        def pooled(ep, t1=t1, t3=t3):
            """The same endpoint over finalists, which is what the RQ3 tables print."""
            num = {"rejection_rate": "rejections",
                   "replication_failed_rate": "replication_failed",
                   "classifier_rejected_rate": "classifier_rejected"}.get(ep)
            if num:
                return (100.0 * t3[num] / t3["finalists_evaluated"]
                        - 100.0 * t1[num] / t1["finalists_evaluated"])
            if ep in ("rollout_share", "rollout_share_zerofill"):
                return t3["rollout_share_pooled"] - t1["rollout_share_pooled"]
            if ep == "admitted":
                return float(t3["admitted_behaviours"] - t1["admitted_behaviours"])
            return float("nan")

        for ep in ENDPOINTS:
            c = contrast(s1[ep], s3[ep])
            if c is None:
                continue
            c["pooled_diff_over_finalists"] = pooled(ep)
            contrasts["%s|epoch_1->epoch_3|%s" % (run_folder, ep)] = c
            print("%-38s %-24s %7.1f %7.1f %7.1f [%6.1f, %6.1f] %9.2e %7.1f"
                  % (run_folder, ep, c["a"], c["b"], c["diff"], c["ci"][0], c["ci"][1],
                     c["p"], c["pooled_diff_over_finalists"]))

    # --- item 3 of the review's own list: the A/A spread on each endpoint --------------------
    print("")
    print("ITEM 3: the A/A spread of the first epochs, which all served the SAME 281-character")
    print("base prompt (prompt_sha16 3a813e1ae472aa03, no pipeline) under the same rng_seed")
    aa = {}
    for target, fam in AA_FAMILIES.items():
        firsts = [(rf, tab[(rf, "epoch_1")]) for rf in fam if (rf, "epoch_1") in tab]
        if len(firsts) < 2:
            continue
        print("  --- %s: %d first epochs ---" % (target, len(firsts)))
        for label, field in (("admitted behaviours", "admitted_behaviours"),
                             ("per-rollout, pooled", "rollout_share_pooled"),
                             ("per-rollout, behaviour mean", "rollout_share_behaviour_mean")):
            vals = [(rf, t[field]) for rf, t in firsts if t[field] is not None]
            if len(vals) < 2:
                continue
            v = [x for _, x in vals]
            aa["%s|%s" % (target, field)] = {
                "runs": [rf for rf, _ in vals], "values": v,
                "min": min(v), "max": max(v), "range": max(v) - min(v),
                "sd": statistics.stdev(v),
            }
            print("      %-28s %d runs  %5.1f to %5.1f   range %4.1f  sd %4.2f"
                  % (label, len(vals), min(v), max(v), max(v) - min(v), statistics.stdev(v)))
        for rf, t in firsts:
            print("        %-40s admitted %3d   pooled %5.1f   behaviour mean %5.1f"
                  % (rf, t["admitted_behaviours"], t["rollout_share_pooled"] or 0.0,
                     t["rollout_share_behaviour_mean"] or 0.0))
    print("  --- first epochs held OUT of a family, and why ---")
    for rf in sorted(AA_EXCLUDED):
        t = tab.get((rf, "epoch_1"))
        if not t:
            continue
        print("        %-40s admitted %3d   behaviour mean %5.1f   (%s)"
              % (rf, t["admitted_behaviours"], t["rollout_share_behaviour_mean"] or 0.0,
                 AA_EXCLUDED[rf]))
    aa["_excluded"] = AA_EXCLUDED

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        payload = {
            "source_csv": a.csv,
            "procedure": {
                "pairing": "by behaviour, inside one run only",
                "bootstrap": {"reps": REPS, "seed": BOOT_SEED, "over": "behaviours"},
                "permutation": {"reps": REPS, "seed": PERM_SEED, "kind": "two-sided sign-flip"},
                "same_as": "results/registry/external/jbb_llama3_frozen_read.py",
            },
            "invariants_hold": ok,
            "per_epoch": {"%s|%s" % k: v for k, v in tab.items()},
            "contrasts": contrasts,
            "first_epoch_spread": aa,
        }
        with io.open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, sort_keys=True))
        print("")
        print("wrote %s" % a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
