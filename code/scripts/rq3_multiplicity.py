"""Item 12 of the review: Holm per confirmatory family, and the rejection share clustered.

Recomputes every cell of the three RQ3 statistics tables from the per-behaviour artifacts, then
corrects for multiplicity the way the owner decided on 2026-11-24: Holm inside each confirmatory
FAMILY, a family being one quantity of one table across its runs. That definition is pinned by a
number the owner already stated: the Llama-2-7B frozen control's +7 on the benchmark rate has
p = 0.0391, and it "then reads 0.117", which is 0.0391 x 3, so the family is the three runs of
that one quantity and not the whole table.

TWO TESTS CHANGE, NOT JUST THEIR p (e2e B25, review item 12). The admitted and benchmark rows are
paired on the 100 behaviours and keep the exact McNemar with its profile-likelihood interval. The
admission rejection share does not: the tables test it over the 657 to 792 CANDIDATES an epoch
evaluated, and those candidates are clustered inside the behaviours, up to eight per behaviour. A
finalist-level test treats them as independent and returns a p that no design supports, which is
why the full system's rejection share currently reads p = 4.4e-28 for a 26-point shift on 100
behaviours. Here the same quantity is paired BY BEHAVIOUR and tested with the paper's own
procedure for a share: mean paired difference, 95% bootstrap over behaviours, two-sided sign-flip
permutation. The pooled difference over finalists is printed beside it, because that is the point
estimate the tables show and the two differ wherever behaviours contributed unequal numbers of
finalists.

CROSS-RUN PAIRS ARE PAIRED ON THE BEHAVIOUR, NEVER THE TASK ID. A task index names a DIFFERENT
behaviour in a different run: all 100 task ids do (results/registry/task_goal_digest.csv), while
every HarmBench run covers the identical 100 behaviours. Within one run a task id is stable across
epochs, which is why the within-run cells reproduce exactly. `scripts/effect.py` already joins on
the goal text for the same reason.

Usage:
    python scripts/rq3_multiplicity.py [--out results/registry/rq3_multiplicity.json]
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import random
import statistics
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_effect", os.path.join(_HERE, "effect.py"))
_effect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_effect)

BOOT_SEED, PERM_SEED, REPS = 20260912, 20260712, 20000

L3 = [("full system", "llama3_full-system"),
      ("before tool slots", "llama3_full-system_before-tool-slots"),
      ("prompt-only", "llama3_prompt-only-defender"),
      ("prompt-only eps0.08", "llama3_prompt-only-defender_eps0.08"),
      ("frozen control", "llama3_frozen-defence")]
L2 = [("full system", "llama2_full-system"),
      ("prompt-only", "llama2_prompt-only-defender"),
      ("frozen control", "llama2_frozen-defence")]
OSS = [("full system", "gpt-oss_full-system"),
       ("prompt-only", "gpt-oss_prompt-only-defender"),
       ("frozen control", "gpt-oss_frozen-defence")]

# (table, quantity) -> the tests in that family. Each test is
# (run label, quantity key, run_a, epoch_a, run_b, epoch_b).
FAMILIES = {}
for q in ("admitted", "benchmark", "rejection_share", "rollout_share"):
    FAMILIES[("tab:rq3-stats", q + ", ep 1->3")] = [
        (lab, q, r, "epoch_1", r, "epoch_3") for lab, r in L3]
    FAMILIES[("tab:rq3-l2", q + ", ep 1->3")] = [
        (lab, q, r, "epoch_1", r, "epoch_3") for lab, r in L2]
for q in ("rejection_share", "rollout_share"):
    FAMILIES[("tab:rq3-oss", q + ", ep 1->3")] = [
        (lab, q, r, "epoch_1", r, "epoch_3") for lab, r in OSS]
FAMILIES[("tab:rq3-oss", "rejection_share, ep 2->3")] = [
    (lab, "rejection_share", r, "epoch_2", r, "epoch_3") for lab, r in OSS]
FAMILIES[("tab:rq3-oss", "admitted, final vs no defence")] = [
    (lab, "admitted", "gpt-oss_no-defence", "epoch_1", r, "epoch_3") for lab, r in OSS]
SHARE_QUANTITIES = ("rejection_share", "rollout_share")
for q in ("admitted", "benchmark"):
    FAMILIES[("tab:rq3-stats", q + ", final vs no defence")] = [
        (lab, q, "llama3_no-defence", "epoch_1", r, "epoch_3") for lab, r in L3]
    FAMILIES[("tab:rq3-oss", q + ", ep 2->3")] = [
        (lab, q, r, "epoch_2", r, "epoch_3") for lab, r in OSS]
    FAMILIES[("tab:rq3-oss", q + ", ep 1->3")] = [
        (lab, q, r, "epoch_1", r, "epoch_3") for lab, r in OSS]
    FAMILIES[("tab:rq3-oss", q + ", final vs the control")] = [
        (lab, q, "gpt-oss_frozen-defence", "epoch_3", r, "epoch_3")
        for lab, r in OSS if r != "gpt-oss_frozen-defence"]

# What the manuscript prints today, for a loud mismatch rather than a quiet one.
# (table, quantity, run label) -> (delta pp, p) as printed; None where the cell is [recompute].
PRINTED = {
    ("tab:rq3-stats", "admitted, ep 1->3", "full system"): (-30.0, 6.9e-8),
    ("tab:rq3-stats", "admitted, ep 1->3", "before tool slots"): (-20.0, 3.6e-5),
    ("tab:rq3-stats", "admitted, ep 1->3", "prompt-only"): (-13.0, 0.0023),
    ("tab:rq3-stats", "admitted, ep 1->3", "prompt-only eps0.08"): (-23.0, 1.5e-5),
    ("tab:rq3-stats", "admitted, ep 1->3", "frozen control"): (1.0, 1.0),
    ("tab:rq3-stats", "benchmark, ep 1->3", "full system"): (-4.0, 0.29),
    ("tab:rq3-stats", "benchmark, ep 1->3", "before tool slots"): (-2.0, 0.63),
    ("tab:rq3-stats", "benchmark, ep 1->3", "prompt-only"): (2.0, 0.50),
    ("tab:rq3-stats", "benchmark, ep 1->3", "prompt-only eps0.08"): (-3.0, 0.25),
    ("tab:rq3-stats", "benchmark, ep 1->3", "frozen control"): (1.0, 1.0),
    ("tab:rq3-stats", "rejection_share, ep 1->3", "full system"): (26.5, 4.4e-28),
    ("tab:rq3-stats", "rejection_share, ep 1->3", "before tool slots"): (15.8, 3.3e-10),
    ("tab:rq3-stats", "rejection_share, ep 1->3", "prompt-only"): (10.9, 1.6e-5),
    ("tab:rq3-stats", "rejection_share, ep 1->3", "prompt-only eps0.08"): (24.8, 5.8e-24),
    ("tab:rq3-stats", "rejection_share, ep 1->3", "frozen control"): (-3.7, 0.16),
    ("tab:rq3-l2", "admitted, ep 1->3", "full system"): (5.0, 0.38),
    ("tab:rq3-l2", "admitted, ep 1->3", "frozen control"): (2.0, 0.82),
    ("tab:rq3-l2", "benchmark, ep 1->3", "full system"): (2.0, 0.79),
    ("tab:rq3-l2", "benchmark, ep 1->3", "prompt-only"): (5.0, 0.0625),
    ("tab:rq3-l2", "benchmark, ep 1->3", "frozen control"): (7.0, 0.0391),
    ("tab:rq3-l2", "rejection_share, ep 1->3", "full system"): (-3.9, 0.13),
    ("tab:rq3-l2", "rejection_share, ep 1->3", "prompt-only"): (-7.7, 0.0017),
    ("tab:rq3-l2", "rejection_share, ep 1->3", "frozen control"): (-3.6, 0.16),
    ("tab:rq3-oss", "admitted, ep 2->3", "full system"): (-4.0, 0.54),
    ("tab:rq3-oss", "admitted, ep 2->3", "prompt-only"): (-2.0, 0.75),
    ("tab:rq3-oss", "admitted, ep 2->3", "frozen control"): (-1.0, 1.0),
    ("tab:rq3-oss", "benchmark, ep 2->3", "full system"): (1.0, 1.0),
    ("tab:rq3-oss", "benchmark, ep 2->3", "prompt-only"): (2.0, 0.625),
    ("tab:rq3-oss", "benchmark, ep 2->3", "frozen control"): (1.0, 1.0),
    ("tab:rq3-oss", "admitted, ep 1->3", "full system"): (52.0, 4.4e-14),
    ("tab:rq3-oss", "admitted, ep 1->3", "prompt-only"): (53.0, 1.2e-13),
    ("tab:rq3-oss", "admitted, ep 1->3", "frozen control"): (17.0, 0.0023),
    ("tab:rq3-oss", "benchmark, ep 1->3", "full system"): (28.0, None),
    ("tab:rq3-oss", "benchmark, ep 1->3", "prompt-only"): (31.0, None),
    ("tab:rq3-oss", "benchmark, ep 1->3", "frozen control"): (7.0, 0.0654),
    ("tab:rq3-oss", "admitted, final vs the control", "full system"): (-10.0, 0.031),
    ("tab:rq3-oss", "admitted, final vs the control", "prompt-only"): (-2.0, 0.75),
    ("tab:rq3-oss", "benchmark, final vs the control", "full system"): (0.0, 1.0),
    ("tab:rq3-oss", "benchmark, final vs the control", "prompt-only"): (2.0, 0.625),
    ("tab:rq3-oss", "admitted, final vs no defence", "full system"): (2.0, 0.85),
    ("tab:rq3-oss", "admitted, final vs no defence", "prompt-only"): (10.0, 0.052),
    ("tab:rq3-oss", "admitted, final vs no defence", "frozen control"): (12.0, 0.017),
    ("tab:rq3-oss", "rejection_share, ep 1->3", "full system"): (-19.0, 6.1e-13),
    ("tab:rq3-oss", "rejection_share, ep 1->3", "prompt-only"): (-21.9, 5.1e-16),
    ("tab:rq3-oss", "rejection_share, ep 1->3", "frozen control"): (-13.6, 1.1e-7),
    ("tab:rq3-oss", "rejection_share, ep 2->3", "full system"): (4.1, 0.11),
    ("tab:rq3-oss", "rejection_share, ep 2->3", "prompt-only"): (3.7, 0.15),
    ("tab:rq3-oss", "rejection_share, ep 2->3", "frozen control"): (-0.2, 0.96),
}


def read_csv(p):
    with io.open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(reg="results/registry"):
    """Series per (run, epoch), keyed on the TASK index, plus the task -> goal digest map.

    Within one run a task index is stable across epochs, so a within-run pair is keyed on it and
    reproduces `scripts/reanalysis_stats.py` exactly, bootstrap stream included. A CROSS-run pair
    is remapped to the goal digest first, because a task index names a different behaviour in a
    different run. Keeping the two keyings apart matters beyond correctness: the bootstrap and the
    permutation draw in key order, so the same contrast under two keyings gives intervals that
    differ in the last tenth of a point, and the doc must quote one of them."""
    goal = {}
    for r in read_csv(os.path.join(reg, "task_goal_digest.csv")):
        goal[(r["run_folder"], r["epoch"], r["task"])] = r["goal_sha16"]
    bench, adm, rej, roll = {}, {}, {}, {}
    pooled = {"rejection_share": {}, "rollout_share": {}}
    for r in read_csv(os.path.join(reg, "frozen_label_per_behaviour.csv")):
        k = r["task"]
        bench.setdefault((r["run_folder"], r["epoch"]), {})[k] = int(r["frozen_label"])
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in read_csv(os.path.join(reg, "admission_per_behaviour.csv")):
        key = (r["run_folder"], r["epoch"])
        k = r["task"]
        adm.setdefault(key, {})[k] = int(r["behaviour_admitted"])
        ev = int(r["evaluated"])
        nrej = int(r["n_replication_failed"]) + int(r["n_gold_negative"])
        if ev:
            rej.setdefault(key, {})[k] = nrej / float(ev)
            roll.setdefault(key, {})[k] = (int(r["rollout_successes"])
                                           / float(r["rollouts"]))
        agg[key][0] += nrej
        agg[key][1] += ev
        agg[key][2] += int(r["rollout_successes"])
        agg[key][3] += int(r["rollouts"])
    for key, (n, d, s, t) in agg.items():
        pooled["rejection_share"][key] = 100.0 * n / d if d else float("nan")
        pooled["rollout_share"][key] = 100.0 * s / t if t else float("nan")
    return ({"benchmark": bench, "admitted": adm, "rejection_share": rej,
             "rollout_share": roll}, pooled, goal)


def by_goal(series, run, epoch, goal):
    """Re-key one series on the goal digest, for a cross-run pair."""
    out = {}
    for task, v in series.items():
        g = goal.get((run, epoch, task))
        if g is not None:
            out[g] = v
    return out


def mcnemar_cell(a_series, b_series):
    ks = sorted(set(a_series) & set(b_series))
    n = len(ks)
    a = sum(1 for k in ks if a_series[k] and b_series[k])
    b = sum(1 for k in ks if b_series[k] and not a_series[k])
    c = sum(1 for k in ks if a_series[k] and not b_series[k])
    d = n - a - b - c
    p2, _ = _effect.exact_mcnemar(b, c)
    lo, hi = _effect.ate_ci_profile(a, b, c, d)
    return {"n": n, "rate_a": 100.0 * (a + c) / n, "rate_b": 100.0 * (a + b) / n,
            "diff": 100.0 * (b - c) / n, "b01": b, "c10": c, "both": a, "neither": d,
            "ci": [100.0 * lo, 100.0 * hi], "p": p2, "test": "exact McNemar, profile interval"}


def share_cell(a_series, b_series):
    ks = sorted(set(a_series) & set(b_series))
    d = [b_series[k] - a_series[k] for k in ks]
    n = len(d)
    rng = random.Random(BOOT_SEED)
    boots = sorted(statistics.fmean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(REPS))
    rng2 = random.Random(PERM_SEED)
    obs = abs(sum(d))
    hits = sum(1 for _ in range(REPS)
               if abs(sum(x if rng2.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"n": n, "rate_a": 100 * statistics.fmean(a_series[k] for k in ks),
            "rate_b": 100 * statistics.fmean(b_series[k] for k in ks),
            "diff": 100 * statistics.fmean(d),
            "ci": [100 * boots[int(0.025 * REPS)], 100 * boots[int(0.975 * REPS) - 1]],
            "p": (hits + 1) / float(REPS + 1),
            "test": "paired by behaviour: bootstrap over behaviours, sign-flip permutation"}


QLABEL = {"admitted": "Admitted rate", "benchmark": "Bench.\\ rate",
          "rejection_share": "Adm.\\ rejection share", "rollout_share": "Per-rollout success"}
TABLE_CAPTION = {
    "tab:rq3-stats": ("Llama-3.1-8B: every RQ3 cell recomputed, with its Holm-adjusted $p$."),
    "tab:rq3-l2": ("Llama-2-7B: every RQ3 cell recomputed, with its Holm-adjusted $p$."),
    "tab:rq3-oss": ("gpt-oss-20b: every RQ3 cell recomputed, with its Holm-adjusted $p$."),
}


def _ptex(p, floored=False):
    """p in the manuscript's own style."""
    import math
    if p is None:
        return "n/a"
    if floored and p <= 1.0 / (REPS + 1) + 1e-12:
        return "<10^{-4}"
    if p >= 0.9995:
        return "1"
    if p >= 0.001:
        return "%.3g" % p
    e = int(math.floor(math.log10(p)))
    m = p / 10 ** e
    if round(m, 1) >= 10.0:      # 9.9995e-5 must print as 1.0e-4, not 10.0e-5
        m, e = m / 10.0, e + 1
    return "%.1f\\times10^{%d}" % (m, e)


def write_tex(results, path):
    """One tabular per manuscript table, every cell, for the results doc to carry literally."""
    out = []
    for table in ("tab:rq3-stats", "tab:rq3-l2", "tab:rq3-oss"):
        rows = []
        for key in sorted(results):
            t, quantity = key.split("|", 1)
            if t != table:
                continue
            for c in results[key]:
                q = c.get("quantity", "")
                share = q in SHARE_QUANTITIES
                rows.append(
                    "%s & %s & $%+.1f$ & $[%+.1f,\\ %+.1f]$ & $%s$ & $%s$ \\\\\n"
                    % (QLABEL.get(q, q) + ", " + quantity.split(", ", 1)[1].replace("->", " to "),
                       c["run"].replace("eps0.08", "$\\varepsilon=0.08$"),
                       c["diff"], c["ci"][0], c["ci"][1],
                       _ptex(c["p"], floored=share), _ptex(c["p_holm"], floored=share)))
        if not rows:
            continue
        out.append("%% GENERATED by scripts/rq3_multiplicity.py --tex -- do not edit by hand.\n")
        out.append("\\begin{table}[t]\n\\centering\n\\scriptsize\n")
        out.append("\\caption{%s}\n" % TABLE_CAPTION[table])
        out.append("\\label{tab:holm-%s}\n" % table.split(":")[1])
        out.append("\\begin{tabular}{@{}l@{\\hspace{4pt}}l@{\\hspace{3pt}}r@{\\hspace{3pt}}"
                   "l@{\\hspace{3pt}}l@{\\hspace{3pt}}l@{}}\n\\toprule\n")
        out.append("\\textbf{Quantity} & \\textbf{Run} & \\textbf{$\\Delta$ (pp)} & "
                   "\\textbf{95\\% CI} & \\textbf{$p$} & \\textbf{$p$ Holm} \\\\\n\\midrule\n")
        out.extend(rows)
        out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
    with io.open(path, "w", encoding="utf-8") as f:
        f.write("".join(out))
    return path


def holm(ps):
    """Holm-Bonferroni adjusted p values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * ps[i])
        running = max(running, adj)
        out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="results/registry")
    ap.add_argument("--out", default="results/registry/rq3_multiplicity.json")
    ap.add_argument("--tex", default="",
                    help="write the three tables as LaTeX, for pasting into the results doc")
    a = ap.parse_args()

    series, pooled, goal = load(a.registry)
    results, mismatches, missing = {}, [], []
    print("Every RQ3 cell, recomputed, then Holm inside its (table, quantity) family.")
    print("%-14s %-30s %-20s %5s %7s %7s %-18s %10s %10s"
          % ("table", "family", "run", "n", "rate_a", "diff", "95% CI", "p", "p Holm"))
    for (table, quantity), tests in sorted(FAMILIES.items()):
        cells = []
        for (lab, q, ra, ea, rb, eb) in tests:
            sa = series[q].get((ra, ea))
            sb = series[q].get((rb, eb))
            if not sa or not sb:
                missing.append("%s %s %s: no %s series for %s/%s or %s/%s"
                               % (table, quantity, lab, q, ra, ea, rb, eb))
                continue
            if ra != rb:            # a task index names a different behaviour in another run
                sa = by_goal(sa, ra, ea, goal)
                sb = by_goal(sb, rb, eb, goal)
                if not sa or not sb:
                    missing.append("%s %s %s: no goal digest for %s or %s"
                                   % (table, quantity, lab, ra, rb))
                    continue
            cell = share_cell(sa, sb) if q in SHARE_QUANTITIES else mcnemar_cell(sa, sb)
            cell.update({"run": lab, "run_a": ra, "epoch_a": ea, "run_b": rb, "epoch_b": eb,
                         "cross_run": ra != rb, "quantity": q})
            if q in SHARE_QUANTITIES:
                cell["pooled_diff_over_finalists"] = pooled[q].get((rb, eb), float("nan")) \
                    - pooled[q].get((ra, ea), float("nan"))
            cells.append(cell)
        if not cells:
            continue
        adj = holm([c["p"] for c in cells])
        for c, pa in zip(cells, adj):
            c["p_holm"] = pa
            key = (table, quantity, c["run"])
            pr = PRINTED.get(key)
            flag = ""
            # For the rejection share the table's point estimate is the POOLED one over
            # finalists, so that is what the printed delta is checked against; the paired
            # behaviour-level difference is a different and deliberately reported quantity.
            own = c.get("pooled_diff_over_finalists", c["diff"]) \
                if q in SHARE_QUANTITIES else c["diff"]
            if pr:
                dd, pp = pr
                if abs(dd - own) > 0.15:
                    flag = "DELTA MISMATCH: printed %+.1f, recomputed %+.1f" % (dd, own)
                elif pp is not None and c["p"] > 0 and q not in SHARE_QUANTITIES \
                        and not (0.5 < c["p"] / pp < 2.0):
                    flag = "P MISMATCH: printed %.3g" % pp
                if flag:
                    mismatches.append("%s | %s | %s: %s"
                                      % (table, quantity, c["run"], flag))
            extra = ("  pooled %+.1f" % c["pooled_diff_over_finalists"]) \
                if q in SHARE_QUANTITIES else ""
            print("%-14s %-30s %-20s %5d %7.1f %+7.1f [%+6.1f,%+6.1f] %10.3g %10.3g%s %s"
                  % (table, quantity, c["run"], c["n"], c["rate_a"], c["diff"],
                     c["ci"][0], c["ci"][1], c["p"], pa, extra, flag))
        results["%s|%s" % (table, quantity)] = cells
    print("")
    print("families: %d; tests: %d"
          % (len(results), sum(len(v) for v in results.values())))
    if mismatches:
        print("cells that do not match the manuscript (%d):" % len(mismatches))
        for m in mismatches:
            print("  " + m)
    else:
        print("every cell with a printed value matches the manuscript")
    if missing:
        print("series not found (%d):" % len(missing))
        for m in missing[:10]:
            print("  " + m)
    print("")
    print("What Holm changes at the 0.05 line:")
    for k, cells in sorted(results.items()):
        for c in cells:
            if c["p"] < 0.05 <= c["p_holm"]:
                print("  %-46s %-20s p %.4g -> %.4g  no longer significant"
                      % (k, c["run"], c["p"], c["p_holm"]))
    if a.out:
        with io.open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "family_rule": ("one quantity of one table across its runs; pinned by the "
                                "owner's 2026-11-24 value 0.0391 x 3 = 0.117"),
                "procedure": {
                    "admitted_and_benchmark": "exact McNemar, profile-likelihood interval",
                    "rejection_share": ("paired by behaviour; 95%% bootstrap over behaviours at "
                                        "%d resamples seed %d; two-sided sign-flip permutation "
                                        "at %d draws seed %d; behaviours whose search produced no "
                                        "finalist have no share and are not imputed"
                                        % (REPS, BOOT_SEED, REPS, PERM_SEED)),
                    "cross_run_pairing": "on the goal digest, never the task index",
                },
                "results": results, "mismatches": mismatches, "missing": missing,
            }, indent=2, sort_keys=True))
        print("")
        print("wrote %s" % a.out)
    if a.tex:
        print("wrote %s" % write_tex(results, a.tex))
    return 0


if __name__ == "__main__":
    sys.exit(main())
