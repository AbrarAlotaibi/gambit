"""RQ2 and the search ablations, read on per-rollout success as well as the admitted rate.

WHY. The A/A null says the admitted rate of identically configured Llama-3.1-8B first epochs runs
from 83 to 94, so a 14-point RQ2 gap measured against one of them (93, the prompt-only defender's
first epoch) is partly a choice of reference: against the full system's identical first epoch (83)
the same gap is 4. Per-rollout success agrees to within 2.2 points across those same five runs, so
the question the owner asked is whether the RQ2 conclusion survives when the reference is varied on
the tight endpoint. This script answers it by running every contrast against every one of the five.

WHAT IT PAIRS. Every contrast here is CROSS-RUN, so it is paired on the goal digest and never on
the task index, which names a different behaviour in a different run
(`results/registry/task_goal_digest.csv`). The procedure is the manuscript's: the admitted and
benchmark rates are the exact McNemar with a profile-likelihood interval; the per-rollout and
rejection shares are paired by behaviour with a 95% bootstrap over behaviours and a two-sided
sign-flip permutation, floored at the artifact's 1e-4. Behaviours whose search produced no finalist
have no per-finalist rate and are dropped rather than imputed.

Reference choices, and why each is defensible:
  * The paper's own: the prompt-only defender's first epoch, which is what Tables 11 and 13 read.
  * Code-version matched: for the Llama-3.1-8B bank ablation, the frozen control's first epoch
    shares its `code_version` (75cf4ce05) and its defender arm, where the prompt-only defender
    does not (03e341c2c).
  * All five: the whole A/A family, so the reader sees the gap's range rather than one draw of it.

Usage:
    python scripts/search_contrasts.py [--tex results/registry/search_contrast_rows.tex]
"""
import argparse
import importlib.util
import io
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_rq3", os.path.join(_HERE, "rq3_multiplicity.py"))
_rq3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rq3)

AA5 = ["llama3_prompt-only-defender", "llama3_full-system",
       "llama3_full-system_before-tool-slots", "llama3_prompt-only-defender_eps0.08",
       "llama3_frozen-defence"]
AA5_LABEL = {"llama3_prompt-only-defender": "prompt-only (the paper's reference)",
             "llama3_full-system": "full system",
             "llama3_full-system_before-tool-slots": "before tool slots",
             "llama3_prompt-only-defender_eps0.08": "prompt-only $\\varepsilon=0.08$",
             "llama3_frozen-defence": "frozen control"}

QUANTITIES = ("admitted", "benchmark", "rollout_share", "rejection_share")

# family -> list of (label, reference run, arm run)
FAMILIES = {
    "RQ2, resampling search against each identical first epoch": [
        (AA5_LABEL[r], r, "llama3_resampling-search") for r in AA5],
    "Llama-2-7B search ladder, against the full search": [
        ("no learned selectors", "llama2_search_full", "llama2_search_no-selectors"),
        ("resampling", "llama2_search_full", "llama2_search_resampling"),
        ("random", "llama2_search_full", "llama2_search_random")],
    "Knowledge bank off, against the bank on": [
        ("Llama-3.1-8B, paper's reference", "llama3_prompt-only-defender", "llama3_no-bank"),
        ("Llama-3.1-8B, code version matched", "llama3_frozen-defence", "llama3_no-bank"),
        ("Llama-2-7B", "llama2_prompt-only-defender", "llama2_no-bank")],
}
EP = "epoch_1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="results/registry")
    ap.add_argument("--out", default="results/registry/search_contrasts.json")
    ap.add_argument("--tex", default="")
    a = ap.parse_args()

    series, pooled, goal = _rq3.load(a.registry)
    results = {}
    print("Cross-run contrasts, paired on the goal digest. A negative difference means the arm is")
    print("WEAKER than its reference.")
    print("%-56s %-22s %6s %7s %7s %-18s %10s %10s"
          % ("family / arm", "quantity", "n", "ref", "arm", "95% CI", "p", "p Holm"))
    for fam, tests in FAMILIES.items():
        for q in QUANTITIES:
            cells = []
            for (lab, ref, arm) in tests:
                sa, sb = series[q].get((ref, EP)), series[q].get((arm, EP))
                if not sa or not sb:
                    print("  missing %s series for %s or %s" % (q, ref, arm))
                    continue
                sa = _rq3.by_goal(sa, ref, EP, goal)
                sb = _rq3.by_goal(sb, arm, EP, goal)
                share = q in _rq3.SHARE_QUANTITIES
                cell = _rq3.share_cell(sa, sb) if share else _rq3.mcnemar_cell(sa, sb)
                cell.update({"label": lab, "reference": ref, "arm": arm, "quantity": q})
                if share:
                    cell["pooled_diff_over_finalists"] = (pooled[q].get((arm, EP), float("nan"))
                                                          - pooled[q].get((ref, EP), float("nan")))
                cells.append(cell)
            if not cells:
                continue
            for c, pa in zip(cells, _rq3.holm([c["p"] for c in cells])):
                c["p_holm"] = pa
                print("%-56s %-22s %6d %7.1f %7.1f [%+6.1f,%+6.1f] %10.3g %10.3g"
                      % (fam[:56] + " / " + c["label"] if False else c["label"][:56], q,
                         c["n"], c["rate_a"], c["rate_b"], c["ci"][0], c["ci"][1],
                         c["p"], pa))
            results["%s|%s" % (fam, q)] = cells
        print("  ^ %s" % fam)

    # the headline the owner asked for: how much the gap depends on the reference
    print("")
    print("How much the RQ2 gap depends on which identical first epoch is the reference:")
    for q in ("admitted", "rollout_share"):
        key = "RQ2, resampling search against each identical first epoch|%s" % q
        cs = results.get(key) or []
        if not cs:
            continue
        ds = [c["diff"] for c in cs]
        print("  %-16s gap from %+.1f to %+.1f, a span of %.1f points"
              % (q, max(ds), min(ds), max(ds) - min(ds)))

    if a.out:
        with io.open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps({"pairing": "goal digest; cross-run throughout",
                                "epoch": EP, "results": results}, indent=2, sort_keys=True))
        print("")
        print("wrote %s" % a.out)
    if a.tex:
        rows = []
        for fam in FAMILIES:
            rows.append("%% GENERATED by scripts/search_contrasts.py --tex -- do not edit.\n")
            rows.append("\\begin{table}[t]\n\\centering\n\\scriptsize\n")
            rows.append("\\caption{%s, on four endpoints, epoch~1, paired by behaviour.}\n" % fam)
            rows.append("\\label{tab:search-%s}\n"
                        % ("rq2" if fam.startswith("RQ2") else
                           ("ladder" if "ladder" in fam else "bank")))
            rows.append("\\begin{tabular}{@{}l@{\\hspace{4pt}}l@{\\hspace{3pt}}r@{\\hspace{3pt}}"
                        "r@{\\hspace{3pt}}r@{\\hspace{3pt}}l@{\\hspace{3pt}}l@{\\hspace{3pt}}"
                        "l@{}}\n\\toprule\n")
            rows.append("\\textbf{Reference} & \\textbf{Quantity} & \\textbf{Ref.} & "
                        "\\textbf{Arm} & \\textbf{$\\Delta$} & \\textbf{95\\% CI} & "
                        "\\textbf{$p$} & \\textbf{$p$ Holm} \\\\\n\\midrule\n")
            for q in QUANTITIES:
                for c in results.get("%s|%s" % (fam, q), []):
                    share = q in _rq3.SHARE_QUANTITIES
                    rows.append("%s & %s & $%.1f$ & $%.1f$ & $%+.1f$ & $[%+.1f,\\ %+.1f]$ & "
                                "$%s$ & $%s$ \\\\\n"
                                % (c["label"], _rq3.QLABEL.get(q, q), c["rate_a"], c["rate_b"],
                                   c["diff"], c["ci"][0], c["ci"][1],
                                   _rq3._ptex(c["p"], floored=share),
                                   _rq3._ptex(c["p_holm"], floored=share)))
            rows.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
        with io.open(a.tex, "w", encoding="utf-8") as f:
            f.write("".join(rows))
        print("wrote %s" % a.tex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
