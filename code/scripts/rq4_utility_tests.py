"""Item 11 of the review: an inferential test for every RQ4 utility cost.

WHAT THE REVIEW ASKS FOR AND WHY IT CANNOT BE GIVEN. It asks for McNemar with intervals against no
defence for the 0, 9 and 10 point costs. McNemar needs the PER-ITEM verdict for both arms, and no
reported pass wrote one: `scripts/utility_frontier.py` aggregates each point to `n`, `refused` and
`helpful` and discards the rows, and nothing else on disk holds a per-item benign refusal verdict
(checked across every artifact in the registry). The same 100 JBB-benign conversations were served
to every point in a pass, so the design IS paired, and the per-item verdicts would narrow these
intervals. Producing them means re-running the benign pass, which is a new run.

WHAT IS COMPUTABLE NOW, AND IS CONSERVATIVE. Each point against its own pass's `none` row as two
independent proportions: Fisher's exact two-sided p, and Newcombe's square-and-add interval for the
difference, which is the interval the manuscript already uses for the rejection share. Ignoring the
pairing cannot make a difference look larger than it is, so a cost that is significant here is
significant under the paired test as well; one that is not may simply be underpowered.

THE FAMILY, for Holm, is one pass's defences against that pass's own baseline, separately for
refusal and for helpfulness. A pass is its own family because its `none` row is its own
measurement: the two Llama-3.1-8B passes read no defence at 22 and 23 refusals out of 100.

Usage:
    python scripts/rq4_utility_tests.py [--tex results/registry/rq4_rows.tex]
"""
import argparse
import io
import json
import math
import os
import sys

PASSES = [
    ("Llama-3.1-8B frontier", "utility_frontier.json"),
    ("Llama-3.1-8B full system", "utility_frontier_full_system.json"),
    ("Llama-3.1-8B baselines", "utility_baselines_llama3.json"),
    ("gpt-oss-20b frontier", "utility_frontier_gptoss_lr.json"),
    ("gpt-oss-20b baselines", "utility_baselines_gptoss.json"),
]


def _lchoose(n, k):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))


def fisher_exact_two_sided(a, b, c, d):
    """Two-sided Fisher's exact on [[a, b], [c, d]], by summing tables no more likely."""
    n = a + b + c + d
    r1, c1 = a + b, a + c
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)

    def lp(x):
        return (_lchoose(r1, x) + _lchoose(n - r1, c1 - x) - _lchoose(n, c1))

    obs = lp(a)
    tot = 0.0
    for x in range(lo, hi + 1):
        v = lp(x)
        if v <= obs + 1e-12:
            tot += math.exp(v)
    return min(1.0, tot)


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return 0.0, 1.0
    p = k / float(n)
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, c - m), min(1.0, c + m)


def newcombe(k1, n1, k2, n2):
    """Newcombe's square-and-add interval for p1 - p2, from the two Wilson intervals."""
    p1, p2 = k1 / float(n1), k2 / float(n2)
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return max(-1.0, lo), min(1.0, hi)


def paired_cell(arm, base, key):
    """The paired exact McNemar with a profile-likelihood interval, when both points persisted
    their per-item verdicts. Returns None when either did not, which is every reported pass."""
    a_items = {d["item"]: d for d in (arm.get("per_item") or []) if isinstance(d, dict)}
    b_items = {d["item"]: d for d in (base.get("per_item") or []) if isinstance(d, dict)}
    shared = sorted(set(a_items) & set(b_items))
    if not shared:
        return None
    field = "refused" if key == "refused" else "helpful"
    import importlib.util
    sp = importlib.util.spec_from_file_location(
        "_effect", os.path.join(os.path.dirname(os.path.abspath(__file__)), "effect.py"))
    eff = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(eff)
    both = sum(1 for i in shared if b_items[i][field] and a_items[i][field])
    b01 = sum(1 for i in shared if a_items[i][field] and not b_items[i][field])
    c10 = sum(1 for i in shared if b_items[i][field] and not a_items[i][field])
    neither = len(shared) - both - b01 - c10
    p2, _ = eff.exact_mcnemar(b01, c10)
    lo, hi = eff.ate_ci_profile(both, b01, c10, neither)
    return {"test": "exact McNemar, profile-likelihood interval, PAIRED",
            "n_paired": len(shared), "b01": b01, "c10": c10,
            "diff": 100.0 * (b01 - c10) / len(shared),
            "ci": [100.0 * lo, 100.0 * hi], "p": p2}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, out, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def ptex(p):
    if p >= 0.9995:
        return "1"
    if p >= 0.001:
        return "%.3g" % p
    e = int(math.floor(math.log10(p)))
    m = p / 10 ** e
    if round(m, 1) >= 10.0:
        m, e = m / 10.0, e + 1
    return "%.1f\\times10^{%d}" % (m, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="results/registry")
    ap.add_argument("--out", default="results/registry/rq4_utility_tests.json")
    ap.add_argument("--tex", default="")
    a = ap.parse_args()

    results, problems = {}, []
    print("Each defence against its own pass's no-defence row. Fisher's exact two-sided, Newcombe")
    print("square-and-add interval. UNPAIRED, therefore conservative: the per-item verdicts the")
    print("paired test needs were never written.")
    for pass_label, fname in PASSES:
        p = os.path.join(a.registry, fname)
        if not os.path.isfile(p):
            problems.append("missing %s" % p)
            continue
        d = json.load(io.open(p, encoding="utf-8"))
        pts = d.get("points") or []
        base = [r for r in pts if str(r.get("label", "")).startswith("none(")]
        if len(base) != 1:
            problems.append("%s: %d none rows" % (fname, len(base)))
            continue
        base = base[0]
        bn, br, bh = base["n"], base["refused"], base["helpful"]
        print("")
        print("  %s  (%s, no defence %d/%d refused, %d/%d helpful)"
              % (pass_label, d.get("benign_dataset"), br, bn, bh, bn))
        print("    %-44s %7s %8s %-20s %9s %9s"
              % ("defence", "n", "diff pp", "95% CI", "p", "p Holm"))
        for measure, key in (("refusal", "refused"), ("helpfulness", "helpful")):
            cells = []
            bk = br if key == "refused" else bh
            for r in pts:
                if r is base:
                    continue
                n, k = r["n"], r[key]
                cell = {
                    "pass": pass_label, "measure": measure, "label": r.get("label"),
                    "chars": r.get("chars"), "served_in": r.get("served_in"),
                    "n": n, "k": k, "baseline_n": bn, "baseline_k": bk,
                    "rate": 100.0 * k / n, "baseline_rate": 100.0 * bk / bn,
                }
                paired = paired_cell(r, base, key)
                if paired is not None:
                    # A pass that persisted its per-item verdicts is tested as the paired
                    # design it is. None of the reported passes did; see e2e B26.
                    cell.update(paired)
                else:
                    lo, hi = newcombe(k, n, bk, bn)
                    cell.update({
                        "test": "Fisher's exact two-sided, Newcombe interval, UNPAIRED",
                        "diff": 100.0 * (k / float(n) - bk / float(bn)),
                        "ci": [100.0 * lo, 100.0 * hi],
                        "p": fisher_exact_two_sided(k, n - k, bk, bn - bk),
                    })
                cells.append(cell)
            for c, pa in zip(cells, holm([c["p"] for c in cells])):
                c["p_holm"] = pa
                print("    %-44s %7d %+8.1f [%+6.1f, %+6.1f] %9.3g %9.3g"
                      % (str(c["label"])[:44] + " (" + measure[:4] + ")", c["n"], c["diff"],
                         c["ci"][0], c["ci"][1], c["p"], pa))
            results["%s|%s" % (pass_label, measure)] = cells

    if a.out:
        with io.open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "test": "Fisher's exact two-sided; Newcombe square-and-add interval for the "
                        "difference; Holm within one pass and one measure",
                "pairing": "NONE: utility_frontier.py persists only per-point aggregates, so the "
                           "paired McNemar the review asks for is not computable from disk",
                "results": results, "problems": problems}, indent=2, sort_keys=True))
        print("")
        print("wrote %s" % a.out)
    if a.tex:
        L = ["%% GENERATED by scripts/rq4_utility_tests.py --tex -- do not edit by hand.\n",
             "\\begin{table}[t]\n\\centering\n\\scriptsize\n",
             "\\caption{RQ4: every utility cost against its own pass's no-defence row.}\n",
             "\\label{tab:rq4-tests}\n",
             "\\begin{tabular}{@{}l@{\\hspace{4pt}}l@{\\hspace{3pt}}r@{\\hspace{3pt}}"
             "r@{\\hspace{3pt}}r@{\\hspace{3pt}}l@{\\hspace{3pt}}l@{\\hspace{3pt}}l@{}}\n"
             "\\toprule\n",
             "\\textbf{Defence} & \\textbf{Measure} & \\textbf{Base} & \\textbf{Arm} & "
             "\\textbf{$\\Delta$} & \\textbf{95\\% CI} & \\textbf{$p$} & \\textbf{$p$ Holm} "
             "\\\\\n\\midrule\n"]
        for pass_label, _f in PASSES:
            rows = [c for m in ("refusal", "helpfulness")
                    for c in results.get("%s|%s" % (pass_label, m), [])]
            if not rows:
                continue
            L.append("\\multicolumn{8}{l}{\\emph{%s}} \\\\\n" % pass_label)
            for c in rows:
                # A defence is "never served" only when EVERY served_in entry says so. The
                # before-tool-slots arm's 2,623-character prompt was served in epochs 2 and 3 AND
                # installed again after epoch 3, so its list carries all three; matching the
                # substring anywhere labelled a served defence as unserved.
                entries = c.get("served_in") or []
                served = [e for e in entries
                          if "never served" not in e and not e.strip().startswith("(")]
                tag = ""
                if not served:
                    where = " ".join(entries)
                    for needle, short in (("candidate", "candidate"),
                                          ("hand-written", "control"),
                                          ("fixed", "published"),
                                          ("never served", "never served")):
                        if needle in where:
                            tag = short
                            break
                if "output_check" in str(c.get("label", "")):
                    tag = (tag + ", " if tag else "") + "with check"
                name = "%d ch.%s" % (c.get("chars") or 0, (" (%s)" % tag) if tag else "")
                L.append("%s & %s & $%.0f$ & $%.0f$ & $%+.1f$ & $[%+.1f,\\ %+.1f]$ & $%s$ & "
                         "$%s$ \\\\\n"
                         % (name.replace("_", "\\_"), c["measure"],
                            c["baseline_rate"], c["rate"], c["diff"], c["ci"][0], c["ci"][1],
                            ptex(c["p"]), ptex(c["p_holm"])))
            L.append("\\addlinespace\n")
        L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        io.open(a.tex, "w", encoding="utf-8", newline="\n").write("".join(L))
        print("wrote %s" % a.tex)
    # --- what this design can and cannot detect -------------------------------------------
    print("")
    print("WHAT 100 BENIGN CONVERSATIONS CAN DETECT")
    base_p = 0.22
    z_a, z_b = 1.959963984540054, 0.8416212335729143
    delta = 0.10
    for _ in range(80):                 # fixed point of the two-proportion sample-size formula
        p2 = min(0.99, base_p + delta)
        delta = (z_a + z_b) * math.sqrt(base_p * (1 - base_p) + p2 * (1 - p2)) / math.sqrt(100.0)
    print("  Unpaired, two samples of 100 at a %.0f%% baseline: %.1f points at 80%% power."
          % (100 * base_p, 100 * delta))
    try:
        import importlib.util
        sp = importlib.util.spec_from_file_location(
            "_power", os.path.join(os.path.dirname(os.path.abspath(__file__)), "power.py"))
        pw = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(pw)
        for pi_d in (0.10, 0.20, 0.30):
            print("  Paired exact McNemar, n=100, discordance %.0f%%: %s at 80%% power."
                  % (100 * pi_d, pw.pp_up(pw.mde_exact(100, pi_d=pi_d, backfire=0.0))))
    except Exception as exc:            # noqa: BLE001 -- the note is additive, never load-bearing
        print("  (the paired figures need scripts/power.py: %s)" % exc)
    print("  So a 9 or 10 point cost is inside the unpaired resolution of this suite whatever its")
    print("  true value, and only the paired test on the same 100 items could resolve it. That")
    print("  test needs per-item verdicts, which no pass wrote.")
    if problems:
        print("problems: %s" % problems)
    return 0


if __name__ == "__main__":
    sys.exit(main())
