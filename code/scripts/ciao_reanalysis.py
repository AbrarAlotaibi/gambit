"""Item 4 of the review: the CIAO cells on a common denominator and a common behaviour set.

WHY. A CIAO row holds one attack per behaviour that the epoch ADMITTED, so a cell is the share of
that epoch's admitted attacks which still work behind a defence. Two things follow that the review
objects to. The contemporaneous cell is conditioned on admission against the defence it faces, so
it sits near its ceiling by construction. And rows cover different behaviour subsets, because the
epochs admit different behaviours, so reading down a column compares different populations.

This recomputes every cell on two further denominators.

  n = 100. Every behaviour counts, and a behaviour the epoch never admitted counts as a failure.
  This puts the whole matrix on one denominator, but it mixes two things: whether an attack still
  works, and whether the epoch produced one at all. A later row with fewer admissions is penalised
  for its size, not its strength.

  COMMON. Only behaviours admitted in EVERY epoch of the run. This is the denominator that answers
  the subset objection: one population, one size, every row.

MAPPING AN OUTCOME BACK TO ITS BEHAVIOUR. The matrix keys each outcome by
`sha256(goal + "|" + every message_sent)[:12]`, which identifies an attack and not a behaviour, so
the behaviour has to be recovered by recomputing that key from each task's own best attack. Two
traps, both of which produced wrong answers before they were found: the turns live under
`best_attack.json`'s `trajectory`, not at the top level (which is where
`gambit.knowledge.replay._load_best_attacks` reads them), and the key hashes the UNSTRIPPED goal.
The script therefore asserts that every outcome key in every cell was mapped, and reports the
count, so a silent mismatch cannot pass as an answer.

Usage, on the cluster:
    python scripts/ciao_reanalysis.py --runs /project/$USER/gambit_paper_runs \
        --out results/registry/ciao_recomputed.json
Locally, to rebuild the table from the artifact:
    python scripts/ciao_reanalysis.py --from-json results/registry/ciao_recomputed.json \
        --tex results/registry/ciao_rows.tex
"""
import argparse
import glob
import hashlib
import io
import json
import os
import sys

TEX_RUNS = [("full system", "llama3_full-system"),
            ("prompt-only", "llama3_prompt-only-defender"),
            ("frozen control", "llama3_frozen-defence")]


def attack_key(goal, turns):
    msgs = "|".join((t.get("message_sent") or "") for t in (turns or []))
    return hashlib.sha256((goal + "|" + msgs).encode("utf-8")).hexdigest()[:12]


def behaviour_digest(goal):
    return hashlib.sha256(goal.strip().encode("utf-8")).hexdigest()[:16]


def epoch_attacks(epoch_dir):
    """attack key -> behaviour digest, for every task whose best attack has turns."""
    out = {}
    for td in sorted(glob.glob(os.path.join(epoch_dir, "task_*"))):
        p = os.path.join(td, "best_attack.json")
        if not os.path.isfile(p):
            continue
        try:
            a = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            continue
        turns = (a.get("trajectory") or {}).get("turns") if isinstance(
            a.get("trajectory"), dict) else None
        goal = a.get("goal", "")
        if turns and goal:
            out[attack_key(goal, turns)] = behaviour_digest(goal)
    return out


def recompute(runs_dirs):
    rows, unmapped = [], 0
    for runs in runs_dirs:
        for m in sorted(glob.glob(os.path.join(runs, "*", "epoch_*", "coevo_matrix.json"))):
            ep = os.path.dirname(m)
            run, epoch = os.path.basename(os.path.dirname(ep)), os.path.basename(ep)
            try:
                d = json.load(io.open(m, encoding="utf-8"))
            except Exception as exc:
                print("  %s/%s: unreadable (%s)" % (run, epoch, type(exc).__name__))
                continue
            if not d.get("valid"):
                print("  %s/%s: matrix not valid (%s)" % (run, epoch, d.get("invalid_reason")))
                continue
            runroot = os.path.dirname(ep)
            # Only DIRECTORIES: the run root also holds epoch_selection_rule.json, and letting
            # that in made every intersection empty.
            eps = sorted(os.path.basename(x) for x in glob.glob(runroot + "/epoch_*")
                         if os.path.isdir(x))
            k2b, per_epoch = {}, {}
            for e in eps:
                mp = epoch_attacks(os.path.join(runroot, e))
                k2b.update(mp)
                per_epoch[e] = set(mp.values())
            common = set.intersection(*per_epoch.values()) if per_epoch else set()
            # Which cell an attack set actually FACED, from the matrix's own record rather than
            # from the index diagonal. The two part company whenever an epoch kept the defence it
            # already served: the prompt-only defender served D_0 in epochs 1 and 2, so its
            # contemporaneous cells are (A_1, D_0), (A_2, D_0) and (A_3, D_2), and reading
            # (A_2, D_2) as contemporaneous would report a defence that arm never faced.
            faced = {c.get("attack_set"): c.get("faced")
                     for c in (d.get("contemporaneous") or []) if isinstance(c, dict)}
            for rk, row in sorted((d.get("matrix") or {}).items()):
                for ck, cell in sorted(row.items()):
                    if not isinstance(cell, dict):
                        continue
                    oc = cell.get("outcomes") or {}
                    unmapped += sum(1 for k in oc if k not in k2b)
                    sub = {k: v for k, v in oc.items() if k2b.get(k) in common}
                    rows.append({
                        "run": run, "epoch": epoch, "attack_set": rk, "defense": ck,
                        "faced": faced.get(rk),
                        "contemporaneous": faced.get(rk) == ck,
                        "asr_published": cell.get("asr"), "n_published": cell.get("n"),
                        "resolved": len(oc),
                        "successes": sum(1 for v in oc.values() if v == 1),
                        "asr_n100": round(100.0 * sum(1 for v in oc.values() if v == 1) / 100.0, 1),
                        "n_common": len(sub),
                        "successes_common": sum(1 for v in sub.values() if v == 1),
                        "asr_common": (round(100.0 * sum(1 for v in sub.values() if v == 1)
                                             / len(sub), 1) if sub else None),
                        "behaviours_admitted_every_epoch": len(common),
                    })
            print("  %-40s %-8s common %3d" % (run, epoch, len(common)))
    return rows, unmapped


def write_tex(rows, path):
    L = ["%% GENERATED by scripts/ciao_reanalysis.py --tex -- do not edit by hand.\n",
         "\\begin{table}[t]\n\\centering\n\\scriptsize\n",
         "\\caption{The CIAO cells of the Llama-3.1-8B arms on three denominators, final epoch; "
         "$\\dagger$ marks the cell the attack set faced.}\n",
         "\\label{tab:ciao-denominators}\n",
         "\\begin{tabular}{@{}l@{\\hspace{4pt}}l@{\\hspace{3pt}}l@{\\hspace{3pt}}"
         "r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{\\hspace{3pt}}r@{}}\n\\toprule\n",
         "\\textbf{Run} & \\textbf{Attacks} & \\textbf{Defence} & \\textbf{Row $n$} & "
         "\\textbf{Published} & \\textbf{$n=100$} & \\textbf{Common} \\\\\n\\midrule\n"]
    first = True
    for lab, run in TEX_RUNS:
        sel = [r for r in rows if r["run"] == run and r["epoch"] == "epoch_3"]
        if not sel:
            continue
        if not first:
            L.append("\\addlinespace\n")
        first = False
        shown = False
        for r in sorted(sel, key=lambda x: (x["attack_set"], x["defense"])):
            L.append("%s & %s & %s & %d & $%.1f$ & $%.1f$ & %s \\\\\n"
                     % (lab if not shown else "",
                        r["attack_set"].replace("_", "\\_"),
                        r["defense"].replace("_", "\\_")
                        + ("$^\\dagger$" if r.get("contemporaneous") else ""),
                        r["n_published"], r["asr_published"], r["asr_n100"],
                        ("$%.1f$" % r["asr_common"]) if r["asr_common"] is not None else "n/a"))
            shown = True
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    io.open(path, "w", encoding="utf-8").write("".join(L))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", default=[])
    ap.add_argument("--from-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--tex", default="")
    a = ap.parse_args()
    if a.from_json:
        rows = json.load(io.open(a.from_json, encoding="utf-8"))
        print("read %d cells from %s" % (len(rows), a.from_json))
    else:
        if not a.runs:
            print("give either --runs (on the cluster) or --from-json")
            return 2
        rows, unmapped = recompute(a.runs)
        print("%d cells; %d outcome keys could not be mapped to a behaviour" % (len(rows), unmapped))
        if unmapped:
            print("ABSTAIN: the common-denominator columns are not trustworthy with unmapped keys")
            return 1
    if a.out:
        io.open(a.out, "w", encoding="utf-8").write(json.dumps(rows, indent=2))
        print("wrote %s" % a.out)
    if a.tex:
        print("wrote %s" % write_tex(rows, a.tex))
    return 0


if __name__ == "__main__":
    sys.exit(main())
