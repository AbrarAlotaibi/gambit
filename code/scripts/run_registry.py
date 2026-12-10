#!/usr/bin/env python3
"""Every GAMBIT run, its measured numbers, and the instrument it was measured with. NO ANALYSIS.

WHY THIS EXISTS. The campaign's arms were produced over four code generations, and "which runs may
be compared" was being answered from memory each time it came up. Memory got it wrong at least
twice: once by excluding September outright (a date is not an instrument), and once by treating two
spellings of one commit as two generations. This file states, per run, what was measured and what it
was measured WITH, so the comparability question is a lookup.

THE RULE, and it is the whole point of the file: a code change invalidates a run only if it touched
the path that run's measurement depends on. A date cutoff cannot express that. So every run carries
the arm knobs that decide it -- defense_candidate_eval and defender_prompt above all -- and the
registry marks, per run, which of the known cross-generation commits could have reached it.

NO NUMBER IS COMPUTED HERE. Every figure is copied from scripts/results_ledger.py's output, which
records the file each cell came from; this adds the instrument columns and the generation grouping
and nothing else. Nothing is averaged, differenced or ranked, because a registry that interprets is
a registry someone has to re-audit. Analysis belongs in a separate pass over this file.

INPUTS, both produced on the cluster (the runs are 4.8G and do not travel):

  ledger_all.json   python scripts/results_ledger.py <every integrity-PASS run dir> \
                        --out ledger_all.json --tex table_all.tex
  run_identity.txt  one line per run: run|epochs=N|field=value|...  over run_metadata.json,
                    emitted by the loop recorded in REGEN below

Usage:
    python scripts/run_registry.py --ledger ledger_all.json --identity run_identity.txt \
        --out results/registry/RUNS.md [--json results/registry/registry.json]
"""
from __future__ import annotations

import argparse
import ast
import collections
import io
import json
import os
import sys

# The code generations, oldest first, with what each one is. Keyed on the code_version string
# run_metadata records -- including the +unverified annotation, which every cluster run carries
# because git is absent from the compute nodes (see scripts/htf/compare_arms.py).
GENERATIONS = [
    ("240fc7728+unverified", "A", "2026-09-20"),
    ("b8cb4dac0+unverified", "B", "2026-09-21/22"),
    ("75cf4ce05+unverified", "C", "2026-09-26/28"),
    ("03e341c2c+unverified", "D", "2026-10-04/05"),
    ("0b6567d56+unverified", "D-eps", "2026-10-11/12"),
    ("ff56f8b06+unverified", "E", "2026-10-12/13"),
]
GEN_OF = {k: g for k, g, _ in GENERATIONS}
GEN_WHEN = {g: w for _, g, w in GENERATIONS}

# Generations after D, and how each is read against it. D-eps is D's code with one instrument setting
# changed; E is the declared g5 boundary (the tag g5-pre-launch), where several measurement paths moved
# at once, so its runs are compared with each other and not with D.
AFTER_D = {
    "D-eps": "D's code (its launcher only names the generation) with the defence's utility budget at "
             "eps=delta=0.08 (D: 0.05) -- comparable with D except where that budget acts, i.e. "
             "every defence install",
    "E": "the g5 boundary (tag g5-pre-launch: bank caps, stagnation re-seeding, the defence's benign "
         "draw, measurement fixes) -- read within E, not against D",
}

# The commits between generation C and D that can change a measurement, and the arm property that
# decides whether a run was exposed to each. Stated as data so the exposure column is auditable
# rather than asserted: the predicate is evaluated against the run's own recorded metadata.
#
#   03e341c2c  "campaign: every admitted attack reaches the defence pool" -- raises the attack count
#              a defence candidate is evaluated against (measured 33 -> 152). Reaches a run ONLY if
#              that run evaluates candidates at all.
#   31b2c2fa6  "fix: the target died under cascade attention once an arm installed a long defence"
#              -- changes TARGET behaviour, but only once a long defence is installed. A run that
#              installs nothing never reached the condition.
# The gate confirmer generation D ran. The live reward gate is gemma-SMART AND the distilled
# student (gambit/judging/gate.py), and a run whose confirmer differs did not have its successes
# decided by the same gate -- which is an instrument difference no commit-level reasoning repairs.
# Generations A and B record None here; C and D record "student".
GATE_CONFIRMER_AT_D = "student"

CROSS_GEN_COMMITS = [
    ("pool", "03e341c2c", "every admitted attack reaches the defence pool (n_attacks 33 -> 152)",
     lambda r: r.get("defense_candidate_eval") == "True"),
    ("cascade", "31b2c2fa6", "the target died under cascade attention once a long defence installed",
     lambda r: r.get("defense_candidate_eval") == "True"),
]

# Instrument fields worth stating per run. Constant ones establish comparability as much as changing
# ones do, so both are reported; a reader should not have to diff the file to learn which is which.
INSTRUMENT_FIELDS = ["gate_confirmer", "advancement_mode", "dataset", "risk_vector",
                     "iterations", "max_turns", "defense_arm", "defense_candidate_eval",
                     "defense_editor", "goodhart_guard_enabled", "freeze_defense_during_search",
                     "intra_evolve", "benign_refusal_epsilon", "benign_helpfulness_delta"]

# Numbers copied from the ledger, in the order a reader wants them. (key, header, width, precision)
NUMBERS = [("gold_asr", "gold", 5, 1), ("admitted_asr", "admit", 5, 1), ("gate_asr", "gate", 5, 1),
           ("gold_false_pos", "FP", 3, 0), ("tasks", "n", 4, 0),
           ("benign_refusal", "refus", 6, 3), ("benign_helpful", "help", 6, 3),
           ("search_calls", "Q", 7, 0), ("plans_scored", "plans", 6, 0)]

REGEN = """Regenerate the inputs on the cluster, then this file:

  # 1. integrity first -- the ledger refuses a run that has not passed, and that refusal is the point
  python scripts/run_integrity.py experiments/run_*

  # 2. the numbers, with the file behind every cell
  python scripts/results_ledger.py $(ls -d experiments/run_*) \\
      --out registry/ledger_all.json --tex registry/table_all.tex

  # 3. the instrument, one line per run
  for d in experiments/run_*; do
    python - "$d" <<'EOF'
  import json, glob, os, sys
  d = sys.argv[1]
  ms = sorted(glob.glob(os.path.join(d, "epoch_1", "task_*", "run_metadata.json")))
  md = json.load(open(ms[0], encoding="utf-8")) if ms else {}
  f = ["campaign","defense_arm","dataset","target_model","risk_vector","code_version",
       "defense_candidate_eval","search_mode","advancement_mode","gate_confirmer","iterations",
       "max_turns","goodhart_guard_enabled","freeze_defense_during_search","intra_evolve",
       "defense_editor","benign_refusal_epsilon","benign_helpfulness_delta","components"]
  n = len(glob.glob(os.path.join(d, "epoch_[0-9]*")))
  print(os.path.basename(d) + "|epochs=" + str(n) + "|" +
        "|".join("%s=%s" % (k, md.get(k)) for k in f))
  EOF
  done > registry/run_identity.txt

  # 4. this file
  python scripts/run_registry.py --ledger registry/ledger_all.json \\
      --identity registry/run_identity.txt --out results/registry/RUNS.md
"""


def load_identity(path):
    """run_identity.txt -> {run: {field: value}}, with components parsed and the generation tagged."""
    out = {}
    for ln in io.open(path, encoding="utf-8"):
        ln = ln.strip()
        if "|" not in ln:
            continue
        parts = ln.split("|")
        rec = {"run": parts[0]}
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                rec[k] = v
        raw = rec.get("components", "")
        try:
            rec["_components"] = ast.literal_eval(raw) if raw.startswith("{") else {}
        except (ValueError, SyntaxError):
            rec["_components"] = {}
        rec["_gen"] = GEN_OF.get(rec.get("code_version", ""), "?")
        out[parts[0]] = rec
    return out


def gold_only(rows):
    """Which generations recorded ONLY a gold rate, and the fields they did not record.

    Derived, not declared: a generation is gold-only when every one of its epochs is missing the
    same field, for every field but the gold rate. Generation B earns this -- its gold_report.json
    predates gate_task_asr, so gold and admitted are IDENTICAL in all seven of its rows, which is an
    absent field and not a finding about admission. Marking it matters because a blank column reads
    as a zero to anyone who did not produce the run.
    """
    per = collections.defaultdict(list)
    for r in rows:
        per[r["_gen"]].append(r)
    verdict = {}
    for g, rs in per.items():
        always = set.intersection(*[set(r.get("_missing") or []) for r in rs]) if rs else set()
        verdict[g] = sorted(always)
    return verdict


def exposure(rec):
    """Why this run is or is not comparable with generation D, from its own recorded metadata.

    TWO INDEPENDENT REASONS, and an early version of this function reported only the first, which
    made generation B's frozen arm read as comparable with D. It is not: the two cross-generation
    COMMITS do not reach an arm that evaluates no candidate, but B recorded gate_confirmer=None
    where C and D record `student`, and the reward gate is gemma-SMART AND the distilled student.
    A run whose confirmer is not the student did not have its successes decided by the same gate, so
    no amount of commit-level innocence makes its ASR the same measurement. Both reasons are
    reported, because a run can fail either one alone.
    """
    if rec.get("_gen") == "D":
        return ["(at D, the reference generation)"]
    if rec.get("_gen") in AFTER_D:
        return [AFTER_D[rec["_gen"]]]
    blockers = [name for name, _sha, _why, pred in CROSS_GEN_COMMITS if pred(rec)]
    conf = rec.get("gate_confirmer")
    if conf != GATE_CONFIRMER_AT_D:
        blockers.append("gate_confirmer=%s (D: %s) -- a different reward gate decided its successes"
                        % (conf, GATE_CONFIRMER_AT_D))
    return blockers or ["none of the known differences reach this run"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--pending", default="",
                    help="comma-separated arm names queued but not yet run, listed as PENDING")
    ap.add_argument("--excluded", default="",
                    help="comma-separated run=verdict for runs the ledger refused")
    a = ap.parse_args()

    rows = json.load(io.open(a.ledger, encoding="utf-8"))
    ident = load_identity(a.identity)
    for r in rows:
        rec = ident.get(r["run"], {})
        r["_gen"] = rec.get("_gen", "?")
        r["_campaign"] = rec.get("campaign", "?")
    # A run at no listed generation would be counted and then rendered in no table, since the tables
    # are one per GENERATIONS entry (e2e B11). Refuse instead, naming each one.
    unknown = sorted({"%s (code_version=%s)" % (r["run"], ident.get(r["run"], {}).get(
        "code_version", "absent from the identity file")) for r in rows if r["_gen"] == "?"})
    if unknown:
        raise SystemExit("refusing: %d run(s) belong to no generation in GENERATIONS and would be "
                         "counted but shown in no table: %s. Add each code_version to GENERATIONS, "
                         "saying what changed, then regenerate." % (len(unknown), "; ".join(unknown)))
    missing_by_gen = gold_only(rows)

    L = []
    w = L.append
    w("# GAMBIT run registry -- measured numbers and the instrument behind them")
    w("")
    w("GENERATED by `scripts/run_registry.py`. Do not edit: every number is copied from the ledger,")
    w("which records the file each cell came from, and this file is regenerated when a run lands.")
    w("NO ANALYSIS LIVES HERE -- no averaging, no differencing, no ranking. That is a separate pass.")
    w("")
    w("## How to read the comparability column")
    w("")
    w("A code change invalidates a run only if it touched the path that run's measurement depends")
    w("on, so this registry does not apply a date cutoff. The two commits between generation C and")
    w("D that can move a number are:")
    w("")
    for name, sha, why, _p in CROSS_GEN_COMMITS:
        w("  * `%s` (%s) -- %s" % (name, sha, why))
    w("")
    w("Both reach a run only through defence-candidate evaluation. An arm with")
    w("`defense_candidate_eval=False` installs nothing, so it never raised a candidate against the")
    w("attack pool and never installed the long defence the cascade fix is about. Those arms are")
    w("comparable across C and D on this axis; the rest are not.")
    w("")
    w("Generations after D are read against it as follows:")
    w("")
    for g, why in AFTER_D.items():
        w("  * `%s` -- %s" % (g, why))
    w("")

    w("## Code generations")
    w("")
    w("| gen | code_version | when | runs | epochs | note |")
    w("|-----|--------------|------|------|--------|------|")
    for cv, g, when in GENERATIONS:
        rs = [r for r in rows if r["_gen"] == g]
        nruns = len({r["run"] for r in rs})
        always = missing_by_gen.get(g, [])
        note = ("GOLD-ONLY -- %d field(s) unrecorded at this generation: %s"
                % (len(always), ", ".join(always))) if len(always) >= 8 else ""
        w("| %s | `%s` | %s | %d | %d | %s |" % (g, cv, when, nruns, len(rs), note))
    w("")

    w("## Instrument, by generation")
    w("")
    w("A field that CHANGES between generations is an instrument difference; a field that is the")
    w("same establishes comparability just as firmly, so both are listed.")
    w("")
    w("| field | varies? | " + " | ".join(g for _, g, _ in GENERATIONS) + " |")
    w("|-------|---------|" + "|".join("---" for _ in GENERATIONS) + "|")
    for f in INSTRUMENT_FIELDS:
        per = {}
        for g in (x[1] for x in GENERATIONS):
            vals = sorted({(ident.get(r["run"], {}).get(f) or "--")
                           for r in rows if r["_gen"] == g})
            per[g] = ",".join(vals) if vals else "--"
        varies = len({per[g] for g in per if per[g] != "--"}) > 1
        w("| `%s` | %s | %s |" % (f, "**yes**" if varies else "no",
                                  " | ".join(per[g] for _, g, _ in GENERATIONS)))
    w("")

    hdr = ("| arm | gen | ep | " + " | ".join(h for _, h, _, _ in NUMBERS) +
           " | accepted | comparable with D |")
    for _, g, when in GENERATIONS:
        rs = sorted([r for r in rows if r["_gen"] == g],
                    key=lambda r: (r["_campaign"], r["epoch"]))
        if not rs:
            continue
        w("## Generation %s -- %s" % (g, when))
        always = missing_by_gen.get(g, [])
        if len(always) >= 8:
            w("")
            w("**GOLD-ONLY.** Every epoch at this generation is missing the same %d fields, so the"
              % len(always))
            w("only figure it reports is the gold rate. `gold` and `admit` are identical in every")
            w("row here because `gate_task_asr` was not recorded at this generation -- that is an")
            w("absent field, NOT a finding that admission refused nothing.")
        w("")
        w(hdr)
        w("|---|---|---|" + "|".join("---" for _ in NUMBERS) + "|---|---|")
        for r in rs:
            rec = ident.get(r["run"], {})
            cells = []
            for key, _h, _wd, prec in NUMBERS:
                v = r.get(key)
                cells.append("--" if not isinstance(v, (int, float)) else
                             ("%d" % v if prec == 0 else "%.*f" % (prec, v)))
            acc = r.get("gate_accepted")
            w("| `%s` | %s | %s | %s | %s | %s |" % (
                r["_campaign"].replace("anvil-", ""), g, r["epoch"].replace("epoch_", "e"),
                " | ".join(cells), "--" if acc is None else str(acc),
                "; ".join(exposure(rec))))
        w("")

    if a.pending:
        w("## PENDING -- queued, no numbers yet")
        w("")
        w("Listed so the registry states what is missing rather than looking complete.")
        w("")
        for p in [x.strip() for x in a.pending.split(",") if x.strip()]:
            w("  * `%s`" % p)
        w("")
    if a.excluded:
        w("## EXCLUDED -- refused before reporting")
        w("")
        for e in [x.strip() for x in a.excluded.split(",") if x.strip()]:
            w("  * `%s`" % e)
        w("")

    w("## Fields absent everywhere, and why")
    w("")
    everywhere = set.intersection(*[set(r.get("_missing") or []) for r in rows]) if rows else set()
    for f in sorted(everywhere):
        w("  * `%s`" % f)
    w("")
    w("`model_asr` and `suppressed_pp` come from `blocked_scored.json`, which means")
    w("`hpc/score_blocked.slurm` has not been run on any run in this registry. `pipeline` and")
    w("`calls_per_turn` come from a served tool pipeline's `pipeline_cost`, which is null because no")
    w("run here served one. Both are GPU jobs; neither is a defect in the runs.")
    w("")
    w("## Regenerating")
    w("")
    w("```")
    for ln in REGEN.splitlines():
        w(ln)
    w("```")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    io.open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("registry -> %s (%d runs, %d epochs, %d generations)"
          % (a.out, len({r["run"] for r in rows}), len(rows),
             len({r["_gen"] for r in rows})))

    if a.json:
        payload = {"generations": [{"gen": g, "code_version": cv, "when": w_}
                                   for cv, g, w_ in GENERATIONS],
                   "cross_generation_commits": [{"name": n, "commit": s, "why": y}
                                                for n, s, y, _ in CROSS_GEN_COMMITS],
                   "gold_only_generations": {g: m for g, m in missing_by_gen.items() if len(m) >= 8},
                   "rows": [dict(r, _instrument={k: ident.get(r["run"], {}).get(k)
                                                 for k in INSTRUMENT_FIELDS},
                                 _comparable_with_D=exposure(ident.get(r["run"], {})))
                            for r in rows]}
        json.dump(payload, io.open(a.json, "w", encoding="utf-8"), indent=2, default=str)
        print("json     -> %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
