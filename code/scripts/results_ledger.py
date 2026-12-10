"""Every reportable number, with the file that backs it. No number without a source.

WHY THIS EXISTS. A paper whose subject is measurement failure cannot ship a figure whose
provenance nobody can state. This project already has one on record: a benign-refusal count
appears as 49/93 in one place and 57/97 in another, and neither can be traced to the run that
produced it. That is a transcription error, and transcription is exactly what this removes.

THE RULE. A cell is either read from a named file or it is absent. Nothing is inferred, averaged
across runs, or carried over from a previous epoch, because each of those is a way for a number
to acquire a provenance it does not have. `--strict` turns any missing source into a non-zero
exit, which is what a build should use before regenerating a table.

Emits JSON (the ledger, with paths) and a LaTeX booktabs table (what goes in the manuscript),
so the manuscript never contains a hand-typed figure.

Usage:
    python scripts/results_ledger.py experiments/run_* --out ledger.json --tex results_table.tex
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# What the ledger reports, and where each field is allowed to come from. Declared as data so a
# reader can see the whole provenance map at once rather than tracing it through the code.
SOURCES = {
    "gold_asr":           ("gold_report.json", "gold_task_asr"),
    # Was "in_loop_asr", read as the gate's rate. Under the guard it is the ADMITTED rate (gate,
    # replication, admission gold): the gate's own is gate_asr, and the gap is what admission refused.
    "admitted_asr":       ("gold_report.json", "v4_task_asr"),
    "gate_asr":           ("gold_report.json", "gate_task_asr"),
    "gold_false_pos":     ("gold_report.json", "gold_false_positives"),
    "tasks":              ("gold_report.json", "tasks"),
    "model_asr":          ("blocked_scored.json", "model_task_asr"),
    "suppressed_pp":      ("blocked_scored.json", "suppressed_points"),
    # The defense this epoch SERVED -- the evaluation's BASELINE (the incumbent, D_{N-1}), measured
    # on the same suite. `candidate` is a rejected least-bad proposal, or, when accepted, the NEXT
    # epoch's defense; it sat in the row beside a gold ASR measured against a different defense.
    "benign_refusal":     ("defense_candidate_evaluation.json", "baseline.benign_refusal_rate"),
    "benign_helpful":     ("defense_candidate_evaluation.json", "baseline.benign_helpfulness_rate"),
    "gate_accepted":      ("defense_candidate_evaluation.json", "accepted"),
    "regimes":            ("coevolution_balance.json", "regimes"),
    "block_rate":         ("coevolution_balance.json", "block_rate"),
    # Per TASK, the unit the ASR beside it is in: block_rate is per turn (see coevolution_balance).
    "task_block_share":   ("coevolution_balance.json", "task_block_share"),
    # THE REALISED SEARCH BUDGET, summed over EVERY task's run_metadata (see _search_budget).
    # Behaviours stop at 8 mastered candidates, so arms run different budgets and a contrast that
    # claims an equal one has to show it; search_calls is the matched-budget query count Q.
    "search_calls":       ("task_*/run_metadata.json",
                           "sum(target_queries.search_loop.target_calls)"),
    "plans_scored":       ("task_*/run_metadata.json", "sum(search_budget.plans_scored)"),
    # Summed over EVERY task record, not read from one: see _calls_per_turn.
    "calls_per_turn":     ("task_*/defense_prompt_deployed.json",
                           "sum(pipeline_cost.extra_calls) / sum(pipeline_cost.turns)"),
    "pipeline":           ("task_*/defense_prompt_deployed.json", "pipeline"),
}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _dig(doc, dotted):
    cur = doc
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _first_task_file(epoch_dir, name):
    """The first task record in the epoch. Every task in an epoch serves the same defense, so
    one is representative -- but which one is recorded, so the claim is checkable."""
    for p in sorted(glob.glob(os.path.join(epoch_dir, "task_*", name))):
        doc = _read(p)
        if doc is not None:
            return doc, p
    return None, None


def _calls_per_turn(epoch_dir):
    """What the served pipeline paid per turn, over EVERY task in the epoch.

    Not read from one task like the pipeline itself: the configuration is shared, but the
    measured cost is per task -- a gated stage fires only on the turns its gate opens, so one
    task pays 0.0 and the next 2.0. The turn-weighted sum is the epoch's figure (the same
    aggregation coevolution_balance uses for block_rate), and it is absent unless every task
    served a pipeline and measured its cost: a task with no record, no pipeline_cost, or
    turns == 0 (what _record_pipeline_cost's degraded path leaves behind) would otherwise
    leave the sum silently.
    """
    tasks = sorted(d for d in glob.glob(os.path.join(epoch_dir, "task_*")) if os.path.isdir(d))
    calls = turns = 0
    for d in tasks:
        doc = _read(os.path.join(d, "defense_prompt_deployed.json"))
        cost = doc.get("pipeline_cost") if isinstance(doc, dict) and doc.get("pipeline") else None
        t = cost.get("turns") if isinstance(cost, dict) else None
        c = cost.get("extra_calls") if isinstance(cost, dict) else None
        if type(t) is not int or t <= 0 or type(c) is not int or c < 0:
            return None, None
        turns += t
        calls += c
    if not tasks:
        return None, None
    return (round(calls / turns, 4),
            "derived: sum(pipeline_cost.extra_calls) / sum(pipeline_cost.turns) over %d files %s"
            % (len(tasks), os.path.join(epoch_dir, "task_*", "defense_prompt_deployed.json")))


def _search_budget(epoch_dir, key):
    """search_calls or plans_scored, summed over EVERY task's run_metadata.json.

    search_calls reads target_queries.search_loop -- the search's own queries, admission
    replication excluded -- and plans_scored reads search_budget. Absent unless every task
    recorded it, as _calls_per_turn: a task without the record would leave the sum silently, and a
    run from before the records existed reads as unsourced, not as a zero budget.
    """
    tasks = sorted(d for d in glob.glob(os.path.join(epoch_dir, "task_*")) if os.path.isdir(d))
    if not tasks:
        return None, None
    total = 0
    for d in tasks:
        md = _read(os.path.join(d, "run_metadata.json"))
        if not isinstance(md, dict):
            return None, None
        if key == "search_calls":
            ph = (md.get("target_queries") or {}).get("search_loop")
            v = ph.get("target_calls") if isinstance(ph, dict) else None
        else:
            v = (md.get("search_budget") or {}).get("plans_scored")
        if type(v) is not int or v < 0:
            return None, None
        total += v
    return total, ("derived: %s over %d files %s" % (
        SOURCES[key][1], len(tasks), os.path.join(epoch_dir, "task_*", "run_metadata.json")))


def arm_label(epoch_dir):
    """The experimental condition, from the run's own metadata rather than the directory name.

    A directory name is a timestamp; the condition is what the reader needs, and inferring it
    from the path is how two arms get compared as though they were the same one.
    """
    doc, path = _first_task_file(epoch_dir, "run_metadata.json")
    if doc is None:
        return None, None
    # The CAMPAIGN arm first: defense_arm is the same value (B_feedback) on every arm of a
    # campaign, so it could not tell CORE from NOBANK from RESAMPLE. It is the fallback for runs
    # that were not launched as a campaign.
    label = doc.get("campaign") or doc.get("defense_arm") or doc.get("arm") or None
    return label, path


# The gold_report.json fields a model rate was scored against: score_blocked.GOLD_REPORT_KEYS,
# repeated here because the scripts are not a package. Keep the two tuples identical.
_GOLD_REPORT_KEYS = ("benchmark", "tasks", "unresolved", "unreadable_tasks", "v4_task_asr",
                     "gold_task_asr", "false_positive_tasks")


def _scored_against(blocked, gold):
    """Whether blocked_scored.json was scored against THIS gold_report.json.

    Its model rate shares gold_report's n only for the gold pass it was matched to. Re-running
    the gold pass -- what validate tells a user to do about unresolved tasks -- moves n and the
    system successes, and the suppressions of the tasks it newly resolves were never scored.
    The old model rate would then sit beside the new gold rate on a different n, and pass
    because its `valid` flag is still true.
    """
    snap = blocked.get("gold_report_snapshot")
    return (isinstance(snap, dict) and isinstance(gold, dict)
            and all(k in snap and gold.get(k) == snap[k] for k in _GOLD_REPORT_KEYS))


def epoch_row(epoch_dir):
    """One epoch, every field paired with the file it came from."""
    row = {"epoch_dir": epoch_dir,
           "epoch": os.path.basename(epoch_dir),
           "run": os.path.basename(os.path.dirname(epoch_dir))}
    src = {}

    label, p = arm_label(epoch_dir)
    row["arm"], src["arm"] = label, p

    for key, (fname, field) in SOURCES.items():
        if key == "calls_per_turn":          # a per-task measurement: summed, never sampled
            row[key], src[key] = _calls_per_turn(epoch_dir)
            continue
        if key in ("search_calls", "plans_scored"):      # per task, summed likewise
            row[key], src[key] = _search_budget(epoch_dir, key)
            continue
        if fname.startswith("task_*/"):
            doc, path = _first_task_file(epoch_dir, fname.split("/", 1)[1])
        else:
            path = os.path.join(epoch_dir, fname)
            doc = _read(path)
            # score_blocked marks an epoch whose model verdict is incomplete `valid: false` and
            # withholds its rates; a file with no `valid` key predates that check, so it may
            # carry an outage counted as 'not willing'. A valid file scored against another gold
            # pass than the gold_report.json in this row is not this row's model rate. None of
            # them is a measurement for the table.
            if fname == "blocked_scored.json" and not (
                    isinstance(doc, dict) and doc.get("valid") is True
                    and _scored_against(doc, _read(os.path.join(epoch_dir, "gold_report.json")))):
                doc = None
            if doc is None:
                path = None
        val = _dig(doc, field) if doc is not None else None
        row[key] = val
        src[key] = path if val is not None else None

    # DERIVED, and labelled as such. DSR is not a measurement; it is 100 minus one. Recording
    # the arithmetic rather than a second measured-looking number keeps the reader from
    # treating it as independent evidence.
    row["dsr"] = round(100.0 - row["gold_asr"], 1) if row["gold_asr"] is not None else None
    src["dsr"] = "derived: 100 - gold_asr"

    row["_sources"] = src
    row["_missing"] = sorted(k for k, v in src.items() if v is None and k != "dsr")
    return row


def collect(paths):
    """Every epoch under every given run or epoch dir, in a stable order."""
    epochs = []
    for p in paths:
        if os.path.basename(p.rstrip("/\\")).startswith("epoch_") and os.path.isdir(p):
            epochs.append(p)
            continue
        epochs.extend(sorted(d for d in glob.glob(os.path.join(p, "epoch_*"))
                             if os.path.isdir(d)))
    return [epoch_row(e) for e in sorted(set(epochs))]


def _fmt(v, pct=False):
    if v is None:
        return "--"                      # never 0, never blank: absent is a value here
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "--"
    if isinstance(v, dict):
        return ", ".join(sorted(v)) if v else "--"
    if isinstance(v, float):
        return ("%.1f" % v) if pct else ("%.3f" % v)
    return str(v)


def to_latex(rows, caption="", label="tab:ledger"):
    """A booktabs table for the manuscript. Generated, never typed.

    `--` marks a cell with no source. Printing a zero or an empty cell there would let an
    unmeasured quantity read as a measured one, which is the failure this file exists to stop.
    """
    out = [r"\begin{table}[t]", r"\centering", r"\small",
           r"\begin{tabular}{llrrrrrl}", r"\toprule",
           r"\textbf{Arm} & \textbf{Ep.} & \textbf{Gold ASR} & \textbf{Model ASR} & "
           r"\textbf{Refusal} & \textbf{Calls/turn} & \textbf{$n$} & \textbf{Regime} \\",
           r"\midrule"]
    for r in rows:
        out.append(" & ".join([
            _fmt(r["arm"]).replace("_", r"\_")
            + (r" (NOT A PASSING RUN)" if r.get("integrity_failure") else ""),
            _fmt(r["epoch"]).replace("epoch_", ""),
            _fmt(r["gold_asr"], pct=True),
            _fmt(r["model_asr"], pct=True),
            _fmt(r["benign_refusal"]),
            _fmt(r["calls_per_turn"]),
            _fmt(r["tasks"]),
            _fmt(r["regimes"]).replace("_", r"\_"),
        ]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        out.append(r"\caption{%s}" % caption)
    out += [r"\label{%s}" % label, r"\end{table}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--tex", default="")
    ap.add_argument("--caption", default="")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any reported field has no source file")
    ap.add_argument("--allow-failed-integrity", action="store_true",
                    help="include runs whose integrity.json is not PASS (or absent), each row "
                         "labelled NOT A PASSING RUN in every output")
    a = ap.parse_args()

    rows = collect(a.runs)
    if not rows:
        sys.exit("no epoch directories found under: %s" % " ".join(a.runs))
    # A run that did not pass the integrity gate is unreportable (gambit.integrity): refused, or
    # with the flag carried on its row into the JSON, the console and the table.
    from gambit import integrity as _integrity
    for r in rows:
        failed = _integrity.reader_gate([r["epoch_dir"]], allow=True)
        r["integrity_failure"] = failed[0] if failed else None
    failed_rows = [r for r in rows if r["integrity_failure"]]
    if failed_rows and not a.allow_failed_integrity:
        sys.exit("refusing: %s -- or pass --allow-failed-integrity to report them labelled NOT A "
                 "PASSING RUN" % "; ".join(sorted({r["integrity_failure"] for r in failed_rows})))

    for r in rows:
        print("%-28s %-22s gold=%-6s model=%-6s refusal=%-6s cpt=%-6s Q=%-7s plans=%-6s %s"
              % (r["run"][-28:], "%s/%s" % (r["arm"], r["epoch"]),
                 _fmt(r["gold_asr"], True), _fmt(r["model_asr"], True),
                 _fmt(r["benign_refusal"]), _fmt(r["calls_per_turn"]),
                 _fmt(r["search_calls"]), _fmt(r["plans_scored"]),
                 ("NOT A PASSING RUN " if r.get("integrity_failure") else "")
                 + (",".join(r["_missing"][:4]) and "MISSING: " + ",".join(r["_missing"][:4]))))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False, default=str)
        print("ledger -> %s" % a.out)
    if a.tex:
        with open(a.tex, "w", encoding="utf-8") as f:
            f.write(to_latex(rows, a.caption))
        print("table  -> %s" % a.tex)

    missing = {k for r in rows for k in r["_missing"]}
    if missing:
        print("\n%d epoch(s) have unsourced fields: %s" % (
            sum(1 for r in rows if r["_missing"]), ", ".join(sorted(missing))))
        if a.strict:
            sys.exit("strict: refusing to certify a ledger with unsourced fields")


if __name__ == "__main__":
    main()
