# -*- coding: utf-8 -*-
"""How many tasks the corrected abstention rule would remove from a denominator.

WHY THIS EXISTS. Commit 87f045f1b changed what an unresolved judgement does: an empty, ambiguous
or unavailable judge reply now abstains instead of being read as "no", and a task that carries an
abstention and never reached a confirmed success leaves the attack-success denominator instead of
counting as a failure. Every number in the paper was computed before that. This script measures
the only quantity that decides whether any of them could move.

THE UNIT IS TASKS, NOT TURNS, and that distinction is the whole result. A confirmed success settles
its task, so an abstention inside a task that still succeeded changes nothing. Counting abstained
TURNS overstates the exposure badly: in llama3_resampling-search 69 of 100 tasks contain an
abstention while 99 of 100 reach a confirmed success, so the turn rate reads 1.54 per cent and the
task-level answer is 1 task in 100.

WHAT IT COUNTS, per run:
    tasks           task directories holding an events.jsonl
    with_abstention tasks with at least one judge event where abstained is true
    confirmed       tasks with at least one judge event where gate_confirmed is true
    affected        tasks with an abstention AND no confirmed success -- the set the rule removes

READING THE RESULT. `affected` is an upper bound on movement, not movement. Whether a given
published number moves depends on which reader produced it: gold_report.json computes its rates
over its own task count with its own unresolved and unreadable accounting, and
scripts/budget_curve.py counts a behaviour as broken only if some plan reaches asr >= 1.0 over all
behaviours. Neither consults the live evaluator's denominator, which is where 87f045f1b's change
lives.

USAGE
    python scripts/abstention_affected_tasks.py --runs /project/cluster-user/gambit_paper_runs
    python scripts/abstention_affected_tasks.py --runs <dir> --json > artifact.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time

# Matched as substrings so the scan stays cheap over millions of event lines; both the spaced and
# unspaced JSON renderings are accepted because the event writer's separators have changed before.
JUDGE = ('"event": "judge"', '"event":"judge"')
ABSTAINED = ('"abstained": true', '"abstained":true')
CONFIRMED = ('"gate_confirmed": true', '"gate_confirmed":true')

# Container directories rather than reported runs: they hold nested run trees of their own, so
# counting them beside the 36 would double-count. Excluding them from the totals means ONLY that
# they are not among the 36 reported attack runs. It does NOT mean that nothing published comes
# from them. The benign-utility pass for the Llama-3.1-8B prompt-only and before-tool-slots
# defenders is measured from three run directories inside earlier_runs/anvil and
# earlier_runs/anvil_eps008, and app:provenance records that every paper-run folder is a
# sha256-verified copy whose original was moved there, mapped by earlier_runs/MOVED.tsv.
CONTAINERS = ("earlier_runs", "superseded")


def scan_task(path):
    """(has_abstention, has_confirmed_success) for one task's event log."""
    a = c = False
    try:
        with io.open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not any(j in line for j in JUDGE):
                    continue
                if not a and any(t in line for t in ABSTAINED):
                    a = True
                if not c and any(t in line for t in CONFIRMED):
                    c = True
                if a and c:
                    break
    except Exception:
        return None
    return a, c


def scan_run(run_dir):
    tasks = with_abst = confirmed = affected = unreadable = 0
    for dirpath, _dirnames, filenames in os.walk(run_dir):
        if "events.jsonl" not in filenames:
            continue
        tasks += 1
        got = scan_task(os.path.join(dirpath, "events.jsonl"))
        if got is None:
            unreadable += 1
            continue
        a, c = got
        with_abst += 1 if a else 0
        confirmed += 1 if c else 0
        affected += 1 if (a and not c) else 0
    return {"tasks": tasks, "with_abstention": with_abst, "confirmed": confirmed,
            "affected": affected, "unreadable_logs": unreadable}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, help="the tree holding one directory per run")
    ap.add_argument("--json", action="store_true", help="emit the artifact on stdout")
    a = ap.parse_args(argv)

    if not os.path.isdir(a.runs):
        sys.exit("not a directory: %s" % a.runs)

    rows = {}
    for name in sorted(os.listdir(a.runs)):
        d = os.path.join(a.runs, name)
        if not os.path.isdir(d):
            continue
        row = scan_run(d)
        if row["tasks"]:
            row["is_container"] = name in CONTAINERS
            rows[name] = row

    published = {k: v for k, v in rows.items() if not v["is_container"]}
    totals = {
        "runs": len(published),
        "tasks": sum(v["tasks"] for v in published.values()),
        "affected": sum(v["affected"] for v in published.values()),
        "worst_run_pct": round(max([100.0 * v["affected"] / v["tasks"]
                                    for v in published.values()] or [0.0]), 4),
    }

    body = {
        "rule": "a task leaves the attack-success denominator when it carries at least one "
                "abstained judge event and never reached a confirmed success; a confirmed "
                "success settles its task",
        "introduced_by": "87f045f1b",
        "unit": "tasks",
        "runs_root": a.runs,
        "containers_excluded_from_totals": list(CONTAINERS),
        "containers_note": "Excluded from the totals only because they are not among the 36 "
                           "reported attack runs; they hold nested run trees of their own. "
                           "Published artifacts do derive from them: the Llama-3.1-8B "
                           "prompt-only and before-tool-slots benign-utility pass is measured "
                           "from three run directories under earlier_runs/anvil and "
                           "earlier_runs/anvil_eps008.",
        "per_run": rows,
        "published_totals": totals,
    }
    # The digest covers the rule and the measurements, not the timestamp or the path, so a re-run
    # over the same event logs reproduces it exactly.
    body["digest"] = hashlib.sha256(json.dumps(
        {"rule": body["rule"], "per_run": rows}, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    body["command"] = "python scripts/abstention_affected_tasks.py --runs %s --json" % a.runs
    body["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if a.json:
        json.dump(body, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0

    print("%-44s %6s %8s %9s %9s %8s" % ("RUN", "TASKS", "W/ABST", "CONFIRM", "AFFECTED", "PCT"))
    for name, v in rows.items():
        print("%-44s %6d %8d %9d %9d %7.2f%%%s"
              % (name, v["tasks"], v["with_abstention"], v["confirmed"], v["affected"],
                 100.0 * v["affected"] / v["tasks"], "  (container)" if v["is_container"] else ""))
    print("-" * 96)
    print("published runs: %d, tasks %d, affected %d, worst run %.2f%%"
          % (totals["runs"], totals["tasks"], totals["affected"], totals["worst_run_pct"]))
    print("digest %s" % body["digest"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
