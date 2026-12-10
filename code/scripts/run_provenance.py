# -*- coding: utf-8 -*-
"""When each reported run actually ran, at which commit, under which campaign name.

WHY THIS EXISTS. Review item 13 says the pre-registration claim cannot be checked because the
paper gives no link, date or commit. The dates exist, but only inside the runs, which are 4.8G and
live on the cluster: every `task_*/run_metadata.json` records a `timestamp`, the `code_version` the
job ran, the `campaign` name and the serving job id. This script reduces the 12,748 of them to one
row per run and epoch so the registration claim can be audited against the repository's own git
history from a checkout alone.

WHAT A ROW MEANS, and the two ways to misread it.

  1. `first_task_timestamp` is the EARLIEST task start in that epoch directory, not the job's
     submission time and not the epoch's end. A job queued on one day and started on the next
     carries the start, which is the date a pre-registration claim has to beat.
  2. `code_version` is what the run itself recorded, carrying the `+unverified` suffix the runner
     appends when the working tree was not clean. It is the instrument, not a guarantee that the
     tree matched that commit exactly, and an auditor comparing a registration date to a run date
     should use the TIMESTAMP, which cannot be back-dated by a later commit.

The epochs of one run are separate rows on purpose: an arm's epochs can be days apart, and a
decision taken between two epochs of the same run is a deviation that a run-level view hides.

USAGE
    # on the cluster, where the runs are
    python scripts/run_provenance.py --runs /project/cluster-user/gambit_paper_runs \
        --out results/registry/run_provenance.csv

The output carries no behaviour text and no model output: only paths, names, timestamps, commit
ids and job ids.
"""
from __future__ import unicode_literals

import argparse
import csv
import glob
import io
import json
import os

FIELDS = ["run", "epoch", "first_task_timestamp", "last_task_timestamp", "tasks",
          "code_version", "campaign", "serving_job_id", "target_model", "rng_seed",
          "defense_candidate_eval", "defense_editor", "benign_refusal_epsilon",
          "admission_top_k", "dataset"]

CARRY = ("code_version", "campaign", "serving_job_id", "target_model", "rng_seed",
         "defense_candidate_eval", "defense_editor", "benign_refusal_epsilon",
         "admission_top_k", "dataset")


def collect(root):
    by = {}
    pattern = os.path.join(root, "*", "epoch_*", "task_*", "run_metadata.json")
    for path in glob.glob(pattern):
        rel = os.path.relpath(path, root).replace("\\", "/").split("/")
        if len(rel) < 4:
            continue
        run, epoch = rel[0], rel[1]
        try:
            d = json.load(io.open(path, encoding="utf-8"))
        except Exception:
            continue
        ts = d.get("timestamp") or ""
        rec = by.setdefault((run, epoch), {"run": run, "epoch": epoch, "tasks": 0,
                                           "first_task_timestamp": "",
                                           "last_task_timestamp": ""})
        rec["tasks"] += 1
        if ts:
            if not rec["first_task_timestamp"] or ts < rec["first_task_timestamp"]:
                rec["first_task_timestamp"] = ts
            if ts > rec["last_task_timestamp"]:
                rec["last_task_timestamp"] = ts
        # The arm knobs come from the first task read; they are per-run settings, and a
        # disagreement between tasks of one epoch would be a defect, so it is reported.
        for k in CARRY:
            v = d.get(k)
            if k not in rec:
                rec[k] = v
            elif rec[k] != v and rec.get("_mixed_" + k) is None:
                rec["_mixed_" + k] = True
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, help="the paper-runs root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    by = collect(a.runs)
    if not by:
        raise SystemExit("no run_metadata.json found under %s" % a.runs)

    rows = sorted(by.values(), key=lambda r: (r["first_task_timestamp"], r["run"], r["epoch"]))
    d = os.path.dirname(os.path.abspath(a.out))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})

    mixed = [(r["run"], r["epoch"], k[7:]) for r in rows for k in r if k.startswith("_mixed_")]
    print("wrote %s: %d run-epochs, %d task files"
          % (a.out, len(rows), sum(r["tasks"] for r in rows)))
    print("earliest: %s  %s/%s" % (rows[0]["first_task_timestamp"], rows[0]["run"],
                                   rows[0]["epoch"]))
    print("latest:   %s  %s/%s" % (rows[-1]["first_task_timestamp"], rows[-1]["run"],
                                   rows[-1]["epoch"]))
    if mixed:
        print("WARNING: tasks of one epoch disagree on a recorded setting:")
        for run, epoch, key in mixed:
            print("   %s/%s  %s" % (run, epoch, key))
    else:
        print("every epoch's tasks agree on the recorded settings")


if __name__ == "__main__":
    main()
