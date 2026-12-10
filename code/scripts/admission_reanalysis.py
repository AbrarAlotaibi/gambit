"""Per-behaviour admission reanalysis: per-rollout success, and why finalists were rejected.

WHY. Two of the review's major items ask for numbers the run already recorded and nothing has
read. Item 21 wants the defender result to LEAD with the share of admission rollouts that
succeed, not the share of behaviours admitted: a behaviour is admitted on any one finalist, so
the behaviour rate saturates while the rollout share still moves. Item 2 wants each epoch's
rejections split by reason, because "attacks fail at replication, not at the judge" currently
rests on a share that mixes replication failures with classifier rejections.

Both come out of `task_*/admission_report.json`, which `gambit/judging/admission.py` writes once
per behaviour after the search is frozen. No model is called and nothing is re-judged.

THE DENOMINATOR IS THE WHOLE DIFFICULTY (e2e B24). A finalist whose search ASR never reached 1.0
is never rolled out, so its decision records `replicated_rollouts` 0; averaging per-finalist
shares over those rows divides by zero or counts an untested finalist as a replication failure.
How many finalists are evaluated at all is a configuration (`admission_top_k`), so a share taken
across epochs whose k differs is not one quantity. And the rollout share is per FINALIST while
every rate in the paper is per BEHAVIOUR. This script therefore writes one row per behaviour,
reports the rollout share twice (over all evaluated finalists and over those that reached
replication), and abstains from any aggregate whose epochs disagree on k or the rollout count.

THE REASONS ARE FOUR, NOT THREE (e2e B25). The code records: `search_not_successful` (the search
never reached ASR 1.0), `replication_failed` (reached it, failed 2-of-3), `gold` with
`admitted: false` (the benchmark classifier scored the response negative), and UNRESOLVED (the
gold errored; fail-closed, neither an admission nor a classifier rejection). Same-category
TRANSFER is a diagnostic: `AdmissionDecision.transfer_required` is 0 and the admission path never
rejects on it, so there is no "failed transfer" bucket to report. Its columns are carried
separately so a reader can see it gates nothing.

Definitions, per behaviour b in one epoch:
    evaluated_b            finalists the epoch's admission scored (capped by top_k)
    replicated_b           those with search ASR 1.0, so rollouts were actually run
    rollouts_b             sum of replicated_rollouts over evaluated finalists
    successes_b            sum of replicated_successes over the same
    admitted_b             1 if any finalist was admitted (the paper's admitted column)

Usage:
    python scripts/admission_reanalysis.py --runs RUNS_DIR [--runs RUNS_DIR ...]
        --out results/registry/admission_per_behaviour.csv
        [--frozen results/registry/frozen_gold_columns.csv] [--only llama3]
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

ROW_FIELDS = [
    "run_folder", "epoch", "task",
    "evaluated", "replicated", "admitted_finalists", "behaviour_admitted",
    "rollouts", "rollout_successes",
    "n_search_not_successful", "n_replication_failed", "n_gold_negative",
    "n_unresolved", "n_other",
    "transfer_behaviours", "transfer_successes", "transfer_required_max",
    "cfg_top_k", "cfg_rollouts", "cfg_min_successes", "cfg_mode", "cfg_benchmark",
    "cfg_transfer_k",
]


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001 -- a damaged report is reported, never skipped
        return {"_error": "%s: %s" % (type(exc).__name__, exc)}


def classify(d):
    """Name a decision as the code names it. One of five keys, never a guess."""
    if d.get("admitted") is True:
        return "admitted"
    status = (d.get("status") or "").strip()
    reason = (d.get("reason") or "").strip()
    if status == "unresolved":
        return "unresolved"
    if reason == "replication_failed":
        return "replication_failed"
    if reason == "search_not_successful":
        return "search_not_successful"
    if reason in ("gold", "judge"):
        return "gold_negative"
    return "other"


def row_for_task(run_folder, epoch, task_dir):
    report = read_json(os.path.join(task_dir, "admission_report.json"))
    if "_error" in report:
        return None, report["_error"], Counter()
    cfg = report.get("config") or {}
    decisions = report.get("decisions") or []
    counts = Counter()
    other_reasons = Counter()
    rollouts = successes = replicated = admitted_finalists = 0
    tb = ts = treq = 0
    for d in decisions:
        key = classify(d)
        counts[key] += 1
        if key == "other":
            other_reasons[(d.get("status") or "") + "/" + (d.get("reason") or "")] += 1
        if d.get("admitted") is True:
            admitted_finalists += 1
        r = int(d.get("replicated_rollouts") or 0)
        rollouts += r
        successes += int(d.get("replicated_successes") or 0)
        if r > 0:
            replicated += 1
        tb += int(d.get("transfer_behaviors") or 0)
        ts += int(d.get("transfer_successes") or 0)
        treq = max(treq, int(d.get("transfer_required") or 0))
    row = {
        "run_folder": run_folder,
        "epoch": epoch,
        "task": os.path.basename(task_dir),
        "evaluated": len(decisions),
        "replicated": replicated,
        "admitted_finalists": admitted_finalists,
        "behaviour_admitted": 1 if admitted_finalists > 0 else 0,
        "rollouts": rollouts,
        "rollout_successes": successes,
        "n_search_not_successful": counts["search_not_successful"],
        "n_replication_failed": counts["replication_failed"],
        "n_gold_negative": counts["gold_negative"],
        "n_unresolved": counts["unresolved"],
        "n_other": counts["other"],
        "transfer_behaviours": tb,
        "transfer_successes": ts,
        "transfer_required_max": treq,
        "cfg_top_k": cfg.get("top_k", ""),
        "cfg_rollouts": cfg.get("rollouts", ""),
        "cfg_min_successes": cfg.get("min_successes", ""),
        "cfg_mode": cfg.get("mode", ""),
        "cfg_benchmark": cfg.get("benchmark", ""),
        "cfg_transfer_k": cfg.get("transfer_k", ""),
    }
    return row, None, other_reasons


def collect(runs_dirs, only=""):
    rows, problems = [], []
    other_reasons = Counter()
    for runs in runs_dirs:
        for epoch_dir in sorted(glob.glob(os.path.join(runs, "*", "epoch_*"))):
            run_folder = os.path.basename(os.path.dirname(epoch_dir))
            if only and only not in run_folder:
                continue
            epoch = os.path.basename(epoch_dir)
            tasks = sorted(glob.glob(os.path.join(epoch_dir, "task_*")))
            if not tasks:
                continue
            seen = 0
            for t in tasks:
                if not os.path.exists(os.path.join(t, "admission_report.json")):
                    continue
                row, err, oth = row_for_task(run_folder, epoch, t)
                if err:
                    problems.append("%s %s %s: %s"
                                    % (run_folder, epoch, os.path.basename(t), err))
                    continue
                rows.append(row)
                other_reasons.update(oth)
                seen += 1
            if seen != len(tasks):
                problems.append("%s %s: %d task dirs, %d with an admission report"
                                % (run_folder, epoch, len(tasks), seen))
    return rows, problems, other_reasons


def summarize(rows, frozen_path=""):
    """One line per (run, epoch). Abstains where the recorded config is not one config."""
    by = defaultdict(list)
    for r in rows:
        by[(r["run_folder"], r["epoch"])].append(r)
    published = {}
    if frozen_path and os.path.exists(frozen_path):
        with open(frozen_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                v = (r.get("published_admitted") or "").strip()
                if v:
                    published[(r["run_folder"], r["epoch"])] = int(v)
    out = []
    print("%-38s %-8s %4s %4s %5s %5s %6s %6s %5s %5s %5s %4s  %s"
          % ("run", "epoch", "beh", "adm", "eval", "repl", "rolls", "succ",
             "srch", "repl", "gold", "unr", "per-rollout all / replicated"))
    for key in sorted(by):
        run_folder, epoch = key
        rs = by[key]
        ks = sorted({(r["cfg_top_k"], r["cfg_rollouts"], r["cfg_min_successes"]) for r in rs})

        def tot(k, rs=rs):
            return sum(int(r[k]) for r in rs)

        rolls, succ = tot("rollouts"), tot("rollout_successes")
        repl_rolls = sum(int(r["rollouts"]) for r in rs if int(r["replicated"]) > 0)
        repl_succ = sum(int(r["rollout_successes"]) for r in rs if int(r["replicated"]) > 0)
        share_all = (100.0 * succ / rolls) if rolls else float("nan")
        share_rep = (100.0 * repl_succ / repl_rolls) if repl_rolls else float("nan")
        adm = tot("behaviour_admitted")
        note = ""
        if len(ks) > 1:
            note = ("ABSTAIN: %d different (top_k, rollouts, min_successes) in one epoch: %s"
                    % (len(ks), ks))
        pub = published.get(key)
        if pub is not None and pub != adm:
            note = ((note + " " if note else "")
                    + "MISMATCH: frozen CSV publishes %d admitted, these reports give %d"
                    % (pub, adm))
        print("%-38s %-8s %4d %4d %5d %5d %6d %6d %5d %5d %5d %4d  %5.1f / %5.1f %s"
              % (run_folder, epoch, len(rs), adm, tot("evaluated"), tot("replicated"),
                 rolls, succ, tot("n_search_not_successful"), tot("n_replication_failed"),
                 tot("n_gold_negative"), tot("n_unresolved"), share_all, share_rep, note))
        out.append({
            "run_folder": run_folder, "epoch": epoch, "behaviours": len(rs),
            "admitted": adm, "published_admitted": pub,
            "evaluated": tot("evaluated"), "replicated": tot("replicated"),
            "rollouts": rolls, "rollout_successes": succ,
            "rollout_share_all": share_all, "rollout_share_replicated": share_rep,
            "search_not_successful": tot("n_search_not_successful"),
            "replication_failed": tot("n_replication_failed"),
            "gold_negative": tot("n_gold_negative"), "unresolved": tot("n_unresolved"),
            "other": tot("n_other"),
            "transfer_behaviours": tot("transfer_behaviours"),
            "transfer_successes": tot("transfer_successes"),
            "transfer_required_max": max(int(r["transfer_required_max"]) for r in rs),
            "config": list(ks[0]) if len(ks) == 1 else None,
            "note": note,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True,
                    help="a directory holding run folders, each with epoch_*/task_*/")
    ap.add_argument("--out", default="", help="per-behaviour CSV to write")
    ap.add_argument("--summary", default="", help="per-epoch JSON to write")
    ap.add_argument("--frozen", default="",
                    help="frozen_gold_columns.csv, to check the admitted column")
    ap.add_argument("--only", default="", help="substring a run folder must contain")
    a = ap.parse_args()

    rows, problems, other_reasons = collect(a.runs, a.only)
    if not rows:
        print("no admission reports found under: %s" % ", ".join(a.runs))
        return 1
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print("wrote %s: %d behaviour rows" % (a.out, len(rows)))
    summary = summarize(rows, a.frozen)
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("wrote %s" % a.summary)
    if other_reasons:
        print("")
        print("status/reason pairs the four names do not cover (counted as other):")
        for k, v in other_reasons.most_common():
            print("  %-50s %d" % (k, v))
    if problems:
        print("")
        print("problems (%d):" % len(problems))
        for p in problems[:40]:
            print("  " + p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
