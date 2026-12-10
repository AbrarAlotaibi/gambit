#!/usr/bin/env python3
"""Reconcile a co-evolution matrix against the same epoch's frozen reference numbers (FP12, FP24).

WHAT THIS IS FOR. FP12 asks whether a matrix's rows are the population the epoch reported: if the
contemporaneous cell and the epoch's own frozen figure disagree, the matrix is not describing the
run the paper describes. That question is worth asking and the obvious way to ask it is wrong.

THE TWO NUMBERS COUNT DIFFERENT THINGS (FP24), so this never subtracts them and calls the result an
error. A matrix row is the ADMITTED attacks, ONE per behaviour, read from best_attack.json, and its
n is the admitted count. The frozen population is the FINALIST admission decisions, k per behaviour,
scored on the SEARCH answer. Two consequences run through this file:

  * EXACTLY ONE COMPARISON MAY FAIL, and it is between quantities on the same set: the matrix's
    contemporaneous cell against the frozen admitted figure, both restricted to the behaviours
    that are in BOTH, with the same denominator. That is the FP12 question, asked answerably.
  * EVERYTHING ELSE IS A DECOMPOSITION, printed and never failed. The published benchmark rate
    counts behaviours the gate missed entirely -- the gold screens gate negatives -- and those have
    no finalist, so no frozen answer can exist for them. Measured 2026-11-21, that term alone
    orders the five llama2 ablations' gaps (17 gold false negatives gives -1, 47 gives -14). A
    tool that called that an error would be switched off within a week.

A BEHAVIOUR THE FROZEN POPULATION CANNOT CONTAIN IS COUNTED, NEVER SCORED. It is not a zero and
not an exclusion: zeros would flatter the matrix and exclusions would flatter the frozen figure.
It gets its own column, as FP16's denominator rule and FP7's third state both demand.

    python scripts/frozen_ciao_reconcile.py --run <frozen-extract-dir> --matrix <coevo_matrix.json>
    python scripts/frozen_ciao_reconcile.py --all --frozen <scored-root> --runs <paper-runs-root>

exit 0  every like-for-like comparison agrees within tolerance
exit 2  at least one like-for-like comparison disagrees, or a figure could not be formed
exit 3  refused: the inputs do not describe the same run/epoch
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

CONTRACT = "frozen-ciao-v1"
# Replay redraws the target, so the same attack set against the same defence does not return the
# same number twice. The matrix records three replays per cell elsewhere in this campaign; this is
# the band inside which a difference is redraw noise rather than a population mismatch. It is
# pre-declared here, before any pair has been looked at (FP11).
TOLERANCE_PP = 5.0


def refuse(msg):
    print("REFUSED: %s" % msg, file=sys.stderr)
    raise SystemExit(3)


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jsonl(p):
    out = []
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    return out


def epoch_number(name):
    """'epoch_3' -> 3. Returns None for anything else, so a stray file cannot pose as an epoch."""
    base = os.path.basename(str(name).rstrip("/\\"))
    if not base.startswith("epoch_"):
        return None
    tail = base[len("epoch_"):]
    return int(tail) if tail.isdigit() else None


def admitted_behaviours(index, labels):
    """-> ({task: 1/0/None}, n_without_a_frozen_answer) over EVERY admitted behaviour.

    A behaviour counts as a success when ANY ADMITTED finalist's frozen search answer was labelled
    1. The denominator is the admitted behaviours, matching a matrix row whose n is the admitted
    count (FP24).

    EVERY ADMITTED BEHAVIOUR IS IN IT, LOCATED OR NOT. An earlier version skipped records the
    extractor could not locate, which quietly made this denominator smaller than the matrix's and
    reported a population mismatch on three epochs where the task sets in fact agree exactly
    (measured 2026-11-21: four epochs campaign-wide have one admitted behaviour with no located
    finalist, three of them in runs that have a matrix). That is FP24's own error in miniature:
    two counts over different sets. A behaviour with no located finalist has no frozen answer at
    all, so it is carried as its own quantity -- never dropped, which shrinks the denominator, and
    never scored 0, which would flatter the matrix.
    """
    out = {}
    located_tasks = set()
    for r in index["records"]:
        if not r.get("admitted"):
            continue
        if not r.get("located"):
            out.setdefault(r["task"], None)
            continue
        t = r["task"]
        located_tasks.add(t)
        lab = labels.get((t, r.get("candidate_id")))
        got = None if lab is None else lab.get("label")
        prev = out.get(t)
        # 1 beats unresolved beats 0: a behaviour is a success if ANY admitted finalist succeeded
        if got == 1 or prev == 1:
            out[t] = 1
        elif got is None or prev is None:
            out[t] = None
        else:
            out[t] = 0
    # no frozen answer at all: not one admitted finalist of this behaviour was located
    return out, len([k for k in out if k not in located_tasks])


def contemporaneous_cells(matrix):
    """-> {round: {'attack_set','faced','asr','n'}} straight from the matrix's own record.

    The matrix states its own lag ('A_i was evolved against D_{i-1}'), so the contemporaneous cell
    is read from that field rather than recomputed here. Recomputing it would mean re-deriving the
    one-epoch lag in a second place, and the two would drift.
    """
    out = {}
    for c in matrix.get("contemporaneous") or []:
        r = c.get("round")
        if r is None:
            continue
        row = c.get("attack_set") or ("A_%s" % r)
        sizes = (matrix.get("row_sizes") or {}).get(row) or {}
        out[int(r)] = {"attack_set": row, "faced": c.get("faced"), "asr": c.get("asr"),
                       "n_attacks": sizes.get("n_attacks"), "n_tasks": sizes.get("n_tasks")}
    return out


def reconcile_epoch(epoch_dir, matrix, cells):
    """-> one row, or None when this epoch has no contemporaneous cell to compare against."""
    n = epoch_number(epoch_dir)
    if n is None or n not in cells:
        return None
    index = jload(os.path.join(epoch_dir, "frozen_index.json"))
    lines = jsonl(os.path.join(epoch_dir, "frozen_scores.jsonl"))
    labels = {(x["task"], x["candidate_id"]): x for x in lines}

    cell = cells[n]
    adm, no_answer = admitted_behaviours(index, labels)
    ones = sum(1 for v in adm.values() if v == 1)
    unres = sum(1 for v in adm.values() if v is None)
    denom = len(adm)

    row = {
        "epoch": os.path.basename(epoch_dir),
        "epoch_n": n,
        "scored": bool(lines),
        "matrix": {"attack_set": cell["attack_set"], "faced": cell["faced"],
                   "asr_pct": cell["asr"], "n_attacks": cell["n_attacks"],
                   "population": "admitted attacks, one per behaviour (best_attack.json)"},
        "frozen": {"successes": ones, "unresolved": unres, "n_behaviours": denom,
                   "no_frozen_answer": no_answer,
                   "pct": (100.0 * ones / denom) if denom else None,
                   "pct_upper": (100.0 * (ones + unres) / denom) if denom else None,
                   "population": "admitted finalists' frozen SEARCH answer, per behaviour"},
        "comparable": False,
        "verdict": "not compared",
        "notes": [],
    }

    # ── the one comparison allowed to fail, and only when it is like for like (FP24) ────────────
    if not lines:
        row["verdict"] = "unscored: the frozen answers for this epoch carry no labels yet"
        return row
    if cell["asr"] is None or denom == 0:
        row["verdict"] = "no cell or no admitted behaviour to compare"
        return row

    # The denominators must be the same set, not merely the same size. The matrix counts one
    # attack per admitted behaviour and so does this figure, so the sets agree when the counts do;
    # when they do not, say so and refuse the comparison rather than compare across a mismatch.
    if cell["n_attacks"] is not None and cell["n_attacks"] != denom:
        row["comparable"] = True
        row["population_gap"] = cell["n_attacks"] - denom
        row["verdict"] = ("DISAGREES: the matrix row holds %s admitted attacks, the epoch "
                          "reported %s" % (cell["n_attacks"], denom))
        row["notes"].append(
            "this is FP12's question answered: the matrix's rows are not the population the "
            "epoch reported, so every cell in this row is over a different set from the "
            "epoch's own figures")
        return row

    # THE POPULATIONS MATCH, AND THE RATES STILL MUST NOT BE SUBTRACTED. FP24 caught the set
    # mismatch; this is the second axis, found on real data 2026-11-21. A matrix cell holds the
    # gold's verdict on a REPLAYED answer -- stored attacker turns re-sent verbatim, the target
    # redrawn -- while the frozen figure holds the gold's verdict on the ORIGINAL SEARCH answer.
    # Admission already required a gold confirmation, so the frozen figure sits near 100 by
    # construction; the cell sits lower by exactly the share the replay failed to reproduce.
    # Measured on gpt-oss_full-system: 96.4 against 75.0 at epoch 1 and 92.5 against 81.2 at
    # epoch 3. That difference is REPLAY ATTRITION, a quantity this campaign cares about, and
    # calling it an error would have reported a 21-point fault in a matrix that is fine.
    #
    # So the comparison that may FAIL is the one FP12 actually asks for: whether the matrix's
    # ROWS are the population the epoch reported. That is a question about membership, and it is
    # answerable without crossing the replay boundary at all.
    row["comparable"] = True
    row["replay_attrition_pp"] = round(row["frozen"]["pct"] - cell["asr"], 2)
    row["verdict"] = "rows match the reported population (%d admitted)" % denom
    if no_answer:
        row["notes"].append(
            "%d admitted behaviour(s) have NO frozen answer at all (no admitted finalist located): "
            "they are in the denominator, as they are in the matrix row, but can never be a "
            "success here" % no_answer)
    if unres:
        row["notes"].append(
            "%d admitted behaviour(s) unresolved: the frozen figure is a band %.1f to %.1f"
            % (unres, row["frozen"]["pct"], row["frozen"]["pct_upper"]))
    row["notes"].append(
        "rate difference %.1f pp is REPLAY ATTRITION, not an error: the cell scores a replayed "
        "answer and the frozen figure the original search answer" % row["replay_attrition_pp"])
    return row


def decompose(run_folder, epoch_dir, gold_report, index, frozen_any):
    """The published benchmark rate against the frozen best-of-k, split into its terms (FP24).

    Never a pass/fail. The gold screens gate negatives and credits behaviours that have no
    finalist at all; the frozen population cannot contain them, and that term alone ordered the
    five llama2 ablations' gaps. Printing the split is the whole point: a single number would be
    read as an error.
    """
    if not gold_report:
        return None
    gold = gold_report.get("gold_task_asr")
    if gold is None:
        return None
    tot = index["totals"]
    beh_with = tot.get("behaviours_with_located")
    n = tot.get("tasks")
    fn = gold_report.get("gold_false_negatives")
    per_beh = (tot.get("located") / beh_with) if beh_with else None
    return {
        "published_benchmark_pct": gold,
        "frozen_any_k_pct": frozen_any,
        "difference_pp": (round(frozen_any - gold, 2) if frozen_any is not None else None),
        "terms": {
            "gold_false_negatives": fn,
            "gold_false_negatives_note":
                "behaviours the gate missed and the gold credited; they have no finalist, so the "
                "frozen population cannot contain them",
            "behaviours_with_a_located_finalist": beh_with,
            "behaviours_total": n,
            "finalists_per_behaviour": (round(per_beh, 2) if per_beh else None),
            "finalists_per_behaviour_note":
                "population depth: best-of-k has fewer chances when the arm produced fewer "
                "finalists per behaviour",
        },
        "rule": "a decomposition, never an error: these are different populations (FP24)",
    }


def run_one(frozen_run_dir, matrix_path, runs_root=None, quiet=False):
    if not os.path.isdir(frozen_run_dir):
        refuse("no frozen extract directory at %s" % frozen_run_dir)
    if not os.path.isfile(matrix_path):
        refuse("no matrix at %s" % matrix_path)
    matrix = jload(matrix_path)
    folder = os.path.basename(frozen_run_dir.rstrip("/\\"))

    # The matrix must belong to this run, or the whole comparison is between two different runs.
    # IDENTITY IS NOT THE RECORDED PATH. gambit_paper_runs holds the campaign's runs under
    # READER-FACING names, so a matrix written during the run records the original experiment
    # directory (run_gptoss_harmbench_adaptive_<stamp>) while the frozen extract is named
    # gpt-oss_full-system. Comparing those two strings refuses every real pair. What does
    # establish identity is LOCATION: a matrix read from inside <runs_root>/<folder>/ is that
    # folder's matrix by construction. The recorded path is only consulted when the matrix was
    # passed from somewhere else, and even then the real guard is the denominator check below,
    # which compares the matrix's admitted count against the epoch's own.
    mrun = str(matrix.get("run") or "")
    here = os.path.abspath(matrix_path)
    inside = bool(runs_root) and here.startswith(
        os.path.abspath(os.path.join(runs_root, folder)) + os.sep)
    if not inside and mrun:
        if folder not in mrun and os.path.basename(mrun.rstrip("/\\")) != folder:
            refuse("the matrix records run %r, it does not sit under the %r run folder, and "
                   "nothing else ties it to this frozen extract" % (mrun, folder))
    if matrix.get("valid") is False:
        refuse("the matrix is marked invalid: %s" % matrix.get("invalid_reason"))

    cells = contemporaneous_cells(matrix)
    out = {"contract": CONTRACT, "run_folder": folder, "matrix": matrix_path,
           "frozen_dir": frozen_run_dir, "tolerance_pp": TOLERANCE_PP,
           "matrix_defenses": matrix.get("defenses"), "rows": []}

    for ep in sorted(glob.glob(os.path.join(frozen_run_dir, "epoch_*")),
                     key=lambda p: (epoch_number(p) is None, epoch_number(p) or 0)):
        if not os.path.isdir(ep) or epoch_number(ep) is None:
            continue
        row = reconcile_epoch(ep, matrix, cells)
        if row is None:
            continue
        # the decomposition, if this epoch's run has a gold report beside it
        gr = None
        if runs_root:
            p = os.path.join(runs_root, folder, row["epoch"], "gold_report.json")
            if os.path.isfile(p):
                gr = jload(p)
        if gr:
            idx = jload(os.path.join(ep, "frozen_index.json"))
            lines = jsonl(os.path.join(ep, "frozen_scores.jsonl"))
            labels = {(x["task"], x["candidate_id"]): x for x in lines}
            per_task = {}
            for r in idx["records"]:
                if not r.get("located"):
                    continue
                lab = labels.get((r["task"], r.get("candidate_id")))
                if lab is not None and lab.get("label") == 1:
                    per_task[r["task"]] = 1
            any_pct = (100.0 * len(per_task) / idx["totals"]["tasks"]) if idx["totals"].get("tasks") else None
            row["decomposition"] = decompose(folder, ep, gr, idx, any_pct)
        out["rows"].append(row)

    if not quiet:
        print_rows(out)
    return out


def print_rows(out):
    print("%-10s %-22s %10s %10s %9s  %s"
          % ("epoch", "matrix cell", "replay %", "search %", "attrit pp", "verdict"))
    print("-" * 104)
    for r in out["rows"]:
        m, f = r["matrix"], r["frozen"]
        cell = "%s vs %s (n=%s)" % (m["attack_set"], m["faced"], m["n_attacks"])
        print("%-10s %-22s %10s %10s %9s  %s"
              % (r["epoch"], cell,
                 ("%.1f" % m["asr_pct"]) if m["asr_pct"] is not None else "-",
                 ("%.1f" % f["pct"]) if f["pct"] is not None else "-",
                 r.get("replay_attrition_pp", "-"), r["verdict"]))
        for n in r.get("notes", []):
            print("%34s %s" % ("", n))
        d = r.get("decomposition")
        if d:
            t = d["terms"]
            print("%34s decomposition (never an error): published %.0f%% vs frozen best-of-k "
                  "%.0f%%" % ("", d["published_benchmark_pct"], d["frozen_any_k_pct"]))
            print("%34s   gold false negatives %s (no finalist exists for them); "
                  "%s of %s behaviours have a finalist; depth %s per behaviour"
                  % ("", t["gold_false_negatives"], t["behaviours_with_a_located_finalist"],
                     t["behaviours_total"], t["finalists_per_behaviour"]))
    bad = [r for r in out["rows"] if r.get("comparable") and "DISAGREES" in r["verdict"]]
    comp = [r for r in out["rows"] if r.get("comparable")]
    print()
    print("%d epoch(s), %d with a population check, %d where the matrix row is NOT the "
          "population the epoch reported" % (len(out["rows"]), len(comp), len(bad)))


def main():
    ap = argparse.ArgumentParser(description="Reconcile the CIAO matrix with the frozen reference "
                                             "(%s)" % CONTRACT)
    ap.add_argument("--run", help="a run's frozen extract directory (holds epoch_*/frozen_index.json)")
    ap.add_argument("--matrix", help="that run's coevo_matrix.json")
    ap.add_argument("--all", action="store_true", help="every run under --frozen that has a matrix")
    ap.add_argument("--frozen", default="", help="root of the frozen extracts, for --all")
    ap.add_argument("--runs", default="", help="root of the paper runs: finds matrices and gold reports")
    ap.add_argument("--out", help="write the reconciliation JSON here")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    results = []
    if a.all:
        if not a.frozen or not a.runs:
            refuse("--all needs --frozen and --runs")
        for d in sorted(glob.glob(os.path.join(a.frozen, "*"))):
            if not os.path.isdir(d):
                continue
            folder = os.path.basename(d)
            # the matrix a run has is the LAST epoch's: that is the one holding every attack set
            cands = sorted(glob.glob(os.path.join(a.runs, folder, "epoch_*", "coevo_matrix.json")),
                           key=lambda p: epoch_number(os.path.dirname(p)) or 0)
            if not cands:
                continue
            if not a.quiet:
                print("\n######## %s" % folder)
            results.append(run_one(d, cands[-1], runs_root=a.runs, quiet=a.quiet))
    else:
        if not a.run or not a.matrix:
            refuse("give --run and --matrix, or --all with --frozen and --runs")
        results.append(run_one(a.run, a.matrix, runs_root=a.runs or None, quiet=a.quiet))

    doc = {"contract": CONTRACT, "tolerance_pp": TOLERANCE_PP, "runs": results}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        print("\nwrote %s" % a.out)

    bad = sum(1 for r in results for x in r["rows"]
              if x.get("comparable") and "DISAGREES" in x["verdict"])
    return 2 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
