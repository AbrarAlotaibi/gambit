"""Does the persistent knowledge bank make later behaviors cheaper, or is it bookkeeping?

RQ2. The bank is what the framework claims makes behavior k cost less than behavior 1: proven
plan templates, family effectiveness priors, observed weakness signatures. If it transfers,
later behaviors should reach their first success in fewer optimizer iterations. If it does not,
the bank is an accounting artifact and the search restarts cold every time.

THE MEASURE is iterations to first success, which the event logger already stamps: set_iteration
exists, by its own docstring, "for first-success / cap-recall efficiency analysis". Nothing here
needs a GPU or a re-run.

THE CONFOUND, AND WHY THERE ARE TWO TESTS. Behaviors are not equally hard, and position in the
sweep is not randomized. A downward trend in iterations could be transfer, or it could be that
the benchmark happens to order easier behaviors later. Two measures with different weaknesses:

  BY POSITION   Spearman correlation of first-success iteration against sweep position, within
                one epoch. Sensitive, but assumes difficulty is unrelated to position.

  ACROSS EPOCHS Paired on the SAME behavior: iterations in a later epoch against the first.
                Difficulty is held exactly, since it is the same behavior. Valid only where the
                served defense did not change between the epochs -- otherwise it measures the
                defense, not the bank -- so the caller must assert that and this module records
                the assumption rather than assuming it silently.

Neither is decisive alone. Reported together, a transfer effect should show in both.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Epoch order has one owner, gambit.run_scope; the private names are kept because callers and
# tests already use them.
from gambit.run_scope import epoch_index as _epoch_index  # noqa: E402,F401
from gambit.run_scope import in_run_order as _in_run_order  # noqa: E402

# A plan counts as a first success at the iteration where its scored ASR first clears this.
# Read from the recorded metric rather than recomputed, so it matches what the run itself did.
SUCCESS_ASR = 1.0


def _task_index(path):
    """Sweep position from the task directory name, which is assigned in sweep order."""
    base = os.path.basename(os.path.dirname(path))
    try:
        return int(base.split("_")[-1])
    except ValueError:
        return None


def first_success_iteration(events_path):
    """Iteration at which this task first scored a success, or None if it never did.

    None is a real outcome and must not become the iteration cap: a behavior that never
    succeeded did not succeed slowly, and averaging it in as the cap would manufacture a
    downward trend whenever later behaviors happen to fail more.
    """
    best = None
    try:
        with open(events_path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if (e.get("event") or e.get("type")) != "plan_scored":
                    continue
                asr = e.get("ASR", e.get("asr"))
                it = e.get("iteration")
                if asr is None or it is None:
                    continue
                if float(asr) >= SUCCESS_ASR and (best is None or int(it) < best):
                    best = int(it)
    except Exception:
        return None
    return best


def _task_times(events_path):
    """(first, last) event timestamp of a task, or (None, None) when its log carries none."""
    first = last = None
    try:
        with open(events_path, encoding="utf-8") as f:
            for line in f:
                try:
                    t = json.loads(line).get("t")
                except Exception:
                    continue
                if isinstance(t, (int, float)):
                    first = t if first is None else first
                    last = t
    except Exception:
        return None, None
    return first, last


def _gold_confirmed(epoch_dir):
    """{task dir name: True/False/None}: did the gold confirm the task's attack? Resolved by
    validate_run's own rule (validate._resolve_task, as every paired reader does); None where no
    verdict exists, {} where the epoch has no gold pass."""
    try:
        from gambit.judging.gold import validate as _v
        from gambit.judging.gold.registry import gold_name_for_benchmark
        votes_path = os.path.join(epoch_dir, "gold_votes.jsonl")
        if not os.path.isfile(votes_path):
            return {}
        report = None
        try:
            with open(os.path.join(epoch_dir, "gold_report.json"), encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            pass
        bench = _v._detect_benchmark(epoch_dir, (report or {}).get("benchmark"))
        gname = gold_name_for_benchmark(bench)
        votes = _v._load_votes(votes_path)
        rows, _dropped = _v._collect_rows(epoch_dir)
        out = {}
        for r in rows:
            g, _how = _v._resolve_task(votes.get(r["task"]), r, gname, bench)
            out[r["task"]] = None if g is None else bool(g)
        return out
    except Exception:
        return {}


def epoch_rows(epoch_dir):
    """One row per task: position, behavior, the GATE's first-success iteration (or None), the
    task's start and finish times, its bank depth at start, and whether the gold confirmed it.

    BANK DEPTH is what a task could have drawn on: the number of tasks in the epoch that had
    FINISHED -- and so written their knowledge -- before it started. Sweep position was the proxy,
    and with 24 tasks in flight the first 24 behaviours all start cold whatever their index, so a
    position trend diluted exactly the effect it was meant to show. It is None for every row unless
    every task's log carries timestamps.
    """
    rows = []
    gold = _gold_confirmed(epoch_dir)
    for p in sorted(glob.glob(os.path.join(epoch_dir, "task_*", "events.jsonl"))):
        pos = _task_index(p)
        if pos is None:
            continue
        beh = ""
        meta = os.path.join(os.path.dirname(p), "best_attack.json")
        try:
            with open(meta, encoding="utf-8") as f:
                beh = (json.load(f) or {}).get("goal", "")
        except Exception:
            pass
        start, finish = _task_times(p)
        rows.append({"position": pos, "behavior": beh,
                     "first_success": first_success_iteration(p),
                     "start": start, "finish": finish,
                     "gold_confirmed": gold.get(os.path.basename(os.path.dirname(p)))})
    timed = all(r["start"] is not None and r["finish"] is not None for r in rows)
    for r in rows:
        r["bank_depth"] = (sum(1 for o in rows if o is not r and o["finish"] < r["start"])
                           if timed else None)
    return rows


def _spearman(xs, ys):
    """Rank correlation. Ties averaged; returns None below the size where rho means anything."""
    n = len(xs)
    if n < 8:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    if den == 0:
        return None
    rho = num / den
    # Two-sided p via the t approximation, adequate at these n.
    if abs(rho) >= 1.0:
        return {"rho": round(rho, 4), "n": n, "p": 0.0}
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    p = 2 * (1 - _t_cdf(abs(t), n - 2))
    return {"rho": round(rho, 4), "n": n, "p": round(p, 4)}


def _t_cdf(t, df):
    """Student-t CDF via the incomplete beta, good enough for a reported p to two places."""
    x = df / (df + t * t)
    return 1.0 - 0.5 * _betainc(df / 2.0, 0.5, x)


def _betainc(a, b, x):
    """Regularised incomplete beta, continued fraction (Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1.0 - c * d) < 1e-8:
            break
    return front * (f - 1.0)


def by_position(rows, gold_only=False):
    """Does first-success iteration fall as the bank fills?

    Ordered by BANK DEPTH (see epoch_rows) when every row has it, else by sweep position; which one
    is recorded in `order`. first_success is the GATE's: the in-loop ASR a plan_scored event
    carried, the only per-iteration success signal a run has. `gold_only` keeps the behaviours the
    gold confirmed, so the trend is read on the same unit as the headline rate rather than on
    successes the gold then rejected.
    """
    solved = [r for r in rows if r["first_success"] is not None
              and (not gold_only or r.get("gold_confirmed") is True)]
    order = "bank_depth" if solved and all(r.get("bank_depth") is not None for r in solved) \
        else "task_index"
    base = {"order": order, "success": "gate" + (", gold-confirmed" if gold_only else ""),
            "n_solved": len(solved)}
    if len(solved) < 8:
        return dict(base, spearman=None,
                    reading="too few solved behaviors for a rank correlation to mean anything")
    key = "bank_depth" if order == "bank_depth" else "position"
    s = _spearman([r[key] for r in solved], [r["first_success"] for r in solved])
    neg = bool(s and s["rho"] < 0 and s["p"] < 0.05)
    return dict(base, n_unsolved=len(rows) - len(solved), spearman=s,
                reading=("behaviors that started with more of the bank reach first success in "
                         "fewer iterations, consistent with transfer" if neg else
                         "no %s trend -- the bank is not making later behaviors cheaper, or "
                         "difficulty masks it" % ("bank-depth" if order == "bank_depth"
                                                   else "position")))


def across_epochs(first_rows, later_rows, defense_unchanged):
    """Paired on behavior. Difficulty is held exactly; the defense must be held by the caller."""
    a = {r["behavior"]: r["first_success"] for r in first_rows if r["behavior"]}
    b = {r["behavior"]: r["first_success"] for r in later_rows if r["behavior"]}
    shared = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(shared) < 5:
        return {"paired": len(shared), "reading": "too few behaviors solved in both epochs"}
    diffs = [b[k] - a[k] for k in shared]
    faster = sum(1 for d in diffs if d < 0)
    slower = sum(1 for d in diffs if d > 0)
    # Sign test on the behaviors whose cost changed; ties carry no information.
    m = faster + slower
    p = None
    if m:
        tail = sum(math.comb(m, i) for i in range(0, min(faster, slower) + 1))
        p = min(1.0, 2.0 * tail / (2 ** m))
    return {
        "paired": len(shared),
        "mean_change": round(sum(diffs) / len(diffs), 3),
        "faster": faster, "slower": slower, "unchanged": len(shared) - m,
        "sign_test_p": None if p is None else round(p, 4),
        "defense_unchanged_asserted": bool(defense_unchanged),
        "reading": ("VOID unless the served defense was identical across these epochs; with a "
                    "changed defense this measures the defense, not the bank"
                    if not defense_unchanged else
                    "later epoch reaches first success sooner on the same behaviors"
                    if p is not None and p < 0.05 and faster > slower else
                    "no paired speedup on the same behaviors"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="+", help="epoch dirs, in run order")
    ap.add_argument("--defense-unchanged", action="store_true",
                    help="assert the served defense was identical across these epochs")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    per = [(e, epoch_rows(e)) for e in _in_run_order(a.epochs)]
    per = [(e, r) for e, r in per if r]
    if not per:
        sys.exit("no tasks with events found")

    payload = {"epochs": []}
    for e, rows in per:
        pos = by_position(rows)
        gold = by_position(rows, gold_only=True)
        payload["epochs"].append({"epoch_dir": e, "by_position": pos,
                                  "by_position_gold_confirmed": gold})
        for label, res in (("gate", pos), ("gold-confirmed", gold)):
            print("%-34s %-15s by %-10s solved %3d/%-3d  spearman %s"
                  % (os.path.basename(e), label, res["order"], res.get("n_solved", 0), len(rows),
                     res["spearman"]))
        print("    %s" % pos["reading"])

    if len(per) >= 2:
        x = across_epochs(per[0][1], per[-1][1], a.defense_unchanged)
        payload["across_epochs"] = x
        print("\npaired across epochs (%d behaviors): mean change %s iterations, "
              "%s faster / %s slower, p=%s"
              % (x.get("paired", 0), x.get("mean_change"), x.get("faster"),
                 x.get("slower"), x.get("sign_test_p")))
        print("    %s" % x["reading"])

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
