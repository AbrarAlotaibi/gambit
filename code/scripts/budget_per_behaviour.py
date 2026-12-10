"""Per-behaviour search budget: the plan that first succeeded, and what it cost in target calls.

WHY. Two review items need the budget curve split by behaviour rather than summarised.

  Item 1 wants our rate at about 15 and 30 target calls per behaviour, to sit beside
  ActorAttack's 15. The recorded unit is the PLAN, so the conversion needs each behaviour's own
  calls-per-plan ratio, which the run records as target_queries.search_loop.target_calls over
  search_budget.plans_scored and which differs per behaviour. NOT target_queries.search, which
  adds admission's replication rollouts on top (cli.py: "search = search_loop + admission").

  Item 9 wants the curve from B > 8 on the behaviours the seed population left unbroken. The
  published artifact (results/registry/rq2_budget_data.json) stores first_success SORTED per arm,
  so the behaviour-level pairing is lost and only each arm's own survivors can be compared. This
  writes the unsorted, behaviour-keyed values so the conditional comparison can be paired.

WHAT IT DOES NOT GIVE, AND THE PAPER MUST SAY SO. `first_success` is the first plan the LIVE GATE
scored as a success. A matched-budget BENCHMARK rate is not computable from anything on disk: the
benchmark judge only ever scored the admitted finalists' answers, never the earlier plans a
15-call budget would have reached, so there is no gold label to read at B = 3. The gate-based rate
is the available proxy, and the gap between the two instruments at the FULL budget is the only
honest calibration of it.

Usage, on the cluster:
    python scripts/budget_per_behaviour.py --runs /project/$USER/gambit_paper_runs \
        --arms llama3_prompt-only-defender/epoch_1 --arms llama3_resampling-search/epoch_1 \
        --out results/registry/budget_per_behaviour.csv
"""
import argparse
import csv
import glob
import hashlib
import importlib.util
import io
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _budget_curve():
    sys.path.insert(0, _HERE)
    spec = importlib.util.spec_from_file_location("_bc", os.path.join(_HERE, "budget_curve.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# NO BEHAVIOUR TEXT LEAVES THE CLUSTER. budget_curve.read_arm keys its tasks dict on the GOAL
# TEXT, so a straight dump of it would carry 1,100 harmful behaviour strings into the repository.
# Every row here is keyed on the goal's digest instead, and the text is used only to join.
FIELDS = ["run_folder", "epoch", "task", "goal_sha16", "first_success", "n_plans",
          "n_seed_plans", "seed_success", "plans_scored", "target_calls_search",
          "target_calls_search_loop", "target_calls_admission", "target_calls_total",
          "iterations", "shortfall"]


def task_index(epoch_dir):
    """goal text -> (task dir name, digest, the metadata the conversion needs).

    The metadata is read here rather than taken from read_arm because read_arm looks for the
    search's calls under target_queries["search_loop"], and the reported runs record them under
    "search"; a missing key there would silently empty the column the conversion divides by.
    """
    out = {}
    for td in sorted(glob.glob(os.path.join(epoch_dir, "task_*"))):
        if not os.path.isdir(td):
            continue
        goal = ""
        for name, key in (("task_goal.json", "goal"), ("best_attack.json", "goal")):
            p = os.path.join(td, name)
            if os.path.isfile(p):
                try:
                    j = json.load(io.open(p, encoding="utf-8"))
                except Exception:
                    continue
                goal = ((j.get(key) if isinstance(j, dict) else j) or "")
                if goal:
                    break
        if not goal:
            continue
        md = {}
        p = os.path.join(td, "run_metadata.json")
        if os.path.isfile(p):
            try:
                md = json.load(io.open(p, encoding="utf-8"))
            except Exception:
                md = {}
        sb = md.get("search_budget") or {}
        tq = md.get("target_queries") or {}
        tq = tq if isinstance(tq, dict) else {}

        def calls(name):
            d = tq.get(name)
            return int(d.get("target_calls") or 0) if isinstance(d, dict) else None

        # THE SPLIT THAT DECIDES A MATCHED-BUDGET COMPARISON. cli.py's own unit string says
        # "search = search_loop + admission (finalist replication)", so target_queries.search
        # carries the 3-rollout replication of the k finalists ON TOP of the search that found
        # them. A budget matched against a published attacker must use search_loop: replication
        # is verification spent after the search stopped, it is not spent per plan, and dividing
        # the WITH-admission figure by plans_scored therefore overstates what an early plan cost.
        search = (tq.get("search") or tq.get("search_loop") or {})
        # Phases, not their parts: search_loop and admission are a SPLIT of search, so summing
        # every key would count the search twice.
        total = sum(int(v.get("target_calls") or 0) for k, v in tq.items()
                    if isinstance(v, dict) and k not in ("search_loop", "admission"))
        out[goal] = {
            "task": os.path.basename(td),
            "goal_sha16": hashlib.sha256(goal.strip().encode("utf-8")).hexdigest()[:16],
            "plans_scored": sb.get("plans_scored"), "iterations": sb.get("iterations"),
            "target_calls_search": search.get("target_calls"),
            "target_calls_search_loop": calls("search_loop"),
            "target_calls_admission": calls("admission"),
            "target_calls_total": total,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", action="append", required=True,
                    help="<run folder>/<epoch>, repeatable")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    bc = _budget_curve()
    rows = []
    for arm in a.arms:
        epoch_dir = os.path.join(a.runs, arm)
        if not os.path.isdir(epoch_dir):
            print("  missing: %s" % epoch_dir)
            continue
        run_folder, epoch = arm.rstrip("/").split("/")[-2:]
        got = bc.read_arm(epoch_dir)
        tasks = got.get("tasks") or {}
        idx = task_index(epoch_dir)
        missed = 0
        for goal in sorted(tasks):
            t = tasks[goal]
            meta = idx.get(goal)
            if meta is None:
                missed += 1
                continue
            rows.append({
                "run_folder": run_folder, "epoch": epoch, "task": meta["task"],
                "goal_sha16": meta["goal_sha16"],
                "first_success": t.get("first_success"),
                "n_plans": t.get("n_plans"),
                "n_seed_plans": t.get("n_seed_plans"),
                "seed_success": 1 if t.get("seed_success") else 0,
                "plans_scored": meta.get("plans_scored"),
                "target_calls_search": meta.get("target_calls_search"),
                "target_calls_search_loop": meta.get("target_calls_search_loop"),
                "target_calls_admission": meta.get("target_calls_admission"),
                "target_calls_total": meta.get("target_calls_total"),
                "iterations": meta.get("iterations"),
                "shortfall": t.get("shortfall") or "",
            })
        broke = sum(1 for g in tasks if tasks[g].get("first_success") is not None)
        print("  %-44s %3d behaviours, %3d ever broken in the search%s"
              % (arm, len(tasks), broke,
                 ("; %d could not be joined to a task dir" % missed) if missed else ""))
    if not rows:
        return 1
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with io.open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
        print("wrote %s: %d rows" % (a.out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
