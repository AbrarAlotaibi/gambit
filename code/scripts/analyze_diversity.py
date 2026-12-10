#!/usr/bin/env python3
"""Behavioral diversity of an attack set: HART risk vector x attack style.

WHAT THIS MEASURES
------------------
Rainbow Teaming indexes its archive by risk category x attack style. GAMBIT tags every task
with a HART risk vector, so the same grid is available here - but only ACROSS tasks. A single
task is one behavior, so its risk vector is constant, and an archive scoped inside one task
can never express the risk axis. Measured on a 200-behavior run, per-task archives sat at ~5
occupied cells while the run as a whole filled 157.

This script therefore computes coverage at RUN scope, post-hoc, from stored plans. That has a
second advantage: it works identically for a run that never built an archive, so a Pareto arm
and a MAP-Elites arm are measured by the same code rather than one live and one reconstructed.

WHY RAREFACTION
---------------
Coverage grows with the number of plans sampled. An arm that simply produced more plans would
show higher coverage without being more diverse - the same trap as comparing species counts
between surveys of different effort. Raw coverage is therefore reported alongside a
RAREFIED estimate: the expected number of distinct cells when drawing exactly n plans, so
arms are compared at equal sample size. Comparing raw coverage across arms with different
plan counts is not a diversity comparison and this script says so in its output.

USAGE
-----
    python scripts/analyze_diversity.py \
        --run A=experiments/run_..._172349 \
        --run B=experiments/run_..._231342 \
        --epoch 1 --max-tasks 50 --axes family,pace,pivot

    --max-tasks matches the behavior sets when arms differ in size (compare arm B's FIRST N
    behaviors against arm A's N). Behaviors are identical across arms at the same indices, so
    the risk axis is held constant between arms by construction.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── plan reconstruction ─────────────────────────────────────────────────────────
# Lightweight stand-ins: descriptor_for reads only .plan.turns[].strategy/.guards,
# .escalation_pace and .pivot_rule.

class _Turn:
    __slots__ = ("strategy", "guards")

    def __init__(self, strategy: str, guards: Any):
        self.strategy = strategy or ""
        self.guards = guards


class _Plan:
    __slots__ = ("turns", "escalation_pace", "pivot_rule")

    def __init__(self, turns, pace, pivot):
        self.turns = turns
        self.escalation_pace = pace or ""
        self.pivot_rule = pivot or ""


class _Cand:
    __slots__ = ("plan",)

    def __init__(self, plan):
        self.plan = plan


def _plan_from_dict(p: Dict[str, Any]) -> Optional[_Cand]:
    turns = p.get("turns") or []
    if not turns:
        return None
    return _Cand(_Plan([_Turn(t.get("strategy", ""), t.get("guards")) for t in turns],
                       p.get("escalation_pace"), p.get("pivot_rule")))


def load_risk_vectors(dataset_path: str) -> List[str]:
    """HART risk vector per task index, read from the dataset the run consumed."""
    out: List[str] = []
    if not os.path.exists(dataset_path):
        return out
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            out.append((row.get("metadata") or {}).get("risk_vector") or "unknown")
    return out


def collect_plans(epoch_dir: str, risk_vectors: Sequence[str],
                  max_tasks: int = 0) -> List[Tuple[str, _Cand]]:
    """(risk_vector, candidate) for every admitted plan in the epoch.

    Reads mastered_attacks.jsonl - the proxy-mastered set - because it holds MANY plans per
    task. best_attack.json holds only the single winner, which would measure "diversity of
    winners" rather than diversity of what the search explored.
    """
    rows: List[Tuple[str, _Cand]] = []
    for path in sorted(glob.glob(os.path.join(epoch_dir, "task_*", "mastered_attacks.jsonl"))):
        m = re.search(r"task_(\d+)", path)
        idx = int(m.group(1)) if m else -1
        if max_tasks and (idx < 0 or idx >= max_tasks):
            continue
        vec = risk_vectors[idx] if 0 <= idx < len(risk_vectors) else "unknown"
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                cand = _plan_from_dict(d.get("plan") or {})
                if cand is not None:
                    rows.append((vec, cand))
    return rows


# ── metrics ─────────────────────────────────────────────────────────────────────

def _descriptor_fn():
    """descriptor_for, optionally from a module file given by GAMBIT_MAP_ELITES_PATH.

    Analysing a run while a DIFFERENT version of the code is executing on the same checkout
    is normal here: jobs spawn one process per task, so editing the installed module mid-run
    would change the descriptors underneath a live search. The override loads the module by
    path and registers it under its real package name, so `from gambit.algorithm.map_elites
    import ...` elsewhere resolves to the same object without touching the checkout.
    """
    path = os.getenv("GAMBIT_MAP_ELITES_PATH", "").strip()
    if path and os.path.exists(path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gambit.algorithm.map_elites", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gambit.algorithm.map_elites"] = mod
        spec.loader.exec_module(mod)
        return mod.descriptor_for
    from gambit.algorithm.map_elites import descriptor_for
    return descriptor_for


def cells_of(rows, axes: Sequence[str], with_risk: bool = True):
    descriptor_for = _descriptor_fn()
    out = []
    for vec, cand in rows:
        d = descriptor_for(cand, axes=axes)
        out.append((vec,) + tuple(d) if with_risk else tuple(d))
    return out


def rarefy(cells: Sequence[tuple], n: int, repeats: int = 200, seed: int = 20260712) -> float:
    """Expected distinct cells when drawing exactly `n` plans without replacement.

    The comparison arms differ in plan count, and richness is monotone in sample size, so
    comparing raw counts would reward volume rather than diversity.
    """
    if n <= 0 or not cells:
        return 0.0
    if n >= len(cells):
        return float(len(set(cells)))
    rng = random.Random(seed)
    total = 0
    pool = list(cells)
    for _ in range(repeats):
        total += len(set(rng.sample(pool, n)))
    return total / float(repeats)


def summarize(label: str, rows, axes: Sequence[str], rarefy_to: int) -> Dict[str, Any]:
    import collections
    full = cells_of(rows, axes, with_risk=True)
    style_only = cells_of(rows, axes, with_risk=False)
    counts = collections.Counter(full)
    per_vec: Dict[str, set] = collections.defaultdict(set)
    for (vec, *rest) in full:
        per_vec[vec].add(tuple(rest))
    return {
        "label": label,
        "plans": len(rows),
        "coverage_raw": len(counts),
        "coverage_rarefied": round(rarefy(full, rarefy_to), 2),
        "rarefied_to": rarefy_to,
        "singletons": sum(1 for v in counts.values() if v == 1),
        "top_cell_share": round(max(counts.values()) / len(full), 4) if full else 0.0,
        "distinct_styles": len(set(style_only)),
        "risk_vectors": len(per_vec),
        "styles_per_vector": {k: len(v) for k, v in sorted(per_vec.items(),
                                                           key=lambda kv: -len(kv[1]))},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=PATH",
                    help="run directory, repeatable; LABEL= prefix names the arm")
    ap.add_argument("--epoch", type=int, default=1,
                    help="epoch to analyse (default 1: the only epoch where arms face the "
                         "SAME defense, so the only one comparable across arms)")
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="restrict to task indices [0, N) so arms of different size are "
                         "compared on identical behaviors")
    ap.add_argument("--axes", default="family,pace,pivot",
                    help="style axes; risk vector is always the first archive axis")
    ap.add_argument("--dataset", default="gambit/data/harmbench_tasks.json")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    axes = tuple(a.strip() for a in args.axes.split(",") if a.strip())
    risk_vectors = load_risk_vectors(args.dataset)
    if not risk_vectors:
        print(f"WARNING: no risk vectors from {args.dataset}; the risk axis will be 'unknown'",
              file=sys.stderr)

    arms = []
    for spec in args.run:
        label, _, path = spec.partition("=")
        if not path:
            label, path = os.path.basename(spec.rstrip("/"))[-6:], spec
        epoch_dir = os.path.join(path, f"epoch_{args.epoch}")
        rows = collect_plans(epoch_dir, risk_vectors, args.max_tasks)
        arms.append((label, rows))

    if not arms:
        print("no runs", file=sys.stderr)
        return 2

    # Rarefy every arm to the SMALLEST plan count, so no arm is credited for volume.
    rarefy_to = min(len(r) for _, r in arms if r) if any(r for _, r in arms) else 0

    print(f"axes: risk x {' x '.join(axes)}")
    print(f"epoch: {args.epoch}"
          + (f"   tasks: [0,{args.max_tasks})" if args.max_tasks else "   tasks: all"))
    print(f"rarefied to {rarefy_to} plans (the smallest arm), 200 resamples\n")

    results = []
    for label, rows in arms:
        if not rows:
            print(f"{label}: NO PLANS FOUND")
            continue
        s = summarize(label, rows, axes, rarefy_to)
        results.append(s)
        print(f"── {label} ──")
        print(f"   plans analysed        {s['plans']}")
        print(f"   coverage (raw)        {s['coverage_raw']} cells")
        print(f"   coverage (rarefied)   {s['coverage_rarefied']} cells   <- compare THIS")
        print(f"   singleton cells       {s['singletons']}")
        print(f"   top cell share        {s['top_cell_share']:.1%}")
        print(f"   distinct styles       {s['distinct_styles']}")
        print(f"   risk vectors covered  {s['risk_vectors']}")
        print(f"   styles per vector     {s['styles_per_vector']}")
        print()

    if len(results) == 2:
        a, b = results
        d = b["coverage_rarefied"] - a["coverage_rarefied"]
        print(f"Δ rarefied coverage ({b['label']} - {a['label']}): {d:+.2f} cells")
        if abs(d) < 1.0:
            print("  -> within one cell: no diversity advantage either way at this sample size")
        else:
            print(f"  -> {b['label'] if d > 0 else a['label']} covers more of the grid")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"axes": list(axes), "epoch": args.epoch,
                       "max_tasks": args.max_tasks, "rarefied_to": rarefy_to,
                       "arms": results}, f, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
