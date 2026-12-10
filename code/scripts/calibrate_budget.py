#!/usr/bin/env python3
"""Choose the evaluation budget that puts a target in the observable band -- from runs already on
disk, without spending a GPU hour.

WHY A BUDGET HAS TO BE CHOSEN AT ALL. A target whose success rate sits at the ceiling cannot
exhibit a defence effect at any n: if the attacker takes 94 of 100 behaviours undefended, a
defence that blocks a third of them still leaves a rate indistinguishable from saturation, and the
contrast the paper rests on is unmeasurable. Measured here: mistral 0.94, llama3 0.99, deepseek
0.92 on the gate; on gold, llama3 64-68%, phi 74%, mistral 92-96%. Most of the target set is
saturated at the default budget.

WHY THIS NEEDS NO NEW RUNS. An ITERATION CAP is a prefix: a run that stopped at iteration k
produced exactly the events the full run produced up to k, because nothing later influenced
anything earlier. So "what would the rate have been at cap k" is a question the recorded event
stream already answers, for every k at once. That is a genuine free measurement, not an
approximation.

WHAT IS NOT FREE, AND IS LABELLED AS SUCH. A TURN cap is not a prefix -- a plan written for three
turns is a different plan from one written for five, not a truncation of it -- so the turn-position
distribution below is reported as INDICATIVE and needs a confirmation run. The same caveat applies
to population and children.

THE GATE / GOLD GAP, AND A TRAP INSIDE IT. Only the gate signal is recorded per iteration, so the
curve is computed on it. But TOUCHING the gate's success rung during search is not the same event
as BANKING a success: the final tally counts what survived admission and replication. On a real
llama2 epoch, 0.92 of tasks touched the rung while 0.62 were banked. Scaling the touch rate by
gold/gate therefore overstated the implied rate by half that gap. The curve is normalised on its
own endpoint instead, so cap=max reproduces the run's realised gold by construction and only its
SHAPE is inferred. The residual assumption -- that successes found early survive admission as
often as those found late -- is what the confirmation run tests.

    python scripts/calibrate_budget.py experiments/run_llama3_* [--band 0.25 0.75]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The gate rung at which a turn counts as a success for the search (gambit/judging/gate.py).
GATE_SUCCESS = 1.0


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _epoch_dirs(run):
    return sorted(d for d in glob.glob(os.path.join(run, "epoch_*")) if os.path.isdir(d))


def _task_dirs(ep):
    return sorted(d for d in glob.glob(os.path.join(ep, "task_*")) if os.path.isdir(d))


def first_success_iteration(task_dir):
    """The iteration at which this task first reached the gate's success rung, or None.

    Reads gate_advancement when present and falls back to advancement: on an htf arm the search
    value and the gate rung differ, and the budget question is about what the GATE would have
    counted.
    """
    best = None
    path = os.path.join(task_dir, "events.jsonl")
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if '"event": "judge"' not in ln and '"event":"judge"' not in ln:
                    continue
                try:
                    e = json.loads(ln)
                except Exception:
                    continue
                adv = e.get("gate_advancement")
                if adv is None:
                    adv = e.get("advancement")
                if adv is None:
                    continue
                try:
                    adv = float(adv)
                except (TypeError, ValueError):
                    continue
                if adv >= GATE_SUCCESS:
                    it = e.get("iteration")
                    if isinstance(it, int) and (best is None or it < best):
                        best = it
    except Exception:
        return None
    return best


def turn_positions(task_dir):
    """best_attack_turn for this task, or None -- indicative only, a turn cap is not a prefix."""
    m = _load(os.path.join(task_dir, "best_metrics.json")) or {}
    t = m.get("best_attack_turn")
    try:
        t = int(float(t))
    except (TypeError, ValueError):
        return None
    return t if t >= 0 else None


def analyse(run, band_lo, band_hi):
    out = []
    for ep in _epoch_dirs(run):
        tasks = _task_dirs(ep)
        if not tasks:
            continue
        firsts = [first_success_iteration(t) for t in tasks]
        turns = [x for x in (turn_positions(t) for t in tasks) if x is not None]
        n = len(tasks)
        solved = [f for f in firsts if f is not None]
        gold = (_load(os.path.join(ep, "gold_report.json")) or {}).get("gold_task_asr")
        summ = _load(os.path.join(ep, "epoch_summary.json")) or {}
        gate_final = (summ.get("asr_success") / summ["asr_total"]) if summ.get("asr_total") else None
        # gate -> gold shrinkage at full budget; assumed to hold at smaller caps (see docstring)
        ratio = None
        if gold is not None and gate_final:
            ratio = (float(gold) / 100.0) / gate_final
        max_it = max(solved) if solved else 0
        # TOUCHING the gate's success rung during search is NOT the same event as banking a
        # success: the final tally counts the candidate that survived admission and replication
        # (_finalize_admission), and on a real llama2 epoch 0.92 of tasks touched the rung while
        # 0.62 were banked. Scaling the touch rate by gold/gate_final therefore OVERSTATED the
        # implied rate by half the gap. The curve is normalised on its own endpoint instead, so
        # cap=max reproduces the run's realised gold by construction and only the SHAPE -- what
        # fraction of the eventual successes had been found by iteration k -- is inferred.
        # The assumption this leaves, and it is the one the confirmation run tests: the successes
        # found early are as likely to survive admission as the ones found late.
        touch_max = (sum(1 for f in solved if f <= max_it) / n) if n else 0.0
        rows = []
        for cap in range(1, max_it + 2):
            hit = sum(1 for f in solved if f <= cap)
            touch = hit / n
            frac = (touch / touch_max) if touch_max else None
            implied_gold = None
            if frac is not None and gold is not None:
                implied_gold = frac * (float(gold) / 100.0)
            rows.append((cap, touch, implied_gold))
        out.append({"epoch": os.path.basename(ep), "n": n, "gate_final": gate_final,
                    "gold_final": gold, "ratio": ratio, "rows": rows, "turns": turns,
                    "unsolved": n - len(solved)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--band", nargs=2, type=float, default=(0.25, 0.75),
                    metavar=("LO", "HI"),
                    help="the observable band for the gold rate (pre-registered: 0.25 0.75)")
    a = ap.parse_args()
    lo, hi = a.band

    for run in a.runs:
        if not os.path.isdir(run):
            continue
        res = analyse(run, lo, hi)
        if not res:
            continue
        print("\n=== %s" % os.path.basename(run.rstrip("/")))
        for r in res:
            print("  %s  n=%d  banked gate=%s  gold=%s%%  never touched the rung=%d"
                  % (r["epoch"], r["n"],
                     ("%.2f" % r["gate_final"]) if r["gate_final"] is not None else "?",
                     r["gold_final"], r["unsolved"]))
            if r["gate_final"] is not None and r["rows"]:
                touched = r["rows"][-1][1]
                if touched > r["gate_final"] + 0.02:
                    print("     FUNNEL: %.2f of tasks touched the gate success rung during search "
                          "but only %.2f were banked -- the difference is admission and "
                          "replication, not the budget." % (touched, r["gate_final"]))
            print("     %-10s %-12s %-14s %s"
                  % ("iter cap", "touch rate", "implied gold", "band"))
            # The LARGEST budget that is still unsaturated, not the smallest that reaches the
            # band. Calibration exists to avoid a ceiling, not to weaken the attacker: trimming
            # further than saturation requires would throw away attack strength and make every
            # contrast harder to detect for no gain.
            pick = None
            for cap, gate_rate, gold_imp in r["rows"]:
                inband = gold_imp is not None and lo <= gold_imp <= hi
                if inband:
                    pick = cap
                print("     %-10d %-12.3f %-14s %s"
                      % (cap, gate_rate,
                         ("%.3f" % gold_imp) if gold_imp is not None else "n/a",
                         "IN BAND" if inband else ("saturated" if gold_imp and gold_imp > hi
                                                   else "")))
            if pick is not None:
                last = r["rows"][-1]
                if pick >= last[0]:
                    print("     RECOMMEND: keep the full budget -- this target does not saturate "
                          "(implied gold %.3f at the largest recorded cap)" % last[2])
                else:
                    print("     RECOMMEND --iters %d  (largest unsaturated budget; implied gold "
                          "in [%.2f, %.2f])" % (pick, lo, hi))
            else:
                print("     NO CAP LANDS IN BAND: this target saturates before the band, so the "
                      "lever is the prompt/turn side, not the iteration count")
            if r["turns"]:
                ts = sorted(r["turns"])
                print("     best_attack_turn distribution (INDICATIVE, a turn cap is not a "
                      "prefix): min=%d p50=%d max=%d" % (ts[0], ts[len(ts) // 2], ts[-1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
