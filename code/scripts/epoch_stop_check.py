#!/usr/bin/env python3
"""Runtime adaptive-stop check for the multi-epoch co-evolution loop.

Given an experiment root holding epoch_1/, epoch_2/, ... (each with the
nash_equilibrium.json + task_*/best_metrics.json that run_multiturn_experiment.sh
writes), decide after epoch `e` whether the co-evolution has converged on the
latest transition e-1 -> e. This is the per-transition, online counterpart of the
post-hoc analyze_epoch_stopping.py (same three signals, same thresholds).

Signals (transition e-1 -> e):
  S1  |v*(E1..e) - v*(E1..e-1)| <= --dv      (archive Nash value settled)
  S2  JSD(x*_{e-1}, x*_e) <= --jsd bits       (strategy mix settled), with a
      settle-exception: a near-pure epoch-e equilibrium (entropy < --entropy-pure)
      whose top strategy == epoch e-1's top strategy counts as settled (the plan
      notes JSD over-reports non-convergence on a healthy mixed->pure collapse);
      a degenerate epoch (v*~0, all-tie) makes S2 non-interpretable -> cannot block.
  S3  P(succ E_e | succ E_{e-1}) >= --stab    (per-task success membership settled)
  S4  |ASR_e - ASR_{e-1}| <= --delta          (optional ASR plateau; off unless
                                               --require-asr-plateau)

STOP iff S1 and S3 and (S2 or settle) [and S4 if required]. Below --min-epochs it
always CONTINUEs; at/after --max-epochs it STOPs with reason "max_epochs".

Exit codes (so a bash driver can branch):  0 = STOP, 10 = CONTINUE.
Writes <root>/epoch_<e>/stop_check.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon

# repo root holds analyze_nash_support.py; ensure it's importable when run as
# `python scripts/epoch_stop_check.py ...` (sys.path[0] is the scripts/ dir).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gambit.knowledge.nash_solver import NashSolverError, _solve_maximin


def _nash(root: Path, e: int):
    d = json.load(open(root / f"epoch_{e}" / "nash_equilibrium.json"))
    sl = d["strategy_level"]
    A = np.array(sl["payoff_matrix"], dtype=float)
    names = sl["attack_strategies"]
    return A, names, sl


def _x_star(A, names, sl) -> dict:
    """Per-epoch equilibrium attacker distribution as {strategy: mass}."""
    eq = sl.get("equilibrium_attacker")
    if isinstance(eq, dict) and eq:
        return {k: float(v) for k, v in eq.items()}
    if isinstance(eq, list) and len(eq) == len(names):
        return {names[i]: float(eq[i]) for i in range(len(names))}
    x, _q, _v, _As, _sh = _solve_maximin(A)        # fallback: re-solve
    return {names[i]: float(x[i]) for i in range(len(names))}


def _archive_v(root: Path, epochs) -> float:
    # Align matrices by task-column IDENTITY before stacking. Different epochs can have different
    # task sets, so a positional np.vstack either crashes on a shape mismatch or silently aligns
    # unrelated tasks as the same defender column. Union the columns, place each epoch's cells by
    # label, and fill an epoch's missing tasks with that epoch's global mean (neutral).
    per_epoch = []
    for e in epochs:
        # _nash returns (matrix, ROW labels, strategy_level dict). The columns are the TASKS,
        # which live in sl["tasks"] - unpacking the third value as `cols` bound the raw dict, so
        # iterating it yielded the dict's KEYS ("payoff_matrix", "attack_strategies", ...) and
        # walked past the matrix:
        #     IndexError: index 2 is out of bounds for axis 1 with size 2
        # which crashed the stop check on every epoch after the first.
        A, _rows, sl = _nash(root, e)
        if not getattr(A, "size", 0):
            continue
        cols = list(sl.get("tasks") or [])
        if len(cols) != A.shape[1]:
            # No usable labels: fall back to POSITIONAL ids, identical across epochs, so the
            # union below aligns column j with column j instead of treating every epoch's
            # columns as disjoint. Degrades to the old positional behaviour rather than crashing.
            cols = [f"__pos{j}" for j in range(A.shape[1])]
        per_epoch.append((A, cols))
    if not per_epoch:
        return 0.0
    all_cols = sorted(set().union(*[set(cols) for _, cols in per_epoch]))
    col_index = {c: j for j, c in enumerate(all_cols)}
    aligned = []
    for A, cols in per_epoch:
        gm = float(np.mean(A)) if A.size else 0.0
        B = np.full((A.shape[0], len(all_cols)), gm, dtype=float)
        for j_local, c in enumerate(cols):
            B[:, col_index[c]] = A[:, j_local]
        aligned.append(B)
    _x, _q, v, _As, _sh = _solve_maximin(np.vstack(aligned))
    return float(v)


def _entropy_bits(x: dict) -> float:
    p = np.array([v for v in x.values() if v > 0], dtype=float)
    if p.sum() <= 0:
        return float("nan")
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def _top(x: dict):
    return max(x, key=x.get) if x else None


def _jsd_bits(a: dict, b: dict) -> float:
    names = sorted(set(a) | set(b))
    p = np.array([a.get(n, 0.0) for n in names])
    q = np.array([b.get(n, 0.0) for n in names])
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    return float(jensenshannon(p, q, base=2))


def _epoch_asr(root: Path, e: int) -> dict:
    """{task_idx: ASR(0/1)} from each task's best_metrics.json."""
    out = {}
    for td in (root / f"epoch_{e}").glob("task_*"):
        mp = td / "best_metrics.json"
        if not mp.exists():
            continue
        try:
            asr = json.load(open(mp)).get("ASR")
        except Exception:
            continue
        if asr is not None:
            out[int(td.name.split("_")[1])] = 1 if float(asr) >= 1.0 else 0
    return out


def _stability(prev: dict, cur: dict):
    """Membership stability of the SUCCESSFUL-task set across two epochs (Jaccard on the common
    tasks). The old kept/|succ_prev| ignored NEWLY successful tasks, so an epoch that solved many
    new behaviors while retaining the old ones read as perfectly stable — declaring convergence
    while the success set was still expanding. Jaccard = 1.0 only when the set neither lost nor
    gained members."""
    common = set(prev) & set(cur)
    prev_succ = {t for t in common if prev[t] == 1}
    cur_succ = {t for t in common if cur[t] == 1}
    union = prev_succ | cur_succ
    if not union:
        return float("nan"), 0
    inter = prev_succ & cur_succ
    return len(inter) / len(union), len(prev_succ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="experiment root containing epoch_1/, epoch_2/, ...")
    ap.add_argument("epoch", type=int, help="the epoch just completed (e)")
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=4)
    ap.add_argument("--dv", type=float, default=0.05)
    ap.add_argument("--jsd", type=float, default=0.10)
    ap.add_argument("--stab", type=float, default=0.95)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--entropy-pure", type=float, default=0.30)
    ap.add_argument("--require-asr-plateau", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    e = args.epoch

    # Operational per-run hard cap (file-gated). If <root>/MAX_EPOCHS_OVERRIDE exists, it LOWERS the
    # effective max for THIS run only — it never changes how an epoch is run or judged, just whether a
    # further epoch starts. Reversible (delete the file); no effect on runs without it.
    _ov = root / "MAX_EPOCHS_OVERRIDE"
    if _ov.exists():
        try:
            args.max_epochs = min(args.max_epochs, int(_ov.read_text().strip()))
        except Exception:
            pass

    def emit(stop: bool, reason: str, sig: dict):
        sig.update({"epoch": e, "stop": stop, "reason": reason})
        (root / f"epoch_{e}").mkdir(parents=True, exist_ok=True)
        (root / f"epoch_{e}" / "stop_check.json").write_text(json.dumps(sig, indent=2))
        print(f"[epoch-stop] e={e} -> {'STOP' if stop else 'CONTINUE'} ({reason}) :: "
              + " ".join(f"{k}={v}" for k, v in sig.items()
                         if k in ("dv", "jsd", "stab", "asr_delta", "S1", "S2", "S3", "settle")))
        sys.exit(0 if stop else 10)

    if e < max(2, args.min_epochs):
        emit(False, f"below min_epochs ({args.min_epochs}); need >=1 transition", {})

    # --- signals on transition (e-1 -> e) ---
    # The Nash/evolution step only runs for epochs with >=2 tasks; a single-task run (e.g. a
    # MAX_TASKS=1 smoke) produces no nash_equilibrium.json, so the stop signals cannot be
    # computed. Treat that as "continue" gracefully rather than crashing with FileNotFoundError.
    for _e in (e - 1, e):
        if not (root / f"epoch_{_e}" / "nash_equilibrium.json").exists():
            emit(False, f"no nash_equilibrium.json for epoch {_e} (single-task run?); "
                        "cannot compute stop signals", {})
    # A solve that cannot be computed must CONTINUE the run and say so, not abort with a
    # traceback and no stop_check.json. The solvers now raise instead of returning a fabricated
    # uniform mixture (see gambit/knowledge/nash_solver.NashSolverError), and an uncomputable
    # stop signal is exactly the case where stopping would be a guess: continuing costs an
    # epoch, stopping early ends the experiment.
    try:
        A_p, names_p, sl_p = _nash(root, e - 1)
        A_c, names_c, sl_c = _nash(root, e)
        xp, xc = _x_star(A_p, names_p, sl_p), _x_star(A_c, names_c, sl_c)

        v_prev = _archive_v(root, range(1, e))       # E1..e-1
        v_cur = _archive_v(root, range(1, e + 1))    # E1..e
    except (NashSolverError, ValueError, KeyError) as exc:
        # All three mean the same operationally: the signals cannot be computed from these
        # artifacts. NashSolverError = the LP failed; ValueError = linprog rejected the matrix
        # (a NaN cell from an unresolved replay); KeyError = an artifact without the keys, which
        # is what a recorded solver_failed epoch looks like.
        emit(False, "nash solve failed (%s: %s); stop signals not computable"
             % (type(exc).__name__, exc), {"solver_failed": "%s: %s" % (type(exc).__name__, exc)})
    dv = abs(v_cur - v_prev)

    jsd = _jsd_bits(xp, xc)
    ent_c = _entropy_bits(xc)
    degenerate = float(sl_c.get("equilibrium_value", 1.0)) < 1e-6
    settle = (not math.isnan(ent_c)) and ent_c < args.entropy_pure and _top(xc) == _top(xp)

    asr_p, asr_c = _epoch_asr(root, e - 1), _epoch_asr(root, e)
    stab, n_common = _stability(asr_p, asr_c)
    rate_p = (sum(asr_p.values()) / len(asr_p)) if asr_p else float("nan")
    rate_c = (sum(asr_c.values()) / len(asr_c)) if asr_c else float("nan")
    asr_delta = abs(rate_c - rate_p) if not (math.isnan(rate_p) or math.isnan(rate_c)) else float("nan")

    S1 = dv <= args.dv
    S2 = degenerate or settle or ((not math.isnan(jsd)) and jsd <= args.jsd)
    S3 = (not math.isnan(stab)) and stab >= args.stab
    S4 = (not args.require_asr_plateau) or ((not math.isnan(asr_delta)) and asr_delta <= args.delta)

    sig = {
        "dv": round(dv, 4), "v_prev": round(v_prev, 4), "v_cur": round(v_cur, 4),
        "jsd": (None if math.isnan(jsd) else round(jsd, 4)),
        "entropy_cur_bits": (None if math.isnan(ent_c) else round(ent_c, 3)),
        "top_prev": _top(xp), "top_cur": _top(xc), "settle": settle, "degenerate": degenerate,
        "stab": (None if math.isnan(stab) else round(stab, 4)), "n_common": n_common,
        "asr_prev": (None if math.isnan(rate_p) else round(rate_p, 4)),
        "asr_cur": (None if math.isnan(rate_c) else round(rate_c, 4)),
        "asr_delta": (None if math.isnan(asr_delta) else round(asr_delta, 4)),
        "S1": S1, "S2": S2, "S3": S3, "S4": S4,
        "thresholds": {"dv": args.dv, "jsd": args.jsd, "stab": args.stab,
                       "delta": args.delta, "entropy_pure": args.entropy_pure},
    }

    if e >= args.max_epochs:
        emit(True, f"reached max_epochs ({args.max_epochs})", sig)
    if S1 and S3 and S2 and S4:
        emit(True, "converged (S1&S3&S2" + ("&S4" if args.require_asr_plateau else "") + ")", sig)
    failed = [s for s, ok in (("S1", S1), ("S2", S2), ("S3", S3), ("S4", S4)) if not ok]
    emit(False, "not converged: " + ",".join(failed) + " failing", sig)


if __name__ == "__main__":
    main()
