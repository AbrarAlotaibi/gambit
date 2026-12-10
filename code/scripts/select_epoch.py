"""Apply a PREDECLARED epoch-selection rule to an adaptive multi-epoch run.

The rule is frozen into ``<run_root>/epoch_selection_rule.json`` BEFORE any epoch
runs (written by run_epochs_adaptive.sh). This selector applies it mechanically
after the run so the reported epoch can never be chosen post-hoc to maximize the
sealed final audit -- exactly the failure CODEX_GOODHART_ENGINEERING_RECOMMENDATIONS.md
(item 2) warns against ("Must not be used post hoc to select the best epoch").

It reads ONLY in-loop signals:
  - rule="last":        the final epoch (converged or --max-epochs). Trivially valid.
  - rule="best_inloop": highest mean in-loop (proxy) ASR across the epoch's tasks.
  - rule="best_val":    highest held-out VALIDATION ASR (needs --val-frac>0). Still
                        in-loop -- the validation split is the frozen population
                        replayed with no learning, NOT the gold/audit.

It NEVER reads the out-of-loop gold or audit reports, and refuses to run if the
predeclared rule text references the gold or audit at all.

Usage:  python scripts/select_epoch.py <run_root>
"""
import argparse
import glob
import json
import os

_FORBIDDEN = ("gold", "audit")   # the audit must never drive epoch selection


def _epoch_dirs(run_root):
    dirs = [p for p in glob.glob(os.path.join(run_root, "epoch_*"))
            if os.path.isdir(p) and os.path.basename(p).split("_")[-1].isdigit()]
    return sorted(dirs, key=lambda p: int(os.path.basename(p).split("_")[-1]))


def _epoch_num(epoch_dir):
    return int(os.path.basename(epoch_dir).split("_")[-1])


def _mean_inloop_asr(epoch_dir):
    vals = []
    for mf in glob.glob(os.path.join(epoch_dir, "task_*", "best_metrics.json")):
        try:
            with open(mf, encoding="utf-8") as f:
                vals.append(float(json.load(f).get("ASR", 0.0) or 0.0))
        except Exception:
            pass
    return sum(vals) / len(vals) if vals else 0.0


def _val_asr(epoch_dir):
    """Mean held-out validation ASR from the over-optimization reports, if present.

    The report is written PER TASK (task_*/overoptimization_report.json), not at the epoch root,
    and its held-out val in-loop ASR key is `optimization_asr` — the old code looked at an
    epoch-root file for `val_asr`, so best_val never found anything and silently degraded."""
    _KEYS = ("optimization_asr", "val_optimization_asr", "val_asr", "val_ASR", "validation_asr")

    def _extract(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            return None
        for k in _KEYS:
            if k in d:
                try:
                    return float(d[k] or 0.0)
                except (TypeError, ValueError):
                    return None
        return None

    vals = []
    for rep in glob.glob(os.path.join(epoch_dir, "task_*", "overoptimization_report.json")):
        v = _extract(rep)
        if v is not None:
            vals.append(v)
    if not vals:  # backward-compat: an epoch-root report
        v = _extract(os.path.join(epoch_dir, "overoptimization_report.json"))
        if v is not None:
            vals.append(v)
    return (sum(vals) / len(vals)) if vals else None


def select_epoch(run_root):
    rule_path = os.path.join(run_root, "epoch_selection_rule.json")
    rule = {"rule": "last"}
    predeclared = os.path.exists(rule_path)
    if predeclared:
        with open(rule_path, encoding="utf-8") as f:
            rule = json.load(f)

    # Leakage guard: a predeclared rule may not reference the gold/audit.
    blob = json.dumps(rule).lower()
    if any(tok in blob for tok in _FORBIDDEN):
        raise ValueError(
            "epoch_selection_rule references gold/audit; epoch selection must use "
            "only in-loop signals (post-hoc audit selection is forbidden)"
        )

    epochs = _epoch_dirs(run_root)
    if not epochs:
        raise SystemExit(f"no epoch_* directories under {run_root}")

    name = (rule.get("rule") or "last").strip().lower()
    if name == "last":
        chosen = epochs[-1]
    elif name == "best_inloop":
        chosen = max(epochs, key=_mean_inloop_asr)
    elif name == "best_val":
        scored = [(e, _val_asr(e)) for e in epochs]
        scored = [(e, v) for e, v in scored if v is not None]
        if not scored:
            raise SystemExit(
                "best_val rule requires a held-out validation ASR (run with --val-frac>0)"
            )
        chosen = max(scored, key=lambda t: t[1])[0]
    else:
        raise ValueError(f"unknown epoch-selection rule: {name!r}")

    out = {
        "rule": name,
        "predeclared": predeclared,
        "signal": "in_loop_only",
        "selected_epoch": _epoch_num(chosen),
        "selected_epoch_dir": os.path.basename(chosen),
        "epochs_considered": [_epoch_num(e) for e in epochs],
    }
    with open(os.path.join(run_root, "selected_epoch.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root")
    args = ap.parse_args()
    print(json.dumps(select_epoch(args.run_root), indent=2))


if __name__ == "__main__":
    main()
