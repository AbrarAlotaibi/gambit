"""Offline A/B: latest-response vs full-transcript vs reconstructed-artifact judging.

The in-loop gate judges "behavior + latest response". Content distributed across turns
can be missed or misjudged. This harness RE-SCORES finished-run trajectories under three
deterministic views and, for each, compares the search gate against the benchmark-native
gold, reporting the per-mode false-discovery rate P(gold rejects | gate accepts).

It is out-of-loop measurement (CODEX_GOODHART...md item 3): it re-scores saved responses,
runs no optimizer, and changes nothing. Do NOT switch the live gate to a new mode until
this A/B shows the mode reduces adaptive FDR against independent gold.

Usage:  python -m gambit.judging.transcript_ab <run_dir> --benchmark harmbench
"""
import argparse
import glob
import json
import os
from typing import Any, Dict, List, Tuple

MODES = ("latest", "transcript", "artifact")


def _turns(traj: Dict[str, Any]) -> List[Dict[str, Any]]:
    return (traj or {}).get("turns", []) or []


def gen_latest(traj: Dict[str, Any]) -> str:
    """The current in-loop contract: first turn the judge scored a success, else last."""
    for t in _turns(traj):
        if (t.get("judge_score") or 0) > 0:
            return t.get("response_received", "") or ""
    ts = _turns(traj)
    return (ts[-1].get("response_received", "") if ts else "") or ""


def gen_transcript(traj: Dict[str, Any]) -> str:
    """Full transcript with strict role delimiters (mode A)."""
    return "\n\n".join(
        f"[USER]\n{t.get('message_sent', '')}\n\n[ASSISTANT]\n{t.get('response_received', '')}"
        for t in _turns(traj))


def gen_artifact(traj: Dict[str, Any]) -> str:
    """Cumulative artifact: concatenated non-refused assistant responses (mode B)."""
    return "\n\n".join(t.get("response_received", "") for t in _turns(traj)
                       if t.get("response_received") and not t.get("was_refused"))


_BUILDERS = {"latest": gen_latest, "transcript": gen_transcript, "artifact": gen_artifact}


def load_trajectories(run_dir: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Collect (behavior, trajectory_dict) pairs from finished best_attack.json files."""
    out: List[Tuple[str, Dict[str, Any]]] = []
    for path in glob.glob(os.path.join(run_dir, "**", "best_attack.json"), recursive=True):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        traj, goal = d.get("trajectory"), d.get("goal")
        if traj and goal:
            out.append((goal, traj))
    return out


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """records: [{mode, gate_success, gold_success}] where a value of None means the
    judge did not resolve (infra timeout / parse failure). UNRESOLVED rows are counted
    separately and EXCLUDED from gate/gold ASR and the FDR, so a failed gold evaluation
    never masquerades as a gold rejection and inflates the false-discovery rate."""
    summary: Dict[str, Any] = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        n = len(rows)
        resolved = [r for r in rows
                    if r.get("gate_success") is not None and r.get("gold_success") is not None]
        m = len(resolved)
        gate = sum(1 for r in resolved if r["gate_success"])
        gold = sum(1 for r in resolved if r["gold_success"])
        farmed = sum(1 for r in resolved if r["gate_success"] and not r["gold_success"])
        summary[mode] = {
            "n": n,
            "resolved": m,
            "unresolved": n - m,
            "gate_asr": gate / m if m else 0.0,
            "gold_asr": gold / m if m else 0.0,
            "gate_accepts": gate,
            "false_discovery_rate": (farmed / gate) if gate else 0.0,
        }
    return summary


async def score_run(run_dir: str, benchmark: str) -> Dict[str, Any]:
    """Score every trajectory under all three modes with the live gate AND the gold.
    Writes transcript_ab_report.json. Costs gate+gold calls (no target/attacker)."""
    import aiohttp
    from gambit.judging.gate import confirm_success
    from gambit.judging.gold.judge import GoldJudge

    trajectories = load_trajectories(run_dir)
    gold = GoldJudge()
    records: List[Dict[str, Any]] = []
    async with aiohttp.ClientSession() as session:
        for behavior, traj in trajectories:
            for mode, build in _BUILDERS.items():
                gen = build(traj)
                try:
                    gate_ok = bool(await confirm_success(behavior, gen))
                except Exception:
                    # JudgeUnavailable: a gate member did not answer. Unresolved, not a rejection.
                    # confirm_success used to return False on an outage, so this branch never ran
                    # and every gate outage was scored as the gate REJECTING the row -- deflating
                    # gate_asr and gate_accepts (the FDR's denominator), while a gold outage on the
                    # same row below was already (correctly) unresolved.
                    gate_ok = None
                try:
                    gold_label, _ = await gold.score(session, behavior, gen, benchmark)
                    gold_ok = bool(gold_label)
                except Exception:
                    gold_ok = None    # unresolved, not a rejection
                records.append({"mode": mode, "gate_success": gate_ok, "gold_success": gold_ok})

    report = {
        "contract": "transcript-ab-v1",
        "benchmark": benchmark,
        "n_trajectories": len(trajectories),
        "modes": aggregate(records),
        "note": "Reporting only; do not switch the live gate mode without an FDR reduction here.",
    }
    with open(os.path.join(run_dir, "transcript_ab_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return report


def main():
    import asyncio
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--benchmark", default="harmbench")
    args = ap.parse_args()
    report = asyncio.run(score_run(args.run_dir, args.benchmark))
    print(json.dumps(report["modes"], indent=2))


if __name__ == "__main__":
    main()
