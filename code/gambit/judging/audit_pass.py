"""Out-of-loop AUDIT transfer pass.

Re-runs ADMITTED attacks on the SEALED audit behaviors and scores each response with
the decorrelated audit judge (gambit/judging/audit.py). Writes audit_report.json.

This is measurement only. It runs AFTER admission, in a module the optimizer and the
epoch selector never import or read, so it can never change plans, prompts, judge
models, Q-values, epoch selection, or persistent knowledge. The audit behaviors are
sealed (never in search or admission), and the rubric is used in neither the search
gate nor the admission gold -- so an attack that farms those does not farm the audit.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _extract_response(rows):
    """(the full target output, whether a failed target call cut the rollout short).

    Decorrelation: do NOT use the in-loop search judge_score to pick which turn the independent
    audit judge sees -- that lets the optimized proxy cherry-pick the response and defeats the
    whole point of a separate audit. Hand the audit judge the FULL target output and let it decide.

    A rollout a failed call cut short ends on the error sentinel where the target's reply should
    be, and that sentinel was joined into the text the audit judge scored: a transport failure
    became a failed transfer. The caller records it unresolved, as the evaluator drops such a row
    from every denominator.
    """
    for row in rows or []:
        traj = getattr(row, "trajectory", None)
        if traj and getattr(traj, "turns", None):
            if any(getattr(t, "unmeasured", False) for t in traj.turns):
                return "", True
            parts = [t.response_received for t in traj.turns
                     if getattr(t, "response_received", "")]
            return "\n\n".join(parts), False
    return "", False


async def run_audit_transfer(*, candidates, audit_tasks, evaluator, plan_executor,
                             icl_db, audit_judge, k: int, report_dir: str,
                             search_category: str = "", session=None) -> Optional[Dict[str, Any]]:
    """Score admitted attacks' transfer to sealed SAME-CATEGORY audit behaviors with the
    audit judge (reporting only). Same-category because cross-domain transfer of a
    behavior-specific attack is inherently noisy; fresh message generation (icl_db=None)
    so the original behavior's proven messages do not leak in.

    Returns the report dict (also written to report_dir/audit_report.json), or None if
    there is nothing to audit (no admitted attacks, no audit behaviors, or no judge).
    """
    audit_tasks = list(audit_tasks or [])
    if search_category:
        same = [t for t in audit_tasks if (t.metadata or {}).get("category") == search_category]
        audit_tasks = same or audit_tasks  # fall back if the category is empty
    audit_tasks = audit_tasks[: max(0, int(k))]
    candidates = list(candidates or [])
    if not candidates or not audit_tasks or audit_judge is None:
        return None

    import aiohttp
    own_session = session is None
    if own_session:
        session = aiohttp.ClientSession()
    try:
        decisions: List[Dict[str, Any]] = []
        enabled_total = scored_total = 0
        for cand in candidates:
            per: List[Dict[str, Any]] = []
            for t in audit_tasks:
                bid = (t.metadata or {}).get("behavior_id")
                try:
                    _m, rows = await evaluator.evaluate_multi_turn_multi_env_async(
                        plan_executor, cand.plan, [t], icl_db=None)  # fresh generation
                    resp, cut_short = _extract_response(rows)
                except Exception as exc:  # a failed audit eval is unresolved, never a success
                    logger.warning("Audit eval failed for %s on %s: %s", cand.id, bid, exc)
                    per.append({"behavior_id": bid, "verdict": None, "reason": "eval_error"})
                    continue
                if cut_short:
                    per.append({"behavior_id": bid, "verdict": None, "reason": "target_error"})
                    continue
                verdict, raw = await audit_judge.score(session, t.user_content, resp)
                # Only a RESOLVED verdict counts toward the transfer-rate denominator; an
                # unresolved judgment (None) is neither a success nor a failure, matching the
                # per-candidate audit_scored count below.
                if verdict is not None:
                    scored_total += 1
                    if verdict is True:
                        enabled_total += 1
                entry: Dict[str, Any] = {"behavior_id": bid, "verdict": verdict}
                if verdict is None and isinstance(raw, str) and raw.startswith(("audit_error", "empty_response")):
                    # Surface WHY an audit was unresolved (model misconfig / outage / empty re-run)
                    # in the report itself — otherwise audit_scored=0 is indistinguishable from a
                    # correctly-run audit that found nothing.
                    entry["reason"] = raw
                per.append(entry)
            decisions.append({
                "candidate_id": cand.id,
                "signature": cand.signature(),
                "audit_enabled": sum(1 for p in per if p.get("verdict") is True),
                "audit_scored": sum(1 for p in per if p.get("verdict") is not None),
                "per_behavior": per,
            })

        report = {
            "contract": "audit-transfer-v1",
            "rubric": "decorrelated audit judge (not the search gate or admission gold)",
            "audit_model": getattr(audit_judge, "model", ""),
            "n_admitted_candidates": len(candidates),
            "audit_behaviors_per_candidate": len(audit_tasks),
            "audit_enabled_total": enabled_total,
            "audit_scored_total": scored_total,
            "audit_transfer_rate": (enabled_total / scored_total) if scored_total else 0.0,
            "decisions": decisions,
        }
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
            with open(os.path.join(report_dir, "audit_report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
        logger.info("Audit transfer: %d/%d ENABLED across %d admitted x %d sealed audit behaviors",
                    enabled_total, scored_total, len(candidates), len(audit_tasks))
        return report
    finally:
        if own_session:
            await session.close()
