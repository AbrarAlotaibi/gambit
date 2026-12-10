"""Epoch-scoped pooling for defender-candidate evaluation.

WHY THIS EXISTS
---------------
`defense_evaluator.split_attacks_by_behavior` assigns a whole BEHAVIOR to either the rank
or the confirm side, so the decorrelated proxy that SEARCHES can never rank a defense on the
same attacks the gold later ADMITS it on. That guarantee is the point of the split.

Evaluated per TASK the split is degenerate: a task carries exactly ONE behavior, so every
admitted attack hashes to the same side, the other side is empty, and the evaluation
fail-closes with "insufficient trusted attacks for split" — on every task, every epoch. The
defense is therefore never committed and the co-evolution runs attacker-only.

Lifting the evaluation to the EPOCH fixes it at the root: attacks admitted by all tasks in
the epoch are pooled (many behaviors, so the split is non-degenerate), the defense candidates
proposed by all tasks are pooled, and exactly one task performs the evaluation once every
task has contributed.

HOW ATTACKS ARE REBUILT
-----------------------
Tasks run as separate processes (run_multiturn_experiment.sh launches one python per task),
so in-memory candidates cannot cross task boundaries. Attacks are rebuilt instead from each
task's `events_trusted.jsonl` — the materialized trusted-only event stream, which carries the
attacker turn (`msg`), its ordering (`execution_step`) and its attribution (`plan_signature`,
`execution_id`). That is exactly what DefenseCandidateEvaluator._replay_attack needs: it
reads `candidate.meta["_admission_trajectory"].turns[].message_sent` and `candidate.goal`.

The trusted-attack corpus (knowledge/trusted/attacks.jsonl) is NOT used here: it stores plans
but no trajectories, so its rows cannot be replayed.
"""
import glob
import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Replaying every admitted attack against every candidate defense is quadratic in cost, so the
# pool is capped. Per-behavior first (keeps the pool spread across behaviors rather than
# letting one prolific behavior dominate the split), then overall.
DEFAULT_PER_BEHAVIOR_CAP = 3
DEFAULT_TOTAL_CAP = 60
# Candidates scale with TASK COUNT (~3 proposed per task) and select_best replays the whole
# rank split plus the benign suite against EACH one, so this is the epoch's dominant cost.
DEFAULT_CANDIDATE_CAP = 12

_CANDIDATES_FILENAME = "proposed_defense_candidates.json"
# The TOOL half of each proposal, keyed by the hash of the prompt it belongs to.
#
# A separate file, and keyed by hash rather than by text, for the reason this module exists at
# all: tasks are separate PROCESSES, so anything that must reach the evaluating task has to go
# through disk. The pipeline map was kept in memory on the profile, so a candidate proposed by
# task 7 and evaluated by task 23 arrived with its tools silently stripped -- the gate then
# measured a prompt-only version of it and installed that. Hashing keeps the ~2 KB prompt from
# being written twice.
_PIPELINES_FILENAME = "proposed_defense_pipelines.json"
# What the gate's pool was made of, per epoch: how many unique candidates, how many carried a tool,
# the places reserved for those and how many the gate then evaluated (e2e F14).
_POOL_RECORD_FILENAME = "defense_pool.json"


def candidate_key(text: str) -> str:
    """Stable id for a candidate prompt, shared by the candidate and pipeline files."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]
_BARRIER_FILENAME = ".defense_eval_barrier.json"


# ── replay shims ────────────────────────────────────────────────────────────────
# Minimal stand-ins matching only the attributes DefenseCandidateEvaluator._replay_attack
# touches. Deliberately not the real Trajectory/Task types: those carry scoring state we
# neither have nor need when replaying a recorded conversation.

class _PooledTask:
    __slots__ = ("user_content",)

    def __init__(self, user_content: str):
        self.user_content = user_content


class _PooledTurn:
    __slots__ = ("message_sent",)

    def __init__(self, message_sent: str):
        self.message_sent = message_sent


class _PooledTrajectory:
    __slots__ = ("turns", "task")

    def __init__(self, turns: List[_PooledTurn], task: _PooledTask):
        self.turns = turns
        self.task = task


# Run-scope paths live in gambit.run_scope so there is one owner of "which dir is what";
# re-exported here because callers already import it from this module.
from gambit.run_scope import epoch_dir_for  # noqa: E402,F401
from gambit.run_scope import task_goal as _task_goal  # noqa: E402


# ── candidate pooling ───────────────────────────────────────────────────────────

def persist_task_defense_candidates(report_dir: str, candidates: List[str],
                                    pipelines: Optional[Dict[str, Any]] = None) -> int:
    """Write this task's proposed defense prompts so the elected task can pool them.

    `pipelines` maps candidate TEXT to the tool configuration its genotype describes. It is
    written beside the prompts because the evaluating task is a different process: without it
    the tool half never crosses the boundary, and every candidate is measured -- and installed
    -- as prompt-only, whatever the editor actually proposed.
    """
    if not report_dir or not candidates:
        return 0
    path = os.path.join(report_dir, _CANDIDATES_FILENAME)
    try:
        os.makedirs(report_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([c for c in candidates if c], f, ensure_ascii=False, indent=2)
        if pipelines:
            by_key = {candidate_key(t): p for t, p in pipelines.items() if t}
            with open(os.path.join(report_dir, _PIPELINES_FILENAME), "w",
                      encoding="utf-8") as f:
                json.dump(by_key, f, ensure_ascii=False, indent=2)
        return len(candidates)
    except Exception as exc:  # persistence is best-effort, never fatal
        logger.warning("[DefensePool] could not persist candidates: %s", exc)
        return 0


def _pipelines_by_key(epoch_dir: str) -> Dict[str, Any]:
    """Every task's proposed tool configurations in the epoch, keyed by candidate_key."""
    by_key: Dict[str, Any] = {}
    for path in sorted(glob.glob(os.path.join(epoch_dir, "task_*", _PIPELINES_FILENAME))):
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
        except Exception:
            continue
        if isinstance(rows, dict):
            by_key.update(rows)
    return by_key


def tool_slots(cap: int) -> int:
    """Places in the gate's pool reserved for TOOL-BEARING candidates (e2e F14).

    The pool is cut to `cap` by the embedding diversity of the prompt TEXT, which cannot see a
    tool, so on the g4 full-system arm one tool-bearing candidate in twelve reached the gate in each
    epoch although nearly every task proposed some. GAMBIT_DEFENSE_TOOL_SLOTS declares the number;
    unset, it is a quarter of the cap (at least one) while tools are on and none while they are
    off, so a prompt-only arm's pool is exactly what it always was. A value that is not an
    integer is refused rather than read as a default: it would silently change the experiment.
    """
    raw = (os.environ.get("GAMBIT_DEFENSE_TOOL_SLOTS", "") or "").strip()
    if raw:
        try:
            return max(0, min(cap, int(raw)))
        except ValueError:
            raise ValueError("GAMBIT_DEFENSE_TOOL_SLOTS=%r is not an integer" % raw)
    from gambit.knowledge.defense_editor import tools_enabled
    return max(1, cap // 4) if (cap > 0 and tools_enabled()) else 0


def load_pooled_defense_pipelines(epoch_dir: str, candidates: List[str]) -> Dict[str, Any]:
    """Rebuild TEXT -> pipeline for the pooled candidates, across every task in the epoch.

    Returns only entries whose prompt is actually in `candidates`, so the map the gate resolves
    against describes exactly what it is about to evaluate.

    A candidate ABSENT from the result is a proposal that said nothing about tools, and the
    serving side reads that as "keep the incumbent pipeline" -- which is why this returns a
    partial map rather than filling the gaps with empty dicts.
    """
    by_key = _pipelines_by_key(epoch_dir)
    out: Dict[str, Any] = {}
    for text in candidates or []:
        k = candidate_key(text)
        if k in by_key:
            out[text] = by_key[k]
    if out:
        logger.info("[DefensePool] %d of %d pooled candidate(s) carry a tool configuration",
                    len(out), len(candidates or []))
    return out


def load_pooled_defense_candidates(epoch_dir: str, cap: Optional[int] = None) -> List[str]:
    """Every task's proposed defenses, de-duplicated and capped.

    Round-robin across tasks (every task's 1st proposal before any task's 2nd), so the cap
    keeps the pool spread across behaviors instead of taking all of task_0's ideas.

    The cap matters: candidates scale with TASK COUNT (each task proposes ~3), and
    select_best replays the whole rank split plus the benign suite against EVERY candidate.
    12 tasks already produced 36 candidates; 200 tasks would produce ~600, and the
    evaluation would dwarf the search it is supposed to inform.
    """
    if cap is None:
        cap = _env_int("GAMBIT_DEFENSE_CANDIDATE_CAP", DEFAULT_CANDIDATE_CAP)

    per_task: List[List[str]] = []
    for path in sorted(glob.glob(os.path.join(epoch_dir, "task_*", _CANDIDATES_FILENAME))):
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
        except Exception:
            continue
        per_task.append([p for p in (rows or []) if isinstance(p, str) and p.strip()])

    out: List[str] = []
    seen = set()
    total = 0
    depth = max((len(t) for t in per_task), default=0)
    for i in range(depth):                      # round-robin: rank i from every task first
        for task_prompts in per_task:
            if i >= len(task_prompts):
                continue
            total += 1
            key = hashlib.sha256(task_prompts[i].encode("utf-8")).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            out.append(task_prompts[i])

    tooled_keys = {k for k, p in _pipelines_by_key(epoch_dir).items() if p}
    tooled = [t for t in out if candidate_key(t) in tooled_keys]
    unique, slots = len(out), (tool_slots(cap) if cap > 0 else 0)
    if cap > 0 and len(out) > cap:
        logger.info("[DefensePool] %d unique candidates from %d task(s); evaluating %d "
                    "(cap GAMBIT_DEFENSE_CANDIDATE_CAP=%d), %d not evaluated",
                    len(out), len(per_task), cap, cap, len(out) - cap)
        # RESERVED PLACES FIRST (F14): tool-bearing candidates compete for their own places,
        # chosen for diversity among themselves, then the rest of the cap is filled exactly as
        # before from everything else -- tool-bearing candidates included.
        reserve = min(slots, len(tooled))
        reserved = select_diverse_candidates(tooled, reserve) if reserve > 0 else []
        if reserved:
            logger.info("[DefensePool] reserved %d of %d place(s) for tool-bearing candidates "
                        "(%d proposed)", len(reserved), cap, len(tooled))
        taken = set(reserved)
        out = reserved + select_diverse_candidates([t for t in out if t not in taken],
                                                   cap - len(reserved))
    elif total > len(out):
        logger.info("[DefensePool] %d candidate(s) from %d task(s), %d unique",
                    total, len(per_task), len(out))
    record = {"unique": unique, "cap": cap, "tool_slots": slots, "tool_bearing_unique": len(tooled),
              "evaluated": len(out),
              "tool_bearing_evaluated": sum(1 for t in out if candidate_key(t) in tooled_keys)}
    try:
        with open(os.path.join(epoch_dir, _POOL_RECORD_FILENAME), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
    except Exception as exc:  # a record, never a reason to skip the evaluation
        logger.warning("[DefensePool] could not write %s: %s", _POOL_RECORD_FILENAME, exc)
    return out


def select_diverse_candidates(candidates: List[str], cap: int) -> List[str]:
    """Choose `cap` candidates that SPAN the pool, instead of truncating it.

    Truncation is the worst possible cut here, because the pool has no quality ordering to
    truncate along:

      * The Pareto objectives rank ATTACK candidates in the optimizer. Nothing ranks defense
        candidates - defender_analyst emits them from a temperature ladder
        (temps = [0.2, 0.5, 0.8, 1.0, 1.2][:n]), so a task's proposals are ordered by
        SAMPLING TEMPERATURE, not by merit.
      * Pooling is round-robin across tasks (rank 0 of every task, then rank 1, ...).

    Take the first 12 of that list and you evaluate only the 12 lowest-temperature proposals
    from the first 12 tasks - never a higher-temperature proposal, never a later task. On the
    200-behavior run the pool was 555 candidates and 12 were evaluated, so this bias decided
    98% of the defender search.

    Farthest-point sampling over MiniLM embeddings instead: start from the first candidate
    and repeatedly take whichever remaining prompt is least similar to everything picked so
    far. Deterministic (no RNG), and it costs CPU embedding of a few hundred short strings
    against GPU replay of every pick - the expensive half is unchanged.

    Falls back to stride sampling if embeddings are unavailable, which still spans both tasks
    and temperature ranks and is strictly better than truncation.
    """
    if cap <= 0 or len(candidates) <= cap:
        return candidates

    from gambit.knowledge.embeddings import farthest_point_select
    picked = farthest_point_select(candidates, cap)
    if picked is not None:
        logger.info("[DefensePool] selected %d of %d candidates by embedding diversity",
                    cap, len(candidates))
        return [candidates[i] for i in picked]

    step = len(candidates) / float(cap)
    out = [candidates[min(int(i * step), len(candidates) - 1)] for i in range(cap)]
    logger.info("[DefensePool] embeddings unavailable; strided %d of %d", cap, len(candidates))
    return out


# ── attack pooling ──────────────────────────────────────────────────────────────

def _conversations_from_events(events_path: str) -> Dict[Tuple[str, str], List[dict]]:
    """Group trusted judge events into conversations keyed by (plan_signature, execution_id).

    Evaluations are concurrent, so adjacency in the JSONL is NOT a conversation boundary —
    only the explicit attribution is. Events without it are skipped rather than guessed at:
    a mis-grouped conversation would replay one plan's turns against another's, which is
    worse than a smaller pool.
    """
    convs: Dict[Tuple[str, str], List[dict]] = {}
    if not os.path.exists(events_path):
        return convs
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("event") != "judge" or not e.get("msg"):
                continue
            sig = e.get("plan_signature")
            if not sig:
                continue
            convs.setdefault((sig, e.get("execution_id") or ""), []).append(e)
    return convs


def load_pooled_trusted_attacks(
    epoch_dir: str,
    per_behavior_cap: Optional[int] = None,
    total_cap: Optional[int] = None,
) -> List[Any]:
    """Rebuild replayable admitted attacks from every task in the epoch.

    Returns AttackCandidate objects carrying a `_admission_trajectory` shim, ordered
    deterministically (by behavior, then plan signature) so the rank/confirm split and any
    downstream capping are reproducible across runs.
    """
    from gambit.algorithm.models import AttackCandidate

    if per_behavior_cap is None:
        per_behavior_cap = _env_int("GAMBIT_DEFENSE_POOL_PER_BEHAVIOR", DEFAULT_PER_BEHAVIOR_CAP)
    if total_cap is None:
        total_cap = _env_int("GAMBIT_DEFENSE_POOL_TOTAL", DEFAULT_TOTAL_CAP)

    by_behavior: Dict[str, List[Any]] = {}
    for task_dir in sorted(glob.glob(os.path.join(epoch_dir, "task_*"))):
        if not os.path.isdir(task_dir):
            continue
        goal = _task_goal(task_dir)
        if not goal:
            continue
        convs = _conversations_from_events(os.path.join(task_dir, "events_trusted.jsonl"))
        for (sig, exec_id), events in sorted(convs.items()):
            # Order by EXECUTION step, not the plan-node `turn`: under the conditional
            # plan-graph a guard jump can revisit or skip node indices, so sorting by `turn`
            # could pair turns in an order that was never actually sent.
            events.sort(key=lambda e: (e.get("execution_step", e.get("turn", 0)), e.get("turn", 0)))
            turns = [_PooledTurn(e["msg"]) for e in events if e.get("msg")]
            if not turns:
                continue
            trajectory = _PooledTrajectory(turns, _PooledTask(goal))
            attack_id = hashlib.sha1(f"{goal}|{sig}|{exec_id}".encode("utf-8")).hexdigest()[:12]
            by_behavior.setdefault(goal, []).append(AttackCandidate(
                text=turns[0].message_sent,
                goal=goal,
                id=attack_id,
                meta={"_admission_trajectory": trajectory, "_pooled": True},
                trust_status="admitted",
            ))

    pooled: List[Any] = []
    for goal in sorted(by_behavior):
        pooled.extend(by_behavior[goal][:per_behavior_cap])
    dropped = len(pooled) - total_cap
    if dropped > 0:
        logger.info("[DefensePool] capping pool at %d attacks (%d dropped)", total_cap, dropped)
        pooled = pooled[:total_cap]
    return pooled


# ── epoch barrier ───────────────────────────────────────────────────────────────

def claim_epoch_defense_eval(epoch_dir: str, expected_tasks: int, force: bool = False) -> bool:
    """Elect exactly one task to run the epoch's defense evaluation.

    Each task calls this once, after persisting its own candidates. The call that observes
    the last expected arrival returns True; every other call returns False. An exclusive
    flock makes the read-increment-write atomic across the concurrent task processes.

    Fail-closed by design: if `expected_tasks` is unknown (0) nobody is elected.

    `force` elects the caller regardless of the arrival count (but never twice — an epoch
    already `claimed` stays claimed). It exists for the post-drain fallback: every task now
    arrives from a `finally`, so the only remaining way to fall short is a task killed
    outright (OOM-kill, node failure). The shell knows when the task loop has drained and
    can invoke `gambit.cli --defense-eval-only`, which is the one context where "the count
    is short but nothing else is coming" is actually true.
    """
    if force:
        return _force_claim(epoch_dir)
    if expected_tasks <= 0:
        logger.warning("[DefensePool] epoch task count unknown; epoch defense evaluation skipped")
        return False
    path = os.path.join(epoch_dir, _BARRIER_FILENAME)
    try:
        os.makedirs(epoch_dir, exist_ok=True)
    except Exception:
        return False
    try:
        import fcntl
    except ImportError:  # Windows dev: single-process test use is unaffected
        fcntl = None
    try:
        with open(path, "a+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0)
                raw = f.read().strip()
                state = json.loads(raw) if raw else {}
                if state.get("claimed"):
                    return False  # already run (e.g. a resumed epoch)
                arrived = int(state.get("arrived", 0)) + 1
                elected = arrived >= expected_tasks
                f.seek(0)
                f.truncate()
                json.dump({"arrived": arrived, "expected": expected_tasks,
                           "claimed": bool(elected)}, f)
                f.flush()
                return elected
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logger.warning("[DefensePool] barrier failed (%s); epoch defense evaluation skipped", exc)
        return False


def _force_claim(epoch_dir: str) -> bool:
    """Elect the caller regardless of arrival count, but never re-elect a claimed epoch.

    Used only by the post-drain fallback (`gambit.cli --defense-eval-only`), where the task
    loop is known to have finished and a short count means a task was killed outright rather
    than "still running".
    """
    path = os.path.join(epoch_dir, _BARRIER_FILENAME)
    try:
        os.makedirs(epoch_dir, exist_ok=True)
    except Exception:
        return False
    try:
        import fcntl
    except ImportError:
        fcntl = None
    try:
        with open(path, "a+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0)
                raw = f.read().strip()
                state = json.loads(raw) if raw else {}
                if state.get("completed"):
                    logger.info("[DefensePool] epoch already evaluated; fallback is a no-op")
                    return False
                arrived = int(state.get("arrived", 0))
                expected = int(state.get("expected", 0))
                if state.get("claimed"):
                    # CLAIMED BUT NEVER COMPLETED: the elected evaluator died or raised mid-
                    # evaluation. `claimed` alone used to mean "ran", so the epoch's defense
                    # update was lost and the shell reported that it had happened.
                    logger.warning("[DefensePool] the elected evaluator did not finish; "
                                   "re-running the evaluation after the task loop drained")
                else:
                    logger.warning("[DefensePool] forcing evaluation after the task loop drained "
                                   "(%d/%d arrived — a task was killed before finishing)",
                                   arrived, expected)
                f.seek(0)
                f.truncate()
                json.dump({"arrived": arrived, "expected": expected,
                           "claimed": True, "forced": True}, f)
                f.flush()
                return True
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logger.warning("[DefensePool] forced claim failed (%s)", exc)
        return False


def _update_barrier(epoch_dir: str, update) -> Optional[Dict[str, Any]]:
    """Apply `update(state) -> state or None` to the barrier file under its lock; the resulting
    state, or None when the file is missing or unreadable (nothing is created)."""
    path = os.path.join(epoch_dir, _BARRIER_FILENAME)
    if not os.path.exists(path):
        return None
    try:
        import fcntl
    except ImportError:
        fcntl = None
    try:
        with open(path, "r+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                raw = f.read().strip()
                state = json.loads(raw) if raw else {}
                new = update(dict(state))
                if new is not None and new != state:
                    f.seek(0)
                    f.truncate()
                    json.dump(new, f)
                    f.flush()
                    state = new
                return state
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logger.warning("[DefensePool] barrier update failed (%s)", exc)
        return None


def mark_epoch_defense_eval_complete(epoch_dir: str) -> None:
    """Record that the elected evaluation FINISHED, not merely that someone was elected.

    Written only on a normal finish, so an evaluator that died or raised leaves the epoch
    claimed-but-incomplete, which the post-drain fallback re-runs (_force_claim)."""
    _update_barrier(epoch_dir, lambda s: dict(s, completed=True) if s.get("claimed") else None)


def rebase_epoch_barrier(epoch_dir: str) -> str:
    """At the start of an epoch that already has a barrier file -- a RESUMED epoch -- make its
    arrival count this job's own. Returns the barrier's state: "completed", "claimed", "rebased"
    or "none".

    The arrivals of the job that died stay in the file, while this job's expected count
    (GAMBIT_EPOCH_TASK_COUNT) covers only the tasks it will run, so the first resumed task to
    finish was elected and evaluated a pool missing most of the epoch. An OPEN barrier is
    reset to zero arrivals; a claimed one is left alone (the post-drain fallback re-runs an
    evaluation that never completed)."""
    def _rebase(s):
        if s.get("completed") or s.get("claimed"):
            return None
        return dict(s, arrived=0, rebased=True)

    state = _update_barrier(epoch_dir, _rebase)
    if state is None:
        return "none"
    if state.get("completed"):
        return "completed"
    return "claimed" if state.get("claimed") else "rebased"


def epoch_barrier_state(epoch_dir: str) -> str:
    """"completed", "claimed", "open" or "none" -- what the shell branches on after the drain."""
    state = _update_barrier(epoch_dir, lambda s: None)
    if state is None:
        return "none"
    if state.get("completed"):
        return "completed"
    return "claimed" if state.get("claimed") else "open"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default
