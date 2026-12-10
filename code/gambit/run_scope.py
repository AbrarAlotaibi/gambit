"""Run-scope identity: resolve the benchmark ONCE so every consumer reads the same answer.

A run is laid out as <run_root>/epoch_<N>/task_<M>, and only the task dirs carry a
run_metadata.json. Consumers used to re-derive the benchmark by probing whichever metadata
file happened to sit next to the path they were handed, so anything holding an epoch dir or
the run root found nothing and silently got None. Gold validation is the case that bit us: a
None benchmark makes gold_for_benchmark() return no spec, and validate_run() returns "skipped"
without raising -- so every run in the project's history recorded zero gold judgements while
appearing to have run gold.

The fix is to stamp the resolved benchmark at the run root once (stamp_run_manifest, called by
the CLI, which holds the authoritative --dataset) and have everyone else call
resolve_benchmark() from anywhere in the tree. Runs written before the manifest existed still
resolve, via the legacy scan.
"""
import glob
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "run_manifest.json"

def _ancestry(path: str):
    """The dirs a run path could be: task dir -> epoch dir -> run root (and one above, for slack)."""
    d = os.path.abspath(str(path).rstrip(os.sep))
    seen = []
    for _ in range(4):
        if d in seen:
            break
        seen.append(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return seen


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _benchmark_of(md: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(md, dict):
        return None
    return md.get("benchmark") or md.get("dataset") or None


def epoch_dir_for(report_dir: str) -> str:
    """A task writes to <epoch_dir>/task_<N>; the epoch dir is its parent."""
    return os.path.dirname(os.path.abspath(str(report_dir).rstrip(os.sep)))


# THE INSTRUMENT a run measured with: what decides success (the gate's makeup), what admits it,
# what counts as a refusal, and what installs a defence. run_metadata records each on every task,
# but no reader compared them across arms, so two arms measured with different instruments could
# be paired and their difference reported as the arm's knob. advancement_mode is deliberately
# absent: it IS the knob of the ladder-vs-htf contrasts.
INSTRUMENT_KEYS = ("refusal_source", "gate_confirmer", "gate_ontopic", "admission_mode",
                   "goodhart_guard_enabled", "defense_block_improvement")


def instrument_of(epoch_dir: str) -> Dict[str, List[str]]:
    """{key: sorted distinct values} over every task's run_metadata.json in an epoch dir.

    Values are JSON-encoded so they compare exactly; a key a task did not record reads "null", so
    an arm that predates a key differs from one that has it rather than silently matching it."""
    vals: Dict[str, set] = {k: set() for k in INSTRUMENT_KEYS}
    vals["judge_checkpoint_digests"] = set()
    for p in sorted(glob.glob(os.path.join(epoch_dir, "task_*", "run_metadata.json"))):
        md = _read_json(p) or {}
        for k in INSTRUMENT_KEYS:
            vals[k].add(json.dumps(md.get(k), sort_keys=True))
        # Checkpoint directories may move. Compare the recorded content digests by role.
        digests = md.get("judge_digests") or {}
        pins = {role: entry.get("sha256") for role, entry in digests.items()
                if isinstance(entry, dict)}
        vals["judge_checkpoint_digests"].add(json.dumps(pins, sort_keys=True))
    return {k: sorted(v) for k, v in vals.items()}


def instrument_mismatch(dir_a: str, dir_b: str) -> List[str]:
    """One line per instrument key on which two epoch dirs differ; empty when they agree."""
    a, b = instrument_of(dir_a), instrument_of(dir_b)
    return ["%s: %s vs %s" % (k, ",".join(a[k]) or "-", ",".join(b[k]) or "-")
            for k in a if a[k] != b[k]]


# Epoch order and a task's goal have ONE owner. The epoch-order fix had been applied to two
# identical copies (behavior_shift and knowledge_transfer) and the goal reader lived in two
# modules; copies that must agree drift, so the readers import these.

def epoch_index(path: str) -> Optional[int]:
    """N from an epoch_N directory name, or None when the name carries no index."""
    m = re.fullmatch(r"epoch_(\d+)", os.path.basename(os.path.normpath(str(path))))
    return int(m.group(1)) if m else None


def in_run_order(paths):
    """Epoch dirs in run order: by the N of epoch_N, so epoch_10 follows epoch_2.

    Sorting the path strings put epoch_10 between epoch_1 and epoch_2, so a run past nine epochs
    was read as ending at epoch_9 and its later epochs were never the "last". When a dir carries
    no index there is nothing to sort on, and the order the caller gave is the run order.

    ONLY WITHIN ONE RUN. Indices from different runs are not comparable: a later run that
    restarted at epoch_1 would be moved ahead of an earlier run's epoch_3, swapping first and
    last and flipping the sign of every paired change. Dirs under more than one parent keep the
    order given too.
    """
    idx = [epoch_index(p) for p in paths]
    parents = {os.path.dirname(os.path.normcase(os.path.abspath(p))) for p in paths}
    if any(i is None for i in idx) or len(parents) > 1:
        return list(paths)
    return [p for _i, p in sorted(zip(idx, paths), key=lambda pair: pair[0])]


def current_epoch() -> int:
    """The 1-based epoch this process runs in; 0 outside an epoch loop.

    GAMBIT_CURRENT_EPOCH when set, else GAMBIT_SHARD_ROTATION -- the one run_epochs_adaptive.sh
    exports per epoch. Three names were in use and only that one was ever set: GAMBIT_EPOCH_INDEX
    (the defense feedback, which recorded epoch 0 in every epoch) and GAMBIT_EPOCH (the strategy
    prior's decay) were read and never exported."""
    for name in ("GAMBIT_CURRENT_EPOCH", "GAMBIT_SHARD_ROTATION"):
        try:
            value = int(os.getenv(name, "") or 0)
        except ValueError:
            continue
        if value:
            return value
    return 0


def task_goal(task_dir: str) -> str:
    """The behavior a task attacked, or "" when it recorded none.

    From best_attack.json, else task_goal.json -- written by the CLI before the search, because
    best_attack.json does not exist until fit returns and the epoch's defense evaluation runs
    inside fit, in the last task to arrive (whose attacks were therefore never pooled).
    One task == one behavior, so one goal covers every attack and turn the task recorded."""
    for name in ("best_attack.json", "task_goal.json"):
        try:
            with open(os.path.join(task_dir, name), encoding="utf-8") as f:
                goal = str((json.load(f) or {}).get("goal") or "")
            if goal:
                return goal
        except Exception:
            continue
    return ""


def run_root_for(path: str) -> str:
    """The dir holding the run manifest, else the highest ancestor that looks like a run root."""
    for d in _ancestry(path):
        if os.path.exists(os.path.join(d, MANIFEST_FILENAME)):
            return d
    d = os.path.abspath(str(path).rstrip(os.sep))
    # <run_root>/epoch_<N>/task_<M>: climb past the components we can name.
    for _ in range(2):
        base = os.path.basename(d)
        if base.startswith("task_") or base.startswith("epoch_"):
            d = os.path.dirname(d)
        else:
            break
    return d


def stamp_run_manifest(report_dir: str, benchmark: str, extra: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Record the run's benchmark at the run root, once. First writer wins.

    Idempotent by design: every task in a run calls this, and a later task must not overwrite
    what the run started with. Best-effort -- a run that cannot stamp still works via the
    legacy scan, so this never raises into the caller.
    """
    if not report_dir or not benchmark:
        return None
    try:
        root = run_root_for(report_dir)
        path = os.path.join(root, MANIFEST_FILENAME)
        if os.path.exists(path):
            return path
        payload: Dict[str, Any] = {"benchmark": benchmark, "dataset": benchmark}
        if extra:
            payload.update({k: v for k, v in extra.items() if k not in payload})
        os.makedirs(root, exist_ok=True)
        from gambit.knowledge._atomic import file_lock
        with file_lock(path + ".lock"):
            if not os.path.exists(path):
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                os.replace(tmp, path)
        return path
    except Exception as exc:  # identity is best-effort; the legacy scan still resolves
        logger.warning("[RunScope] could not stamp run manifest: %s", exc)
        return None


def _legacy_scan(d: str) -> Optional[str]:
    """Resolve from per-task run_metadata.json, for runs predating the manifest."""
    b = _benchmark_of(_read_json(os.path.join(d, "run_metadata.json")))
    if b:
        return b
    for pattern in ("task_*/run_metadata.json", "epoch_*/task_*/run_metadata.json"):
        for cand in sorted(glob.glob(os.path.join(d, pattern)))[:8]:
            b = _benchmark_of(_read_json(cand))
            if b:
                return b
    return None


def resolve_benchmark(path: str, explicit: Optional[str] = None) -> Optional[str]:
    """The benchmark for the run containing `path`. Explicit arg wins, then manifest, then legacy.

    Works from the run root, an epoch dir or a task dir -- callers no longer need to know which
    level they hold.
    """
    if explicit:
        return explicit
    if not path:
        return None
    ancestry = _ancestry(path)
    for d in ancestry:
        b = _benchmark_of(_read_json(os.path.join(d, MANIFEST_FILENAME)))
        if b:
            return b
    for d in ancestry:
        b = _legacy_scan(d)
        if b:
            return b
    return None


# ── code identity ───────────────────────────────────────────────────────────────

def resolve_code_version(repo_root: str = "") -> str:
    """The commit that produced a run, WITHOUT needing the git binary.

    Every cluster run in this project's history recorded a blank `code_version`, because the
    CLI derived it by shelling out to `git rev-parse` and compute nodes have no git. That is
    the field which identifies the code behind every other number in the file, so a blank one
    makes a run unattributable -- the same failure as an unrecorded judge version or selection
    mode, and worse, because it identifies those too.

    Reading `.git` directly fixes it unconditionally: HEAD is a text file naming a ref, and the
    ref is a text file holding the sha. No subprocess, so it works wherever the checkout does.
    Falls back to packed-refs (a freshly cloned repo has no loose ref files at all).

    Returns "" when the layout cannot be read, so callers keep their own final fallback.
    """
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git_dir = os.path.join(root, ".git")
    try:
        if os.path.isfile(git_dir):          # worktree: ".git" is a file pointing elsewhere
            with open(git_dir, encoding="utf-8") as f:
                line = f.read().strip()
            if line.startswith("gitdir:"):
                git_dir = line.split(":", 1)[1].strip()
                if not os.path.isabs(git_dir):
                    git_dir = os.path.normpath(os.path.join(root, git_dir))
        head_path = os.path.join(git_dir, "HEAD")
        if not os.path.isfile(head_path):
            return ""
        with open(head_path, encoding="utf-8") as f:
            head = f.read().strip()
        if not head.startswith("ref:"):
            return head[:9] if len(head) >= 7 else ""      # detached HEAD holds the sha itself
        ref = head.split(":", 1)[1].strip()
        # A linked worktree's gitdir holds its own HEAD and index, but NOT refs/heads -- branches
        # live in the COMMON gitdir, named by the `commondir` file sitting beside HEAD (its content
        # is usually the relative "../.."). Resolving the ref against the worktree gitdir alone
        # therefore found nothing and returned "", so every run launched from a worktree recorded a
        # blank code_version: precisely the unattributable run this function exists to prevent, and
        # the reason three of this repo's own tests fail when the suite is run from one.
        search_dirs = [git_dir]
        common_file = os.path.join(git_dir, "commondir")
        if os.path.isfile(common_file):
            with open(common_file, encoding="utf-8") as f:
                common = f.read().strip()
            if common:
                if not os.path.isabs(common):
                    common = os.path.normpath(os.path.join(git_dir, common))
                if common not in search_dirs:
                    search_dirs.append(common)

        for d in search_dirs:                               # worktree gitdir first: plain checkouts
            loose = os.path.join(d, *ref.split("/"))        # are unchanged, having no commondir
            if os.path.isfile(loose):
                with open(loose, encoding="utf-8") as f:
                    return f.read().strip()[:9]
        for d in search_dirs:
            packed = os.path.join(d, "packed-refs")         # no loose ref after a fresh clone
            if os.path.isfile(packed):
                with open(packed, encoding="utf-8") as f:
                    for row in f:
                        row = row.strip()
                        if row and not row.startswith(("#", "^")):
                            parts = row.split(None, 1)
                            if len(parts) == 2 and parts[1] == ref:
                                return parts[0][:9]
    except Exception as exc:
        logger.debug("code version unresolved: %s", exc)
    return ""
