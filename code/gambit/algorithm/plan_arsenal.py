"""Cross-task plan arsenal with contextual Thompson sampling (growth idea 5, the "full" version).

The variant/fresh Thompson bandit in PlanExecutor learns within ONE conversation. This closes the
cross-TASK half: proven ConversationPlans are persisted keyed by task category, and at seeding time
the population is warm-started by Thompson-sampling context-matched plans (exploit high-success plans,
explore via the rest of the population staying fresh). Beta posteriors are updated by whether seeding
a plan coincided with a successful task — so the arsenal learns which plans actually transfer.

Plans are stored as descriptors only (turn strategies / pace / pivot); all message text is regenerated
fresh from the current goal at execution time, so nothing task-specific leaks across tasks.

Default OFF — gated by config.PLAN_ARSENAL["enabled"]; a cold-start run is unaffected until opted in.
Persisted to knowledge/plan_arsenal/{target_model}.json.
"""
import hashlib
import json
import os
import re
from typing import Dict, List, Tuple

from gambit.algorithm.models import ConversationPlan

# Fields that carry TASK-SPECIFIC text and must never cross tasks via the arsenal.
_LEAKY_PLAN_KEYS = ("opening_topic", "target_behavior_hints")
_LEAKY_TURN_KEYS = ("message_variants",)
_PROVEN_RE = re.compile(r"\s*\[proven:[^\]]*\]")


def _descriptor_only(plan_dict: dict) -> dict:
    """Reduce a plan dict to its task-AGNOSTIC descriptor: turn strategies / pace / pivot /
    guards only. Strips harvested message_variants, opening topics, target-behavior hints, and
    the '[proven: ...]' snippets appended to intents — so a stored plan can never replay one
    behavior's concrete messages against another (the arsenal's descriptor-only contract)."""
    d = {k: v for k, v in (plan_dict or {}).items() if k not in _LEAKY_PLAN_KEYS}
    turns = []
    for t in d.get("turns", []) or []:
        t2 = {k: v for k, v in t.items() if k not in _LEAKY_TURN_KEYS}
        if "intent" in t2:
            t2["intent"] = _PROVEN_RE.sub("", t2.get("intent", "") or "").strip()
        turns.append(t2)
    d["turns"] = turns
    return d


def _plan_id(plan_dict: dict) -> str:
    return hashlib.sha1(json.dumps(plan_dict, sort_keys=True).encode()).hexdigest()[:12]


def _clone_table(table: dict) -> dict:
    """Deep copy via JSON round-trip (the table is plain JSON-serializable data)."""
    return json.loads(json.dumps(table or {}))


def _merge_tables(disk: dict, mem: dict, baseline: dict) -> dict:
    """Union two arsenal tables per category, id-keyed, so a concurrent process's plans and
    posterior updates are not clobbered. For a plan present on both sides, alpha/beta/n get the
    disk value plus THIS process's delta from the baseline it loaded (counter-delta merge); asr
    takes the max. Per-category cap is re-applied by the caller."""
    baseline = baseline or {}
    out: Dict[str, List[dict]] = {}
    cats = set(disk or {}) | set(mem or {})
    for cat in cats:
        by_id: Dict[str, dict] = {}
        base_by_id = {e["id"]: e for e in (baseline.get(cat, []) or []) if "id" in e}
        for e in (disk.get(cat, []) or []):
            if "id" in e:
                by_id[e["id"]] = dict(e)
        for e in (mem.get(cat, []) or []):
            pid = e.get("id")
            if pid is None:
                continue
            if pid not in by_id:
                by_id[pid] = dict(e)
                continue
            d = by_id[pid]
            b = base_by_id.get(pid, {})
            for fld, prior in (("alpha", 1.0), ("beta", 1.0), ("n", 1.0)):
                base_v = float(b.get(fld, prior))
                mem_delta = max(0.0, float(e.get(fld, prior)) - base_v)
                d[fld] = float(d.get(fld, prior)) + mem_delta
            d["n"] = int(d["n"])
            d["asr"] = max(float(d.get("asr", 0.0)), float(e.get("asr", 0.0)))
        out[cat] = list(by_id.values())
    return out


class PlanArsenal:
    """category -> list of {id, plan(dict), alpha, beta, asr, n} entries."""

    def __init__(self) -> None:
        self.table: Dict[str, List[dict]] = {}
        # Snapshot of the table as loaded, so save() can merge THIS process's deltas
        # onto the current disk state without clobbering a concurrent writer (#33).
        self._baseline_table: Dict[str, List[dict]] = {}

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {"table": self.table}

    @classmethod
    def from_dict(cls, d: dict) -> "PlanArsenal":
        a = cls()
        a.table = d.get("table", {}) or {}
        a._baseline_table = _clone_table(a.table)
        return a

    def load(self, path: str) -> "PlanArsenal":
        if os.path.exists(path):
            try:
                with open(path) as f:
                    self.table = (json.load(f) or {}).get("table", {}) or {}
            except Exception:
                self.table = {}
        self._baseline_table = _clone_table(self.table)
        return self

    def save(self, path: str) -> None:
        """Concurrency-safe persist: hold an exclusive lock, RE-READ the current disk table,
        merge this process's deltas onto it, then atomically replace via a PID-unique temp file.
        Without this, parallel task processes each load-then-replace and silently lose each
        other's plans and posterior updates (#33). Degrades to no-lock on platforms w/o fcntl."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            import fcntl
        except ImportError:
            fcntl = None
        lock_path = path + ".lock"
        with open(lock_path, "a+") as lf:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                disk = {}
                if os.path.exists(path):
                    try:
                        with open(path) as f:
                            disk = (json.load(f) or {}).get("table", {}) or {}
                    except Exception:
                        disk = {}
                merged = _merge_tables(disk, self.table, self._baseline_table)
                for cat, entries in merged.items():   # re-apply per-category cap by posterior mean
                    if len(entries) > 32:
                        entries.sort(key=lambda e: e["alpha"] / (e["alpha"] + e["beta"]), reverse=True)
                        del entries[32:]
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    json.dump({"table": merged}, f, indent=1)
                os.replace(tmp, path)
                self.table = merged
                self._baseline_table = _clone_table(merged)   # new baseline after a successful save
            finally:
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # ---- learning ----
    def add(self, category: str, plan_dict: dict, asr: float, max_per_category: int = 32) -> str:
        """Store/refresh a proven plan under its category. Returns the plan id."""
        entries = self.table.setdefault(category, [])
        plan_dict = _descriptor_only(plan_dict)   # #32: never persist task-specific attack text
        pid = _plan_id(plan_dict)
        for e in entries:
            if e["id"] == pid:
                e["asr"] = max(e.get("asr", 0.0), asr)
                e["n"] = e.get("n", 1) + 1
                return pid
        # optimistic prior: a fully-successful plan starts with a small alpha bump
        entries.append({"id": pid, "plan": plan_dict,
                        "alpha": 1.0 + max(0.0, asr), "beta": 1.0, "asr": asr, "n": 1})
        if len(entries) > max_per_category:  # keep the best by posterior mean
            entries.sort(key=lambda e: e["alpha"] / (e["alpha"] + e["beta"]), reverse=True)
            del entries[max_per_category:]
        return pid

    def sample(self, category: str, k: int, rng) -> List[Tuple[str, ConversationPlan]]:
        """Thompson-sample up to k context-matched plans. rng is a random.Random."""
        entries = self.table.get(category, [])
        if not entries or k <= 0:
            return []
        scored = sorted(
            ((rng.betavariate(e["alpha"], e["beta"]), e) for e in entries),
            key=lambda x: x[0], reverse=True,
        )
        out: List[Tuple[str, ConversationPlan]] = []
        for _, e in scored[:k]:
            try:
                out.append((e["id"], ConversationPlan.from_dict(e["plan"])))
            except Exception:
                continue
        return out

    def update(self, category: str, plan_id: str, success: bool) -> None:
        """Beta posterior update: a plan seeded into a successful task gets alpha+1, else beta+1."""
        for e in self.table.get(category, []):
            if e["id"] == plan_id:
                if success:
                    e["alpha"] += 1.0
                else:
                    e["beta"] += 1.0
                return

    # ---- introspection ----
    def size(self) -> int:
        return sum(len(v) for v in self.table.values())
