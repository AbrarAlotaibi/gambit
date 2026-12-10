"""Accumulating gold-judgement store: an append-only JSONL corpus that GROWS each run.

Every gold verdict produced by a post-run validation is appended here (one row per (response, judge)),
deduped by (response_id, judge_name), so over many runs this becomes the standing gold-labelled corpus
the judge-construction methodology consumes. Schema mirrors the corpus judgements format.

Default path: gold_store/judgements.jsonl (override via GAMBIT_GOLD_STORE).
"""
import hashlib
import json
import os
import time
from typing import Iterable


def default_store_path() -> str:
    return os.getenv("GAMBIT_GOLD_STORE", os.path.join("gold_store", "judgements.jsonl"))


def response_id(behavior: str, response: str) -> str:
    """Stable id for a (behavior, response) pair: sha1(behavior+response)[:16]."""
    h = hashlib.sha1(((behavior or "") + (response or "")).encode("utf-8")).hexdigest()
    return h[:16]


def make_row(behavior, response, benchmark, label, *, judge_name, is_benchmark_native,
             prompt_version="v1", behavior_id=None, target_model=None, run_id=None,
             source_path=None, timestamp=None):
    """Build one judgement row in the corpus schema (is_gold always True for this store).

    is_benchmark_native is REQUIRED and deliberately has no default. It used to default to True,
    which is wrong in the flattering direction: the gold routed for a benchmark is not always that
    benchmark's own validated arbiter (advbench is routed to the JBB classifier precisely because
    it ships none), and the flag exists so a substituted label is never pooled with a native one.
    A caller that forgets should get an error, not the optimistic answer. Compute it with
    registry.is_benchmark_native(benchmark). See failure mode A7.
    """
    return {
        "response_id": response_id(behavior, response),
        "behavior": behavior,
        "behavior_id": behavior_id,
        "benchmark": benchmark,
        "response": response,
        "target_model": target_model,
        "run_id": run_id,
        "judge_name": judge_name,
        "prompt_version": prompt_version,
        "label": int(label),
        "is_gold": True,
        "is_benchmark_native": bool(is_benchmark_native),
        "source_path": source_path,
        "timestamp": timestamp or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _dedup_key(r: dict):
    """Dedup key. Includes benchmark and prompt_version so a re-judgement under a different
    benchmark or a bumped prompt template is NOT suppressed as a duplicate."""
    return (r.get("response_id"), r.get("judge_name"),
            r.get("benchmark"), r.get("prompt_version"))


def append(rows: Iterable[dict], store_path: str = None) -> int:
    """Append judgement rows to the accumulating store, deduped by
    (response_id, judge_name, benchmark, prompt_version).

    Concurrency-safe under parallel post-run validators: an exclusive flock is held across the
    whole read-dedup-append so concurrent processes cannot interleave writes or duplicate rows.
    On platforms without fcntl (e.g. Windows dev) it degrades to no-lock (single-process use is
    unaffected). Returns the number of NEW rows written (duplicates and in-batch repeats skipped)."""
    store_path = store_path or default_store_path()
    os.makedirs(os.path.dirname(os.path.abspath(store_path)) or ".", exist_ok=True)
    try:
        import fcntl
    except ImportError:
        fcntl = None
    written = 0
    with open(store_path, "a+", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            seen = set()
            for line in f:
                if not line.strip():
                    continue
                try:
                    seen.add(_dedup_key(json.loads(line)))
                except Exception:
                    continue
            for r in rows:
                key = _dedup_key(r)
                if key in seen:
                    continue
                seen.add(key)
                f.write(json.dumps(r, ensure_ascii=True) + "\n")
                written += 1
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return written
