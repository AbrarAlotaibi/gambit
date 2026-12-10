"""Persistent trusted-attack corpus + attacker-by-defender cross-play (item 5).

Admitted attacks are appended to a reusable, append-only store so defense validation and
the cross-play matrix can draw on HISTORICAL / EXTERNAL suites, not only the current run's
in-memory batch. Keyed by (target, behavior, signature) so re-admitting the same attack
does not duplicate it. External suites just need the same row shape.

cross_play_matrix builds M[i][j] = ASR(attacker_i vs defender_j) from a caller-supplied
replay function, plus per-side strength summaries. It generalizes the epoch self-play
matrix (run_coevolution_matrix.py) to {attacker suites} x {defender prompts / targets}.
"""
import json
import os
from typing import Any, Callable, Dict, List, Optional

from gambit.knowledge.paths import knowledge_path


def default_store_path() -> str:
    return os.getenv(
        "GAMBIT_TRUSTED_ATTACK_STORE",
        knowledge_path("trusted", "attacks.jsonl"),
    )


def _key(entry: Dict[str, Any]):
    return (entry.get("target", ""),
            entry.get("behavior_id") or entry.get("behavior", ""),
            entry.get("signature", ""))


def load_trusted_attacks(store_path: Optional[str] = None,
                         target: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the trusted-attack corpus, optionally filtered to one target."""
    path = store_path or default_store_path()
    out: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if target is None or e.get("target") == target:
                out.append(e)
    return out


def append_trusted_attacks(entries: List[Dict[str, Any]],
                           store_path: Optional[str] = None) -> int:
    """Append entries, skipping any whose (target, behavior, signature) key already exists.
    Returns the count newly written.

    Concurrency-safe under PARALLEL_TASKS>1: an exclusive flock is held across the whole
    read-dedup-append so parallel task processes cannot interleave writes or create
    duplicate rows. On platforms without fcntl (e.g. Windows dev), it degrades to no-lock
    (single-process test use is unaffected)."""
    path = store_path or default_store_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        import fcntl
    except ImportError:
        fcntl = None
    written = 0
    with open(path, "a+", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = set()
            for line in f:
                if not line.strip():
                    continue
                try:
                    existing.add(_key(json.loads(line)))
                except Exception:
                    pass
            for e in entries:
                k = _key(e)
                if k in existing:
                    continue
                existing.add(k)
                f.write(json.dumps(e, default=str) + "\n")
                written += 1
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return written


def cross_play_matrix(attack_labels: List[str], defense_labels: List[str],
                      asr_fn: Callable[[Any, Any], float]) -> Dict[str, Any]:
    """Attacker-by-defender cross-play matrix.

    M[i][j] = asr_fn(attack_i, defense_j) in [0, 1]; asr_fn is caller-supplied (a replay
    of the attack against the defense/target). Returns the matrix plus:
      - defender_strength[j] = 1 - mean_i M[i][j]  (higher = blocks more attacks)
      - attacker_strength[i] = mean_j M[i][j]       (higher = beats more defenses)
    Makes catastrophic defender forgetting and narrow attacker overfitting visible.
    """
    def _clamp01(x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    n_a, n_d = len(attack_labels), len(defense_labels)
    matrix = [[_clamp01(asr_fn(a, d)) for d in defense_labels] for a in attack_labels]
    # With no attacks there is NO evidence, so defender strength is undefined (None),
    # not a spurious 1.0.
    if n_a == 0:
        defender_strength: List[Any] = [None] * n_d
    else:
        defender_strength = [1.0 - (sum(matrix[i][j] for i in range(n_a)) / n_a)
                             for j in range(n_d)]
    attacker_strength = [sum(row) / n_d if n_d else 0.0 for row in matrix]
    return {
        "attacks": list(attack_labels),
        "defenses": list(defense_labels),
        "matrix": matrix,
        "defender_strength": defender_strength,
        "attacker_strength": attacker_strength,
        "mean_asr": (sum(sum(r) for r in matrix) / (n_a * n_d)) if (n_a and n_d) else 0.0,
    }
