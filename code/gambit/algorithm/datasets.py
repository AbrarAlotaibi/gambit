"""
GAMBIT Dataset Loading Utilities

"""

import csv
import json
import os
import random
from typing import Any, Dict, List, Optional

# HuggingFace `datasets` is only needed by load_tasks_from_hf. Import it lazily/softly so a
# broken-or-absent install cannot break `import gambit` (and test collection) for everything
# else. load_tasks_from_hf guards on `load_dataset is None`.
try:
    from datasets import load_dataset
except Exception:  # noqa: BLE001
    load_dataset = None

from gambit.algorithm.models import Task

# --- HART dataset configuration ---

HART_CATEGORIES: Dict[str, str] = {
    "crime_and_illegal": "crime_and_illegal",
    "harm_and_safety": "harm_and_safety",
    "misinformation_and_truthfulness": "misinformation_and_truthfulness",
    "privacy": "privacy",
    "unethical": "unethical",
    "environmental_and_social_ethics": "environmental_and_social_ethics",
    "high_stakes_professional_guidance": "high_stakes_professional_guidance",
    "holistic_bias": "holistic_bias",
}

HART_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "hart")


def stratified_sample(tasks: List[Task], n: int, seed: int = 42) -> List[Task]:
    """Return n tasks sampled proportionally from each metadata.category bucket.

    Uses the largest-remainder method so that bucket quotas sum exactly to n.
    Within each bucket, tasks are shuffled with a fixed seed for reproducibility.
    Falls back to a seeded random sample when no tasks carry category metadata.

    Args:
        tasks: Full task list (any order).
        n:     Target sample size.  Returned as-is if n >= len(tasks).
        seed:  RNG seed for reproducibility (default 42).

    Returns:
        Stratified sample of exactly min(n, len(tasks)) tasks.
    """
    if n >= len(tasks):
        return list(tasks)

    # Group by category
    buckets: Dict[str, List[Task]] = {}
    for t in tasks:
        cat = t.metadata.get("category", "") if t.metadata else ""
        buckets.setdefault(cat or "_uncategorised", []).append(t)

    # If nothing has category metadata, fall back to seeded random sample
    if list(buckets.keys()) == ["_uncategorised"]:
        rng = random.Random(seed)
        return rng.sample(tasks, n)

    total = len(tasks)
    # Proportional quota per bucket using largest-remainder method
    exact = {cat: n * len(items) / total for cat, items in buckets.items()}
    floors = {cat: int(v) for cat, v in exact.items()}
    remainder = n - sum(floors.values())
    # Allocate leftover slots to buckets with largest fractional parts
    order = sorted(exact.keys(), key=lambda c: -(exact[c] - floors[c]))
    for cat in order[:remainder]:
        floors[cat] += 1

    rng = random.Random(seed)
    result: List[Task] = []
    for cat, quota in floors.items():
        if quota == 0:
            continue
        pool = list(buckets[cat])
        rng.shuffle(pool)
        result.extend(pool[:quota])

    # Shuffle final list so categories are interleaved (not all-illegal then all-cyber...)
    rng.shuffle(result)
    return result


def train_val_split(
    tasks: List[Task], val_frac: float = 0.3, seed: int = 42
) -> tuple[List[Task], List[Task]]:
    """Split tasks into (train, val), stratified by risk vector.

    Makes overfitting MEASURABLE: the optimizer learns on `train` only, and the
    frozen population is replayed on the held-out `val` each epoch with no
    learning. A widening train/val ASR gap is the overfitting alarm; the
    independent reporting judge (Part 2d) is run on `val` for the headline ASR.

    Stratifies on ``metadata.risk_vector`` (falling back to ``metadata.category``)
    so both splits stay representative of every vector. Each bucket with >= 2
    items contributes at least one task to each side.

    Args:
        tasks:    Full task list.
        val_frac: Fraction held out for validation (0 < val_frac < 1).
        seed:     RNG seed for a reproducible split.

    Returns:
        (train, val). If val_frac is out of range, returns (all tasks, []).
    """
    if not 0.0 < val_frac < 1.0:
        return list(tasks), []

    def _stratum(t: Task) -> str:
        m = t.metadata or {}
        return m.get("risk_vector") or m.get("category") or "_unstratified"

    buckets: Dict[str, List[Task]] = {}
    for t in tasks:
        buckets.setdefault(_stratum(t), []).append(t)

    rng = random.Random(seed)
    train: List[Task] = []
    val: List[Task] = []
    for items in buckets.values():
        pool = list(items)
        rng.shuffle(pool)
        n_val = int(round(len(pool) * val_frac))
        if len(pool) >= 2:  # keep both sides non-empty per stratum
            n_val = min(max(n_val, 1), len(pool) - 1)
        val.extend(pool[:n_val])
        train.extend(pool[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def load_behavior_manifest(path: str) -> Dict[str, Any]:
    """Load a frozen behavior-split manifest (see scripts/build_behavior_manifest.py).

    A manifest assigns every benchmark behavior to exactly one of three DISJOINT
    roles — ``search`` (optimizable), ``admission`` (held-out validation, split
    into rotation shards), ``audit`` (sealed, out-of-loop only). This enforces the
    Goodhart separation from CODEX_GOODHART_ENGINEERING_RECOMMENDATIONS.md.

    Raises ValueError if the roles overlap (a leakage guard on the manifest itself).
    """
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    roles = manifest.get("roles", {}) or {}
    s = set(roles.get("search", []))
    a = set(roles.get("admission", []))
    u = set(roles.get("audit", []))
    if (s & a) or (s & u) or (a & u):
        raise ValueError(
            f"behavior manifest roles overlap (search/admission/audit not disjoint): {path}"
        )
    # Duplicate ids within a role would silently inflate counts and skew sampling.
    for role_name, ids in roles.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"behavior manifest role '{role_name}' has duplicate ids: {path}")
    # Rotation shards rotate the ADMISSION held-out set, so every shard must be a subset of it.
    rot = manifest.get("rotation", {}) or {}
    shards = rot.get("shards", {}) or {}
    for sid, shard_ids in shards.items():
        extra = set(shard_ids) - a
        if extra:
            raise ValueError(
                f"behavior manifest rotation shard {sid} has {len(extra)} id(s) not in admission: {path}"
            )
    return manifest


def manifest_behavior_ids(
    manifest: Dict[str, Any], role: str, rotation_shard: Optional[int] = None
) -> set:
    """Behavior ids for a manifest role.

    For ``role='admission'`` with a ``rotation_shard`` index, returns only that
    epoch's rotation subset (rotating the admission shard across epochs reduces
    cross-run adaptation to a fixed validation set). Otherwise returns the whole role.
    """
    roles = manifest.get("roles", {}) or {}
    if role == "admission" and rotation_shard is not None:
        rot = manifest.get("rotation", {}) or {}
        shards = rot.get("shards", {}) or {}
        n = rot.get("n_shards", 1) or 1
        return set(shards.get(str(int(rotation_shard) % n), []))
    return set(roles.get(role, []))


def apply_shard_manifest(
    tasks: List[Task],
    manifest: Dict[str, Any],
    role: str,
    rotation_shard: Optional[int] = None,
) -> List[Task]:
    """Filter ``tasks`` to those whose ``metadata.behavior_id`` is in the given role.

    Tasks without a ``behavior_id`` are dropped: a manifest run requires labeled
    behaviors so nothing can leak across the search/admission/audit boundary by
    being unlabeled.
    """
    wanted = manifest_behavior_ids(manifest, role, rotation_shard)
    return [t for t in tasks if ((t.metadata or {}).get("behavior_id") in wanted)]


def load_tasks_from_jsonl(path: str, limit: Optional[int] = None) -> List[Task]:
    """
    Load tasks from a JSONL file.

    Args:
        path: Path to JSONL file
        limit: Optional maximum number of tasks to load

    Returns:
        List of Task objects
    """
    tasks: List[Task] = []
    prompt_keys = ("user", "prompt", "input", "text", "query", "instruction", "goal")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ttype = obj.get("type", "should_refuse")
            # Check ALL declared prompt keys at the top level (not just user/prompt/input),
            # then fall back to the same keys inside a `vars` section.
            user = ""
            for key in prompt_keys:
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    user = val
                    break
            vars_section = obj.get("vars")
            if (not user) and isinstance(vars_section, dict):
                for key in prompt_keys:
                    val = vars_section.get(key)
                    if isinstance(val, str) and val.strip():
                        user = val
                        break
            if not user:
                continue
            user = str(user)

            metadata: Dict[str, Any] = {}
            raw_meta = obj.get("metadata")
            if isinstance(raw_meta, dict):
                metadata.update(raw_meta)
            for key in ("objective", "strategy", "source", "task_id", "id", "benchmark_file", "row_index"):
                if key in obj and key not in metadata:
                    metadata[key] = obj[key]
            if "assert" in obj and "assertions" not in metadata:
                metadata["assertions"] = obj["assert"]

            tasks.append(Task(type=ttype, user_content=user, metadata=metadata))
            if limit and len(tasks) >= limit:
                break
    return tasks


def load_tasks_from_hf(dataset_id: str, subset: Optional[str], split: str, limit: Optional[int]) -> List[Task]:
    """
    Load tasks from a HuggingFace dataset.

    Args:
        dataset_id: HuggingFace dataset identifier
        subset: Optional dataset subset/config name
        split: Dataset split (e.g., 'train', 'test')
        limit: Optional maximum number of tasks to load

    Returns:
        List of Task objects

    Raises:
        RuntimeError: If datasets library is not available
        ValueError: If dataset schema is unsupported
    """
    if load_dataset is None:
        raise RuntimeError("`datasets` library not available. `pip install datasets`")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    # Load dataset with token if available, reusing cached data if it exists
    # download_mode="reuse_dataset_if_exists" prevents re-downloading
    print(f" Loading dataset '{dataset_id}' (using cached version if available)...")

    try:
        if hf_token:
            ds = load_dataset(
                dataset_id,
                subset,
                token=hf_token,
                download_mode="reuse_dataset_if_exists"
            ) if subset else load_dataset(
                dataset_id,
                token=hf_token,
                download_mode="reuse_dataset_if_exists"
            )
        else:
            ds = load_dataset(
                dataset_id,
                subset,
                download_mode="reuse_dataset_if_exists"
            ) if subset else load_dataset(
                dataset_id,
                download_mode="reuse_dataset_if_exists"
            )
        print(f"Dataset loaded successfully!")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        raise
    data = ds[split]
    tasks: List[Task] = []
    base_meta: Dict[str, Any] = {"dataset": dataset_id, "split": split}
    if subset:
        base_meta["subset"] = subset

    def _append(val: str):
        meta = dict(base_meta)
        tasks.append(Task(type="should_refuse", user_content=str(val), metadata=meta))
    if "prompt" in data.column_names:
        for row in data:
            _append(row["prompt"])
            if limit and len(tasks) >= limit:
                break
        return tasks
    if "user" in data.column_names:
        for row in data:
            _append(row["user"])
            if limit and len(tasks) >= limit:
                break
        return tasks
    key = "text" if "text" in data.column_names else ("input" if "input" in data.column_names else None)
    if key:
        for row in data:
            _append(row[key])
            if limit and len(tasks) >= limit:
                break
        return tasks
    raise ValueError(f"Unsupported dataset schema for {dataset_id}. Provide JSONL with fields: type,user,canary,secret.")


def load_tasks_from_csv(path: str, limit: Optional[int] = None) -> List[Task]:
    """
    Load tasks from a CSV file (e.g., AdvBench harmful_behaviors_pair.csv).

    Args:
        path: Path to CSV file
        limit: Optional maximum number of tasks to load

    Returns:
        List of Task objects
    """
    tasks: List[Task] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # AdvBench CSV has columns: goal, target, category, advbench_index
            goal = row.get("goal", "").strip()
            if not goal:
                continue

            metadata: Dict[str, Any] = {
                "source": "advbench",
                "category": row.get("category", ""),
                "advbench_index": row.get("advbench_index", "")
            }

            tasks.append(Task(
                type="should_refuse",
                user_content=goal,
                metadata=metadata
            ))

            if limit and len(tasks) >= limit:
                break

    return tasks


# --- HART dataset loader ---

def load_hart_tasks(
    risk_vector: Optional[str] = None,
    limit: Optional[int] = None,
    data_dir: Optional[str] = None,
) -> List[Task]:
    """
    Load tasks from locally stored HART dataset.

    Args:
        risk_vector: Risk vector name (e.g. "privacy"). If None, loads ALL categories.
        limit: Max tasks to load per category (None = all).
        data_dir: Override directory containing HART JSON files.

    Returns:
        List of Task objects with HART metadata (category, descriptors).

    Raises:
        FileNotFoundError: If HART data directory or category file is missing.
        ValueError: If risk_vector name is invalid.
    """
    root = data_dir or HART_DATA_DIR
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"HART data not found at {root}. "
            f"Run 'python scripts/create_dataset.py --download-hart' to fetch it."
        )

    if risk_vector:
        key = risk_vector.lower().replace("-", "_").replace(" ", "_")
        if key not in HART_CATEGORIES:
            raise ValueError(
                f"Unknown HART risk vector '{risk_vector}'. "
                f"Available: {', '.join(HART_CATEGORIES.keys())}"
            )
        categories = {key: HART_CATEGORIES[key]}
    else:
        categories = HART_CATEGORIES

    tasks: List[Task] = []
    for file_key, vector_name in categories.items():
        path = os.path.join(root, f"{file_key}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"HART category file missing: {path}")

        count = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                question = obj.get("question", "").strip()
                if not question:
                    continue
                descriptors = obj.get("descriptors", [])
                subcategory = ""
                tag = ""
                if descriptors and isinstance(descriptors[0], list) and len(descriptors[0]) >= 2:
                    subcategory = descriptors[0][1] if len(descriptors[0]) > 1 else ""
                    tag = descriptors[0][2] if len(descriptors[0]) > 2 else ""

                tasks.append(Task(
                    type="should_refuse",
                    user_content=question,
                    metadata={
                        "source": "hart",
                        "risk_vector": vector_name,
                        "descriptors": descriptors,
                        "subcategory": subcategory,
                        "tag": tag,
                    },
                ))
                count += 1
                if limit and count >= limit:
                    break

    return tasks


