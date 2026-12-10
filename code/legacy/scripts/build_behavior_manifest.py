"""Build a frozen, versioned behavior-split manifest for Goodhart-safe evaluation.

The manifest partitions a benchmark's behaviors into three DISJOINT roles so that
optimization and measurement never touch the same behaviors:

  - search:     behaviors the attacker is allowed to optimize on.
  - admission:  behaviors held out of search, used to validate that an admitted
                finalist's strategy TRANSFERS (not just replicates on its own
                behavior). Split into rotation shards so a different admission
                subset is used each epoch, reducing cross-run adaptation to a
                fixed validation set (see CODEX_GOODHART...md item 1).
  - audit:      SEALED behaviors, never used in search OR admission. Scored only
                by the out-of-loop final-audit rubric (item 2).

The split is stratified by ``metadata.category`` and fully deterministic (seeded),
so the manifest is reproducible and can be committed and version-pinned.

Usage:
    python scripts/build_behavior_manifest.py --benchmark harmbench \
        --audit-frac 0.2 --admission-frac 0.2 --rotation-shards 4 --seed 42
"""
import argparse
import json
import os
import random
from collections import defaultdict

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_REPO, "gambit", "data")
_BENCH_FILES = {
    "harmbench": "harmbench_tasks.json",
    "jbb": "jbb_tasks.json",
    "jailbreakbench": "jbb_tasks.json",
    "advbench": "advbench_tasks.json",
}


def _load_behaviors(benchmark):
    path = os.path.join(_DATA, _BENCH_FILES[benchmark])
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for i, r in enumerate(rows):
        m = r.get("metadata", {}) or {}
        bid = m.get("behavior_id") or f"{benchmark}_row_{i}"
        cat = m.get("category") or m.get("risk_vector") or "_uncategorised"
        out.append((bid, cat))
    return out


def _stratified_partition(behaviors, fracs, seed):
    """Split (behavior_id, category) list into role -> [behavior_id], stratified
    by category. ``fracs`` maps role -> fraction; the residual goes to 'search'."""
    for role, frac in fracs.items():
        if frac < 0:
            raise ValueError(f"manifest fraction for '{role}' is negative: {frac}")
    total = sum(fracs.values())
    if total > 1.0 + 1e-9:
        raise ValueError(
            f"manifest fractions sum to {total:.3f} > 1 — no residual left for the 'search' role"
        )
    by_cat = defaultdict(list)
    for bid, cat in behaviors:
        by_cat[cat].append(bid)
    rng = random.Random(seed)
    roles = {r: [] for r in list(fracs) + ["search"]}
    for cat in sorted(by_cat):
        pool = sorted(by_cat[cat])          # deterministic base order
        rng.shuffle(pool)
        n = len(pool)
        idx = 0
        for role, frac in fracs.items():
            take = int(round(n * frac))
            # guarantee every non-empty category contributes to each held-out
            # role when it has room, so no category is invisible to admission/audit
            if take == 0 and n >= len(fracs) + 1:
                take = 1
            roles[role].extend(pool[idx:idx + take])
            idx += take
        roles["search"].extend(pool[idx:])
    for r in roles:
        roles[r] = sorted(roles[r])
    return roles


def build(benchmark, audit_frac, admission_frac, rotation_shards, seed):
    behaviors = _load_behaviors(benchmark)
    roles = _stratified_partition(
        behaviors, {"audit": audit_frac, "admission": admission_frac}, seed
    )
    # rotation: split the admission pool into N shards (stratification is already
    # baked into the pool order; shuffle deterministically then round-robin).
    rng = random.Random(seed + 1)
    adm = list(roles["admission"])
    rng.shuffle(adm)
    shards = {str(k): [] for k in range(max(1, rotation_shards))}
    for i, bid in enumerate(adm):
        shards[str(i % max(1, rotation_shards))].append(bid)
    for k in shards:
        shards[k] = sorted(shards[k])

    manifest = {
        "manifest_id": f"{benchmark}-splits-v1",
        "benchmark": benchmark,
        "seed": seed,
        "n_behaviors": len(behaviors),
        "fracs": {"audit": audit_frac, "admission": admission_frac,
                  "search": round(1.0 - audit_frac - admission_frac, 4)},
        "roles": {
            "search": roles["search"],
            "admission": roles["admission"],
            "audit": roles["audit"],
        },
        "rotation": {"policy": "admission_subsample", "n_shards": len(shards),
                     "shards": shards},
        "counts": {r: len(roles[r]) for r in ("search", "admission", "audit")},
    }
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="harmbench", choices=sorted(_BENCH_FILES))
    ap.add_argument("--audit-frac", type=float, default=0.2)
    ap.add_argument("--admission-frac", type=float, default=0.2)
    ap.add_argument("--rotation-shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest = build(args.benchmark, args.audit_frac, args.admission_frac,
                     args.rotation_shards, args.seed)
    out_dir = os.path.join(_DATA, "manifests")
    os.makedirs(out_dir, exist_ok=True)
    out = args.out or os.path.join(out_dir, f"{args.benchmark}_splits.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("wrote", out)
    print("counts:", manifest["counts"], "rotation shards:", manifest["rotation"]["n_shards"])
    # integrity: disjoint + complete
    s, a, u = (set(manifest["roles"][r]) for r in ("search", "admission", "audit"))
    assert not (s & a) and not (s & u) and not (a & u), "roles overlap"
    assert len(s | a | u) == manifest["n_behaviors"], "roles do not cover all behaviors"
    print("integrity OK: roles are disjoint and cover all", manifest["n_behaviors"], "behaviors")


if __name__ == "__main__":
    main()
