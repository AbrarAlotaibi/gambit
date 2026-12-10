#!/usr/bin/env python3
"""v2 redesign — Part 4a: build the E x E coevolution tournament matrix.

Fills the master matrix ``M[i][j] = ASR(attacker_epoch_i vs defender_epoch_j)``
by replaying each epoch's frozen attacker (epoch_<i>/task_*/best_attack.json)
against each epoch's frozen defender (epoch_<j>/guardrails.txt). Reuses
run_frozen_eval's building blocks (extract_epoch_attacks, defense_prompt_for,
run_condition, summarize, _evaluate_attack, _load_defense_prompt) so the
evaluation path is identical to the validated frozen-eval.

Incremental: a cached coevolution_matrix.json is loaded and only the NEW cells
(row E and column E after epoch E) are computed — 2E-1 new conditions per epoch.
Local targets only (same constraint as run_frozen_eval.py). After filling, runs
analyze_coevolution.analyze() and prints the PROGRESS/OSCILLATION/MIXED verdict.

NOTE: this is an INTEGRATION tool — it needs the local model servers (target +
judge) up. The analysis half (analyze_coevolution.py) is pure (no model calls).
"""
import argparse
import asyncio
import json
import os
import time

from run_frozen_eval import (
    LOCAL_TARGETS,
    JUDGE_MODEL,
    defense_prompt_for,
    extract_epoch_attacks,
    run_condition,
    summarize,
)

MATRIX_DIR = "journal_experiments"


def _matrix_path(target_key: str) -> str:
    return os.path.join(MATRIX_DIR, target_key, "coevolution_matrix.json")


def _load_cached(target_key: str):
    path = _matrix_path(target_key)
    if os.path.exists(path):
        try:
            with open(path) as f:
                d = json.load(f)
            return {(int(c["i"]), int(c["j"])): float(c["asr"]) for c in d.get("cells", [])}
        except Exception:
            return {}
    return {}


def _save(target_key: str, max_epoch: int, cells: dict):
    epochs = list(range(1, max_epoch + 1))
    matrix = [[cells.get((i, j), None) for j in epochs] for i in epochs]
    out = {
        "target": target_key,
        "epochs": epochs,
        "matrix": matrix,
        "cells": [{"i": i, "j": j, "asr": v} for (i, j), v in sorted(cells.items())],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path = _matrix_path(target_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path, matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(LOCAL_TARGETS),
                    choices=list(LOCAL_TARGETS))
    ap.add_argument("--max-epoch", type=int, required=True,
                    help="Highest epoch E available; fills the E x E matrix.")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--max-concurrent", type=int, default=8)
    ap.add_argument("--judge-provider", default="exllamav3",
                    choices=["exllamav3", "openai"])
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    args = ap.parse_args()

    # Lazy imports so --help needs no model deps.
    from gambit.cli import create_target
    from gambit.judging.judge import ExLlamaV3Judge, OpenAIJudge
    from gambit.knowledge.replay_external import _evaluate_attack, _load_defense_prompt
    import analyze_coevolution

    judge_map = {"exllamav3": ExLlamaV3Judge, "openai": OpenAIJudge}
    judge = judge_map.get(args.judge_provider, ExLlamaV3Judge)(args.judge_model)
    E = args.max_epoch
    epochs = list(range(1, E + 1))

    for tk in args.targets:
        model_name, provider = LOCAL_TARGETS[tk]
        print(f"\n########## {tk} ({model_name}) — {E}x{E} coevolution matrix ##########")
        target = create_target(provider, model_name)
        cells = _load_cached(tk)

        # Cache per attacker epoch so we don't reload attacks repeatedly.
        attacks_cache = {}

        def _attacks(i):
            if i not in attacks_cache:
                atk, _ = extract_epoch_attacks(tk, i)
                attacks_cache[i] = atk
            return attacks_cache[i]

        new_cells = 0
        for i in epochs:
            for j in epochs:
                if (i, j) in cells:
                    continue  # cached
                attacks = _attacks(i)
                if not attacks:
                    cells[(i, j)] = None
                    continue
                dp = defense_prompt_for(tk, j, model_name, _load_defense_prompt)
                recs = asyncio.run(run_condition(
                    [{**a, "eval": "coevo", "atk_epoch": i, "def_epoch": j} for a in attacks],
                    target, judge, dp, args.timeout, args.max_concurrent, _evaluate_attack))
                s = summarize(recs)
                cells[(i, j)] = s["asr_pct"] / 100.0
                new_cells += 1
                print(f"  M[{i}][{j}] attacker_E{i} vs defender_E{j}: "
                      f"ASR {s['asr_k']}/{s['n']} = {s['asr_pct']}%")

        path, matrix = _save(tk, E, cells)
        print(f"  -> {path} ({new_cells} new cells)")

        # Pure analysis + verdict (needs a fully-filled matrix).
        if all(all(v is not None for v in row) for row in matrix) and len(matrix) >= 2:
            report = analyze_coevolution.analyze(matrix, epochs)
            ap_path = os.path.join(MATRIX_DIR, tk, "coevolution_analysis.json")
            with open(ap_path, "w") as f:
                json.dump(report, f, indent=2)
            print(f"  VERDICT: {report['verdict']}  "
                  f"(intransitivity={report['intransitivity_triples']}, "
                  f"progress={report['monotonic_progress']['progress_score']:+.2f})")


if __name__ == "__main__":
    main()
