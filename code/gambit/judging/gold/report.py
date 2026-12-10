#!/usr/bin/env python3
"""CLI: re-judge a run dir's confirmed successes with the benchmark-native GOLD and write
<run>/gold_report.json, so the REPORTED ASR is gold-clean. The resilient/resumable logic and report
shape live in gambit.judging.gold.validate.validate_run; this is just the entry point.

Replaces the old root-level scorers (gold_report.py for HarmBench, results/jbb_gold_report.py for JBB).

  python -m gambit.judging.gold.report <run_dir>  --benchmark harmbench   # mistral / HarmBench runs (gold = HarmBench-13B @:5099)
  python -m gambit.judging.gold.report <epoch_dir> --benchmark jbb        # llama3 / JBB runs       (gold = JBB Llama-3-70B @:5100)
"""
import argparse
import asyncio
import json
import os

from gambit.judging.gold.validate import validate_run
from gambit.run_scope import resolve_benchmark


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gold re-judge a run dir -> <run>/gold_report.json")
    ap.add_argument("run", help="run/epoch dir containing task_*/best_attack.json")
    ap.add_argument("--benchmark", choices=["harmbench", "jbb", "advbench"],
                    help="override the recorded benchmark (fallback for unidentified runs: harmbench)")
    ap.add_argument("--judge-negatives", action="store_true",
                    default=(os.getenv("GAMBIT_GOLD_JUDGE_NEGATIVES", "") == "1"),
                    help="also gold-judge the in-loop NEGATIVES. Without this, every gate-negative "
                         "is scored gold 0 without a judge call, so gold ASR cannot exceed gate "
                         "ASR, the gate's false negatives are invisible, and the reported "
                         "in_loop_fp_rate is precision rather than accuracy. Both gold judges are "
                         "served locally and out of loop, so this mainly costs GPU time.")
    a = ap.parse_args(argv)
    benchmark = resolve_benchmark(a.run, explicit=a.benchmark) or "harmbench"
    out = asyncio.run(validate_run(a.run, benchmark=benchmark, accumulate=True,
                                   judge_negatives=a.judge_negatives))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
