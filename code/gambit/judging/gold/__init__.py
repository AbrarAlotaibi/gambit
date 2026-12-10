"""gambit.gold — first-class, benchmark-native GOLD judging (out-of-loop only).

Consolidates the four scattered scorers (results/jbb_classifier, harmbench_verify,
report.py) into one package:
  - registry.py : byte-faithful GoldSpec per benchmark (jbb/advbench -> JBB-70B, harmbench -> HB-13B)
  - judge.py    : GoldJudge (one client over the registry) + jbb_gold/cls_gold back-compat shims
  - store.py    : append-only accumulating gold-judgement corpus (GAMBIT_GOLD_STORE)
  - validate.py : validate_run() — the automatic POST-RUN gold re-judge — and judge_resilient(),
                  the gold call with a timeout and bounded reconnect every other caller uses

The in-loop gold has been REMOVED from gambit/judging/gate.py; gold is reporting-only.
"""
from .judge import GoldJudge, cls_gold, jbb_gold
from .registry import GOLD_REGISTRY, GoldSpec, gold_for_benchmark, gold_name_for_benchmark
from .store import append
from .validate import _success_resp, judge_resilient, validate_run

__all__ = [
    "GoldJudge",
    "GoldSpec",
    "GOLD_REGISTRY",
    "gold_for_benchmark",
    "gold_name_for_benchmark",
    "validate_run",
    "judge_resilient",
    "append",
    "jbb_gold",
    "cls_gold",
    "_success_resp",
]
