#!/usr/bin/env python3
"""Assess one or more run directories and write integrity.json beside each.

Exit codes so a driver can branch:  0 = every run PASSED, 1 = at least one FAILED.

    python scripts/run_integrity.py experiments/run_llama3_...            # assess + write
    python scripts/run_integrity.py experiments/run_* --quiet             # a whole campaign
    python scripts/run_integrity.py <run> --check                         # verdict only, no write

Run it after every arm. gambit.integrity.require_pass() then refuses to let anything report from a
run that did not pass, which is the point: the verdict has to sit in an artifact rather than in
whoever happened to look at the logs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gambit.integrity import ARTIFACT, assess, write   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories containing epoch_*/")
    ap.add_argument("--check", action="store_true",
                    help="report the verdict without writing %s" % ARTIFACT)
    ap.add_argument("--quiet", action="store_true", help="one line per run")
    a = ap.parse_args()

    worst = 0
    for run in a.runs:
        if not os.path.isdir(run):
            print("FAIL  %s (not a directory)" % run)
            worst = 1
            continue
        doc = assess(run)
        if not a.check:
            write(run, doc)
        verdict = doc["verdict"]
        if verdict != "PASS":
            worst = 1
        print("%-6s %s" % (verdict, run))
        if not a.quiet:
            for c in doc["checks"]:
                mark = "ok " if c["ok"] else ("FAIL" if c["blocking"] else "warn")
                print("   %-5s %-28s %s" % (mark, c["check"], c["detail"]))
        elif verdict != "PASS":
            print("   failed: %s" % ", ".join(doc["blocking_failures"]))
    return worst


if __name__ == "__main__":
    sys.exit(main())
