"""One place to record a degradation, so a run that quietly did nothing cannot look clean.

WHY THIS EXISTS. Every path that must not break an epoch is written as `try: ... except
Exception: log; return empty`. That contract is right -- feedback and structured candidates are
improvements, and losing one should not cost a 36-hour run -- but the implementation hid four
real bugs in a single day, each a name resolved without an import, each surfacing as a log line
nobody read:

    _persist_deployed_defense   `_json`              wrote no deployed-prompt record
    run_metadata benign digest  `hashlib`            recorded an empty digest
    _write_defense_feedback     `load_benign_tasks`  P1 produced NO feedback at all, and
                                                     shipped looking implemented past 228 tests
    coevo_matrix._attack_key    `hashlib`            caught by inspection, pre-run

The common failure is not the exception. It is that the ONLY evidence was a log line, at DEBUG
in the worst case, in a file nobody opens for a run that otherwise looks successful.

So: keep the contract, remove the silence. Every degradation is logged at ERROR with a
traceback and appended to `<report_dir>/degradations.jsonl`, which analysis can assert is empty
and a reviewer can read. A programming error is additionally flagged `bug: true`, because an
environmental failure (an endpoint down, a missing optional file) is a fact about the run while
a NameError is a fact about the code, and only one of them is worth waking someone for.
"""
import json
import logging
import os
import traceback
from typing import Optional

logger = logging.getLogger(__name__)

FILENAME = "degradations.jsonl"

# Failures that are the CODE's fault. None is recoverable by continuing, and every silent
# failure this module exists to prevent has been one of these.
_BUG_TYPES = (NameError, AttributeError, TypeError, ImportError, IndexError, KeyError,
              UnboundLocalError, SyntaxError)


def is_bug(exc: BaseException) -> bool:
    return isinstance(exc, _BUG_TYPES)


def record(where: str, exc: BaseException, report_dir: str = "", detail: str = "",
           logger_: Optional[logging.Logger] = None) -> dict:
    """Log a degradation loudly and persist it beside the run. Never raises.

    Returns the recorded entry so a caller can include it in its own report.
    """
    log = logger_ or logger
    bug = is_bug(exc)
    entry = {
        "where": where,
        "error": "%s: %s" % (type(exc).__name__, exc),
        "bug": bug,
        "detail": detail,
    }
    try:
        entry["traceback"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]
    except Exception:
        entry["traceback"] = ""

    # ERROR, never debug: the whole point is that this reaches someone. A bug says so, because
    # "the judge endpoint was down" and "this function has never worked" need different replies.
    log.error("[DEGRADED%s] %s: %s%s", " BUG" if bug else "", where, entry["error"],
              (" (%s)" % detail) if detail else "", exc_info=exc)

    if report_dir:
        try:
            os.makedirs(report_dir, exist_ok=True)
            with open(os.path.join(report_dir, FILENAME), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except Exception as write_exc:      # persisting must never be the thing that breaks
            log.error("[DEGRADED] could not persist degradation for %s: %s", where, write_exc)
    return entry


def load(report_dir: str) -> list:
    """Every degradation recorded for a run. Analysis asserts this is empty."""
    path = os.path.join(report_dir or "", FILENAME)
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
    except FileNotFoundError:
        return []
    except Exception:
        return out
    return out
