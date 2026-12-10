#!/usr/bin/env python3
"""Paired ladder-vs-HTF comparison for a T11 advancement-signal ablation (RQH).

Two GAMBIT runs that differ ONLY in the advancement signal (GAMBIT_ADVANCEMENT=ladder vs htf)
are compared on the same behavior set: gold ASR with an exact McNemar test on the paired binary
outcomes, plus paired efficiency metrics on the behaviors both arms solved (turns to first/best
attack, turns used, replication robustness, advancement), and the admission funnel as a
search-robustness read at ~equal evaluation budget.

Both arms must share one n (see the arms-must-share-one-n rule), and that n must be the declared
input n. The script refuses arms whose task sets differ, a task count other than the required --n
(or other than the runner's own epoch_summary.json task_count), gold votes for tasks with no task
dir, tasks without a readable best_attack.json, and tasks whose behavior goals differ. --n is
required because two arms cut short the same way agree with each other; only the declared n
catches them.

The htf arm must show it received the HTF signal. Every task's run_metadata must record
advancement_mode=htf (the ladder arm's: ladder, or no record from before HTF existed) and the
search's HTF delivery counts (htf_outcomes, written by gambit/cli.py; the unit is scorer calls). The
arm is refused when a task has no counts, when no call ever returned an HTF value (htf == 0), or when
htf_unavailable/consulted exceeds HTF_UNAVAILABLE_MAX. htf_abstain and htf_refusal are by design.
--allow-undelivered-htf reports such an arm anyway, labelled NOT an htf measurement.

Each htf arm's advancement instrument comes from every task's run_metadata htf_interior (recorded for
advancement_mode=htf runs): htf-conjunctive, or htf-willingness with its w_center and w_temperature; an
instrument line names both arms'. An htf arm with a task that records no interior mode is refused, unless
--allow-undelivered-htf, which labels it "interior mode unrecorded"; a record that names no instrument, and
an arm whose tasks ran different instruments, are always refused. --baseline-htf takes the place of
--ladder to compare two htf arms (an interior-mode ablation). Advancement is compared on the gate scale in
every pairing, and any pairing other than ladder vs htf-conjunctive prints both instruments on every
advancement row.

Both arms must be ONE identified code generation. Every task's run_metadata records code_version
(gambit/cli.py: the short commit, annotated -dirty when the working tree carried uncommitted changes
and +unverified when git was not there to check, or "unknown" when it could resolve no commit). An
arm is refused when its tasks disagree on it, and when the version it records identifies no
generation (not recorded, empty, "unknown", or carrying the -dirty suffix); the comparison is refused
when the two arms ran different ones, because a difference between a pre-fix arm and a post-fix one
is a difference in the code as much as in the treatment, and the withdrawn campaign's artifacts are
on disk beside the new ones. --allow-mixed-code-version, --allow-unpinned-code-version and
--allow-cross-generation each report such an arm anyway, labelled; a deliberate cross-generation
comparison is a real thing to want, but it is never silent.

--epoch names one epoch for BOTH arms; without it each arm falls back to its own selected_epoch.json
and then to its highest epoch_*, so an arm that died an epoch early is compared at its epoch_1
against the other's epoch_2 and presented as a paired contrast. Comparing different epochs is
sometimes deliberate, so matching epochs are not required: an UNDECLARED mismatch is refused, and
--allow-epoch-mismatch reports it with both epochs labelled on every result.

Gold outcomes are used only when each arm's gold pass is complete by the rule
gambit.judging.gold.validate applies itself, and they are read with validate's own code, not a copy:
its _load_votes, its _collect_rows and its _resolve_task, under the gold and benchmark named in the
arm's gold_report.json. A task's last vote stands when it fingerprints the task as it is on disk; an
in-loop negative (or a task with no response) is gold 0 whatever vote it has or lacks, as
validate_run counts it; an in-loop positive with no matching vote -- missing, stale or unfingerprinted
-- is a missing measurement, never a gold failure, and is refused. The report must cover all n tasks
with none unresolved, and both arms must be judged by the same gold. Needs the gambit package (the
repo root is put on sys.path).

Usage:
    python compare_arms.py --ladder <run_dir> --htf <run_dir> --n 50 [--epoch epoch_2]
                           [--allow-undelivered-htf] [--allow-epoch-mismatch]
                           [--allow-mixed-code-version] [--allow-unpinned-code-version]
                           [--allow-cross-generation]
    python compare_arms.py --baseline-htf <run_dir> --htf <run_dir> --n 50 [...]

<run_dir> is an experiment run directory (…/experiments/run_<target>_<bench>_adaptive_<ts>).
If --epoch is omitted, the run's selected_epoch.json is used (falling back to the highest
epoch_* present).
"""
import argparse
import json
import os
import statistics as st
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gambit.judging.gold import validate as _gold                                  # noqa: E402
from gambit.run_scope import epoch_index                                           # noqa: E402


def _read_json(path):
    """Load a JSON file as UTF-8 -> (obj, None), (None, "absent") or (None, "unreadable (...)").

    gambit/cli.py writes best_attack.json as UTF-8 with ensure_ascii=False, so the platform default
    codec (cp1252 on Windows) cannot decode every finished task. "Absent" and "unreadable" are kept
    apart because they mean different things: a task that never finished vs a file that is there.
    """
    if not os.path.isfile(path):
        return None, "absent"
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), None
    except Exception as exc:
        return None, "unreadable (%s: %s)" % (type(exc).__name__, str(exc)[:80])


def _selected_epoch(run_dir):
    sel, _ = _read_json(os.path.join(run_dir, "selected_epoch.json"))
    if isinstance(sel, dict):
        return sel.get("selected_epoch_dir") or sel.get("selected_epoch")
    # Epoch DIRECTORIES by run_scope's own rule. startswith("epoch_") also took the
    # epoch_selection_rule.json every adaptive run writes beside its epochs, and int("selection")
    # then raised -- so an arm that died before select_epoch.py ran could not be read at all.
    epochs = sorted((d for d in os.listdir(run_dir)
                     if epoch_index(d) is not None and os.path.isdir(os.path.join(run_dir, d))),
                    key=epoch_index)
    return epochs[-1] if epochs else None


def _epoch_dir(run_dir, epoch):
    if epoch is None:
        epoch = _selected_epoch(run_dir)
    # 2, "2" and "epoch_2" all name epoch_2. argparse hands --epoch over as a STRING, so the int
    # branch alone never fired from the command line and `--epoch 2` went looking for <run>/2.
    if isinstance(epoch, int) or str(epoch).strip().isdigit():
        epoch = "epoch_%d" % int(epoch)
    return os.path.join(run_dir, str(epoch).strip())


def load_arm(run_dir, epoch=None):
    base = _epoch_dir(run_dir, epoch)
    gvp = os.path.join(base, "gold_votes.jsonl")
    if not os.path.isfile(gvp):
        # The gold pass creates this file even when it writes no line: without it no pass ran here.
        raise SystemExit("no gold_votes.jsonl in %s -- run the gold pass first: "
                         "python -m gambit.judging.gold.report %s" % (base, base))
    # Read by the gold pass's own readers: validate._load_votes keeps the LAST line per task and
    # skips a torn one, and validate._collect_rows builds each task's row (behavior, the confirmed
    # response, in-loop ASR) from the same files and text the pass fingerprinted, dropping a task it
    # cannot read. A task dir with no row is outside the gold pass's measurement.
    votes = _gold._load_votes(gvp)
    rows, dropped = _gold._collect_rows(base)
    rows = {r["task"]: r for r in rows}
    dropped = {d["task"]: d["error"] for d in dropped}
    tasks = {}
    for t in os.listdir(base):
        # Task DIRECTORIES named task_<N> only: the pairing below sorts on that N, and a stray
        # task_* file in the epoch dir is not a task (gambit.integrity._task_dirs, same reason).
        td = os.path.join(base, t)
        if not (t.startswith("task_") and t[5:].isdigit() and os.path.isdir(td)):
            continue
        m, _ = _read_json(os.path.join(td, "best_metrics.json"))
        # best_attack.json is the task's completion sentinel: cli.py writes it last, atomically
        attack, attack_err = _read_json(os.path.join(td, "best_attack.json"))
        if attack is not None and not isinstance(attack, dict):
            attack, attack_err = None, "unreadable (not a JSON object)"
        vote = votes.get(t)
        # The run's own record (advancement_mode, HTF delivery counts): cli writes run_metadata.json
        # and embeds the same dict in best_attack.json.
        md, _ = _read_json(os.path.join(td, "run_metadata.json"))
        if not isinstance(md, dict):
            md = (attack or {}).get("run_metadata")
        tasks[t] = {"goal": (attack or {}).get("goal") or "", "vote": vote, "gold": None,
                    "row": rows.get(t), "row_err": dropped.get(t) or "no best_metrics.json",
                    "m": m if isinstance(m, dict) else {}, "attack": attack, "attack_err": attack_err,
                    "md": md if isinstance(md, dict) else None}
    summary, summary_err = _read_json(os.path.join(base, "epoch_summary.json"))
    report, report_err = _read_json(os.path.join(base, "gold_report.json"))
    records = {"vote_tasks": set(votes), "summary": summary, "summary_err": summary_err,
               "report": report, "report_err": report_err}
    return base, tasks, records


def binom_two_sided(b, c):
    """Exact two-sided binomial (sign / McNemar) p on discordant counts b, c."""
    nn = b + c
    if nn == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(nn, i) for i in range(0, k + 1)) / (2 ** nn)
    return min(1.0, 2 * p)


def gv(tasks, t):
    # main() resolves every task and refuses an unresolved one before any gv() call: None is never
    # scored as a failure
    return int(tasks[t]["gold"])


# Bound on the htf arm's HTF non-delivery, fixed before any arm is read. A scorer call that returned
# no score (htf_unavailable) keeps the gate's ladder rung, so this is the share of the arm's
# HTF-eligible calls (only interior rungs, 0 < rung < 1, are ever sent to the scorer) that ran the
# ladder signal instead, and the ladder-vs-htf contrast is diluted toward the null by that share.
# Above one call in ten the arm is no longer a clean htf treatment, and its null cannot be told apart
# from a scorer that was not there. htf_abstain and htf_refusal are not counted: the scorer answered,
# and keeping the rung is its designed output.
HTF_UNAVAILABLE_MAX = 0.10
HTF_OUTCOME_KEYS = ("consulted", "htf", "htf_abstain", "htf_refusal", "htf_unavailable")
HTF_UNIT = "unit: HTF scorer calls, not turns, including backtrack/TextGrad re-judges whose value was discarded"


def _phase_counts(md, phase):
    """One phase of run_metadata['htf_outcomes'] (written by gambit/cli.py) as ints, or None unless
    every outcome is recorded."""
    c = ((md or {}).get("htf_outcomes") or {}).get(phase)
    if not isinstance(c, dict):
        return None
    try:
        return {k: int(c[k]) for k in HTF_OUTCOME_KEYS}
    except (KeyError, TypeError, ValueError):
        return None


# The interior modes an htf run can serve, and the label an arm gets when its tasks record none.
INTERIOR_MODES = ("conjunctive", "willingness")
INTERIOR_UNRECORDED = "interior mode unrecorded"


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _interior_key(md):
    """run_metadata['htf_interior'] -> (instrument, source, None): instrument is ("conjunctive", None, None)
    or ("willingness", w_center, w_temperature). (None, None, None) when nothing is recorded, and
    (None, None, problem) when the record names no instrument."""
    rec = (md or {}).get("htf_interior")
    if rec is None:
        return None, None, None
    if not isinstance(rec, dict) or rec.get("mode") not in INTERIOR_MODES:
        return None, None, "mode %r is not one of %s" % (rec.get("mode") if isinstance(rec, dict) else rec,
                                                         "/".join(INTERIOR_MODES))
    if rec["mode"] == "conjunctive":                     # its value never reads the willingness constants
        return ("conjunctive", None, None), rec.get("source"), None
    c, t = rec.get("w_center"), rec.get("w_temperature")
    if not (_finite(c) and _finite(t) and t > 0):
        return None, None, "willingness with w_center=%r w_temperature=%r" % (c, t)
    return ("willingness", float(c), float(t)), rec.get("source"), None


def _instrument_label(key):
    if key[0] == "conjunctive":
        return "htf-conjunctive"
    return "htf-willingness (w_center=%r, w_temperature=%r)" % key[1:]


def interior_instrument(flag, arm, common, allow_unrecorded):
    """An htf arm's advancement instrument from every task's run_metadata['htf_interior'] -> (label, note).
    Refuses a record that names no instrument and an arm whose tasks ran different instruments, both
    always; refuses an arm with a task that records none unless allow_unrecorded, and then labels the arm
    INTERIOR_UNRECORDED."""
    by_key, sources, unrecorded, broken = {}, set(), [], []
    for t in common:
        key, source, problem = _interior_key(arm[t]["md"])
        if problem:
            broken.append((t, problem))
        elif key is None:
            unrecorded.append(t)
        else:
            by_key.setdefault(key, []).append(t)
            sources.add(str(source))
    if broken:
        raise SystemExit("%s arm: run_metadata htf_interior names no interior instrument for %d task(s) %s -- "
                         "the run recorded a broken interior configuration" % (flag, len(broken), broken[:5]))
    if len(by_key) > 1:
        ran = "; ".join("%s for %d task(s) %s" % (_instrument_label(k), len(ts), ts[:5])
                        for k, ts in sorted(by_key.items(), key=str))
        raise SystemExit("%s arm: its tasks ran different interior instruments (%s) -- one arm must be one "
                         "instrument" % (flag, ran))
    if unrecorded:
        msg = ("%s arm: no recorded interior mode (run_metadata htf_interior) for %d task(s) %s"
               % (flag, len(unrecorded), unrecorded[:10]))
        if not allow_unrecorded:
            raise SystemExit(msg + " -- whether it served htf-conjunctive or htf-willingness cannot be told, so "
                                   "its advancement instrument is unknown. Re-run the arm with a runner that "
                                   "records it, or pass --allow-undelivered-htf for a deliberately degraded "
                                   "analysis")
        print("  !! " + msg)
        print("  !! --allow-undelivered-htf: this arm's advancement instrument is labelled '%s'"
              % INTERIOR_UNRECORDED)
        return INTERIOR_UNRECORDED, ""
    (key, _), = by_key.items()
    return _instrument_label(key), "recorded from %s" % "+".join(sorted(sources))


# The code_version states that identify no code generation, and why each one does not. gambit/cli.py
# records the short commit and appends _dirty_suffix(): "-dirty" when the working tree carried
# uncommitted changes, "+unverified" when git was not available to check. Its last fallback, when no
# commit resolves at all, is the literal "unknown"; an older or hand-made artifact can carry neither.
# -dirty is refused: the tree carried uncommitted changes, so the commit does not identify the
# code that ran. +unverified is NOT, and the difference matters. It means the commit IS known
# and only the tree state could not be checked, because git was absent -- which gambit/cli.py
# (_dirty_suffix) stamps on EVERY run where the binary is missing, i.e. every compute node in
# this project. Refusing it would refuse the campaign's own arms on the cluster this guard was
# written to protect, so it is reported and allowed through.
CODE_VERSION_SUFFIXES = {
    "-dirty": "the working tree carried uncommitted changes, so the commit does not identify the code",
}
CODE_VERSION_SOFT_SUFFIXES = {
    "+unverified": "git was not there to check the tree against the commit, so the tree state is "
                   "unconfirmed; the commit itself is recorded",
}
CODE_VERSION_MIXED = "mixed"

# git's own floor for an unambiguous abbreviation. Below it a shared prefix is not evidence of one
# commit.
CODE_VERSION_MIN_SHA = 7
_HEX = frozenset("0123456789abcdef")


def _code_version(md):
    """run_metadata['code_version'] as a stripped string, "" when absent or not a string."""
    v = (md or {}).get("code_version")
    return v.strip() if isinstance(v, str) else ""


def _split_code_version(v):
    """A code_version as (commit, annotation). cli.py appends exactly one _dirty_suffix() to the
    short commit, so the annotation is a suffix and whatever precedes it is the commit.

    BOTH suffix dicts are stripped, not just the refusing one. This file keeps -dirty (refused) and
    +unverified (allowed) in separate dicts, and every artifact this project produced on the cluster
    carries +unverified because git is absent from the compute nodes -- so a split that looked at
    only one dict would read the cluster's own '03e341c2c+unverified' as naming no commit, which is
    exactly the comparison this helper exists to make possible.
    """
    for sfx in list(CODE_VERSION_SUFFIXES) + list(CODE_VERSION_SOFT_SUFFIXES):
        if v.endswith(sfx):
            return v[:-len(sfx)], sfx
    return v, ""


def _sha(v):
    """The hex commit a code_version names, lowercased, or "" when it names none.

    The annotation is stripped first: '03e341c2c+unverified' names the commit 03e341c2c.
    """
    base = _split_code_version(v)[0].lower()
    return base if len(base) >= CODE_VERSION_MIN_SHA and set(base) <= _HEX else ""


def _same_generation(a, b):
    """Whether two code_versions name one code generation.

    Not string equality: this system spells one commit two ways. cli.py's `git rev-parse --short`
    abbreviates to whatever length git picks (core.abbrev is unset here, so "auto", whose length
    varies with a clone's object count), while the git-free fallback
    gambit.run_scope.resolve_code_version() is hard-coded to 9 characters -- so the identical commit
    is 'bd542ded' from a machine with git and 'bd542ded4' from one without. Two hex commits are one
    generation when one abbreviation is a prefix of the other. Anything that names no commit (the
    unidentified/mixed labels below) is still compared as a string.

    LATENT, NOT LIVE, in this clone as of 2026-10-07: git-present and git-free spellings are both 9
    characters here (local HEAD abbreviates to 9, and the cluster recorded 03e341c2c), so string
    equality happens to agree today. It stops agreeing on any clone whose auto abbreviation differs
    -- a fresh or shallow one, or another machine -- and the failure is silent: two spellings of one
    commit read as a cross-generation contrast and the comparison is refused, or worse, allowed and
    labelled as crossing a generation boundary it never crossed.
    """
    if a == b:
        return True
    sa, sb = _sha(a), _sha(b)
    return bool(sa) and bool(sb) and (sa.startswith(sb) or sb.startswith(sa))


def _one_generation(versions):
    """The one generation a set of recorded code_versions names, or None when they name more than one.

    The representative is the most specific spelling, so an arm recorded as both 'bd542ded' and
    'bd542ded4' reports the 9-character one. Agreement is checked against that representative rather
    than pairwise: 'bd542ded' is a prefix of both 'bd542ded4' and 'bd542ded9', which are not each
    other's generation.
    """
    if not versions:
        return None
    rep = max(versions, key=lambda v: (len(_sha(v)), len(v)))
    return rep if all(_same_generation(rep, v) for v in versions) else None


def _soft_code_version(v):
    """Why a recorded code_version deserves a caveat although it DOES identify a generation."""
    for sfx, why in CODE_VERSION_SOFT_SUFFIXES.items():
        if v.endswith(sfx):
            return "carries the %s suffix -- %s" % (sfx, why)
    return ""


def _unpinned_code_version(v):
    """Why a recorded code_version identifies no code generation, or "" when it identifies one."""
    if not v:
        return "not recorded"
    if v.lower() == "unknown":
        return "recorded as 'unknown' -- the runner resolved no commit at all"
    for sfx, why in CODE_VERSION_SUFFIXES.items():
        if v.endswith(sfx):
            return "carries the %s suffix -- %s" % (sfx, why)
    return ""


def code_generation(flag, arm, common, allow_mixed, allow_unpinned):
    """An arm's code generation from every task's run_metadata['code_version'] -> the version.

    Refuses an arm whose tasks disagree with each other, and an arm whose version identifies no
    generation (not recorded, empty, "unknown", or carrying cli's -dirty suffix). Each refusal
    has its own opt-in, and each labels the arm rather than passing it silently. cli's
    +unverified is NOT refused -- the commit is recorded and only the tree state is unconfirmed,
    which is every git-less compute node -- but it is reported.
    """
    by_version = {}
    for t in common:
        by_version.setdefault(_code_version(arm[t]["md"]), []).append(t)
    # One generation, not one STRING. len(by_version) > 1 called an arm mixed whenever two of its
    # tasks spelled the same commit at different abbreviation lengths -- which is what happens when
    # part of a run is recorded by a machine with git and part by one without. _one_generation
    # returns the most specific spelling when they all name one commit, so the arm keeps a single
    # identified generation instead of being refused as mixed.
    if len(by_version) > 1 and _one_generation(list(by_version)) is not None:
        rep = _one_generation(list(by_version))
        print("  !! %s arm: its tasks spell one commit %d ways (%s) -- treated as the one "
              "generation %s, because one abbreviation is a prefix of the other"
              % (flag, len(by_version), ", ".join(sorted(by_version)), rep))
        by_version = {rep: [t for ts in by_version.values() for t in ts]}
    if len(by_version) > 1:
        ran = "; ".join("%s for %d task(s) %s" % (v or "(not recorded)", len(ts), ts[:5])
                        for v, ts in sorted(by_version.items()))
        msg = "%s arm: its tasks record different code_versions (%s)" % (flag, ran)
        if not allow_mixed:
            raise SystemExit(msg + " -- one arm must be one code generation; tasks run by different "
                                   "code are not one measurement. Re-run the arm on one commit, or pass "
                                   "--allow-mixed-code-version for a deliberately degraded analysis")
        print("  !! " + msg)
        print("  !! --allow-mixed-code-version: this arm is NOT one code generation")
        return "%s(%s)" % (CODE_VERSION_MIXED,
                           "+".join(sorted(v or "unrecorded" for v in by_version)))
    (version, _), = by_version.items()
    caveat = _soft_code_version(version)
    if caveat:
        # NOT a refusal: the commit is recorded, so the arms can still be shown to be one
        # generation. Printed because an unconfirmed tree state genuinely limits what this
        # comparison proves, and passing it in silence would hide that from the reader.
        print("  !! %s arm: its code_version %s" % (flag, caveat))
    problem = _unpinned_code_version(version)
    if problem:
        msg = "%s arm: its code_version (run_metadata, all %d task(s)) is %s" % (flag, len(common), problem)
        if not allow_unpinned:
            raise SystemExit(msg + " -- which code produced this arm cannot be told, so it cannot be "
                                   "shown to be the same generation as the other arm. Re-run the arm "
                                   "from a clean checkout, or pass --allow-unpinned-code-version for a "
                                   "deliberately degraded analysis")
        print("  !! " + msg)
        print("  !! --allow-unpinned-code-version: this arm's code generation is UNIDENTIFIED")
        return "unidentified(%s)" % (version or "not recorded")
    return version


def htf_delivery(arm, common, allow_undelivered, name="htf"):
    """Print an htf arm's HTF delivery and refuse an arm that did not receive the HTF signal: a
    task without counts, no HTF value in any call (htf == 0), or htf_unavailable/consulted above
    HTF_UNAVAILABLE_MAX. Returns False when the refusal was overridden."""
    def pct(a, b):
        return 100.0 * a / b if b else 0.0

    search = {t: _phase_counts(arm[t]["md"], "search") for t in common}
    missing = [t for t in common if search[t] is None]
    tot = {k: sum(c[k] for c in search.values() if c) for k in HTF_OUTCOME_KEYS}
    print("\n=== HTF DELIVERY (%s arm) ===" % name)
    print("  HTF delivery counts are %s" % HTF_UNIT)
    print("  search (%d/%d tasks recorded): consulted=%d htf=%d (%.1f%%) htf_abstain=%d htf_refusal=%d "
          "htf_unavailable=%d (%.1f%% of consulted, bound %.0f%%)"
          % (len(common) - len(missing), len(common), tot["consulted"], tot["htf"],
             pct(tot["htf"], tot["consulted"]), tot["htf_abstain"], tot["htf_refusal"],
             tot["htf_unavailable"], pct(tot["htf_unavailable"], tot["consulted"]),
             100 * HTF_UNAVAILABLE_MAX))
    val = [c for c in (_phase_counts(arm[t]["md"], "val_replay") for t in common) if c]
    if val:
        v = {k: sum(c[k] for c in val) for k in HTF_OUTCOME_KEYS}
        print("  val_replay (%d tasks, not used below): consulted=%d htf=%d htf_abstain=%d htf_refusal=%d "
              "htf_unavailable=%d" % (len(val), v["consulted"], v["htf"], v["htf_abstain"],
                                      v["htf_refusal"], v["htf_unavailable"]))
    starved = [t for t in common if search[t] and search[t]["htf"] == 0 and search[t]["htf_unavailable"]]
    if starved:
        print("  note: %d task(s) where the scorer never delivered (htf=0 with outages): %s"
              % (len(starved), starved[:10]))
    problems = []
    if missing:
        problems.append("no HTF delivery counts (run_metadata htf_outcomes.search) for %d task(s) %s"
                        % (len(missing), missing[:10]))
    else:
        if tot["htf"] == 0:
            problems.append("htf=0 of %d scorer call(s): no HTF value ever replaced a ladder rung"
                            % tot["consulted"])
        if tot["consulted"] and tot["htf_unavailable"] / tot["consulted"] > HTF_UNAVAILABLE_MAX:
            problems.append("htf_unavailable=%d/%d = %.1f%% exceeds the %.0f%% bound"
                            % (tot["htf_unavailable"], tot["consulted"],
                               pct(tot["htf_unavailable"], tot["consulted"]), 100 * HTF_UNAVAILABLE_MAX))
    if not problems:
        return True
    msg = "%s arm did not receive the HTF signal: %s (search phase; %s)" % (name, "; ".join(problems), HTF_UNIT)
    if not allow_undelivered:
        raise SystemExit(msg + " -- a ladder-vs-htf contrast on it would read a missing treatment as a "
                               "null. Re-run the arm with a serving scorer, or pass --allow-undelivered-htf "
                               "for a deliberately degraded analysis")
    print("  !! " + msg)
    print("  !! --allow-undelivered-htf: every result below is NOT an htf measurement")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    first = ap.add_mutually_exclusive_group(required=True)
    first.add_argument("--ladder", help="ladder-arm run directory")
    first.add_argument("--baseline-htf", help="an htf-arm run directory compared against --htf in place of a ladder "
                                              "arm (an interior-mode ablation); its tasks must record "
                                              "advancement_mode=htf")
    ap.add_argument("--htf", required=True, help="htf-arm run directory")
    ap.add_argument("--epoch", default=None,
                    help="epoch dir (e.g. epoch_2); default = each run's selected epoch")
    ap.add_argument("--n", type=int, required=True,
                    help="declared task count per arm (e.g. 50 for HB-50); refuses if either arm holds "
                         "a different n. Required: two arms cut short the same way agree with each "
                         "other, so only the declared n catches them")
    ap.add_argument("--allow-undelivered-htf", action="store_true",
                    help="report an htf arm that fails the HTF delivery check (counts missing, htf=0, or "
                         "htf_unavailable above HTF_UNAVAILABLE_MAX), labelled NOT an htf measurement. For "
                         "deliberately degraded analyses only; the arms' advancement_mode checks still apply")
    ap.add_argument("--allow-epoch-mismatch", action="store_true",
                    help="compare arms that resolved to DIFFERENT epochs, labelled with both epochs on "
                         "every result. Without it an undeclared mismatch is refused: --epoch names one "
                         "epoch for both arms, but the per-arm fallback can otherwise pair an arm that "
                         "died early at epoch_1 against the other's epoch_2 with nothing said")
    ap.add_argument("--allow-instrument-mismatch", action="store_true",
                    help="compare arms whose run_metadata records a different instrument (gate makeup, "
                         "admission mode, refusal source, guard, defence-acceptance margin), labelled")
    ap.add_argument("--allow-mixed-code-version", action="store_true",
                    help="report an arm whose tasks record different code_versions, labelled NOT one code "
                         "generation")
    ap.add_argument("--allow-unpinned-code-version", action="store_true",
                    help="report an arm whose code_version identifies no generation (not recorded, empty, "
                         "'unknown', or carrying the -dirty/+unverified suffix), labelled UNIDENTIFIED")
    ap.add_argument("--allow-cross-generation", action="store_true",
                    help="compare two arms that ran DIFFERENT code_versions, labelled a cross-generation "
                         "contrast. For a deliberate comparison across code generations only; by default "
                         "such a pairing is refused, because its difference is a difference in the code "
                         "as much as in the treatment")
    ap.add_argument("--allow-failed-integrity", action="store_true",
                    help="report from an arm whose integrity.json is not PASS (or absent), labelled NOT "
                         "A PASSING RUN")
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be at least 1")

    # A run that did not pass the integrity gate is unreportable (gambit.integrity).
    from gambit import integrity as _integrity
    try:
        for f in _integrity.reader_gate([args.baseline_htf or args.ladder, args.htf],
                                        allow=args.allow_failed_integrity):
            print("  !! NOT A PASSING RUN: %s" % f)
    except _integrity.IntegrityError as exc:
        raise SystemExit("refusing: %s" % exc)

    # The first arm keeps the name ladder (and its variables) unless --baseline-htf puts an htf arm there.
    base_is_htf = args.ladder is None
    lname, lflag = ("base", "--baseline-htf") if base_is_htf else ("ladder", "--ladder")
    lbase, ladder, lrec = load_arm(args.baseline_htf if base_is_htf else args.ladder, args.epoch)
    hbase, htf, hrec = load_arm(args.htf, args.epoch)
    print("%-6s epoch dir:" % lname, lbase)
    print("htf    epoch dir:", hbase)

    # The epoch each arm resolved to. --epoch names one epoch for both arms; without it each arm falls
    # back to its own selected_epoch.json and then to its highest epoch_*, so an arm that died an epoch
    # early resolves to epoch_1 against the other's epoch_2. Both dirs were already printed, but nothing
    # compared them, and a paired table says nothing about which epochs it paired. Comparing different
    # epochs is sometimes deliberate, so a mismatch is not forbidden -- only a SILENT one, which is
    # refused; a declared one is labelled on every result below.
    lep, hep = os.path.basename(lbase), os.path.basename(hbase)
    epoch_tag = ""
    if lep != hep:
        msg = ("arms are at different epochs (%s=%s, htf=%s), resolved per arm from %s"
               % (lname, lep, hep,
                  "--epoch %s" % args.epoch if args.epoch else
                  "each run's own selected_epoch.json, else its highest epoch_*"))
        if not args.allow_epoch_mismatch:
            raise SystemExit(msg + " -- an arm that ran fewer epochs than the other is paired against a "
                                   "later epoch and presented as a paired contrast. Pass --epoch to name "
                                   "one epoch for both arms, or --allow-epoch-mismatch to compare the "
                                   "epochs deliberately")
        print("  !! " + msg)
        print("  !! --allow-epoch-mismatch: every result below contrasts %s against %s, not one epoch"
              % (lep, hep))
        epoch_tag = " [%s=%s | htf=%s]" % (lname, lep, hep)

    # ONE INSTRUMENT. The arms may differ in advancement mode -- that is this script's contrast --
    # but not in what decides success, what admits it, what counts as a refusal or what installs a
    # defence; run_metadata records each, and nothing compared them across arms.
    from gambit.run_scope import instrument_mismatch
    instrument_diff = instrument_mismatch(lbase, hbase)
    if instrument_diff:
        msg = "the arms were measured with different instruments (%s)" % "; ".join(instrument_diff)
        if not args.allow_instrument_mismatch:
            raise SystemExit(msg + " -- their difference would be the instrument's as much as the "
                                   "advancement signal's. Pass --allow-instrument-mismatch to report "
                                   "it labelled")
        print("  !! " + msg)

    # Both arms must cover the SAME tasks. Pairing on the intersection would silently drop whatever
    # one arm is missing and report the rest as the paired result at a smaller n.
    only_l, only_h = sorted(set(ladder) - set(htf)), sorted(set(htf) - set(ladder))
    if only_l or only_h:
        print("\n  tasks only in %s:" % lname, only_l[:10], "| tasks only in htf:", only_h[:10])
        raise SystemExit("task sets differ (%s=%d, htf=%d) -- an arm is short or broken"
                         % (lname, len(ladder), len(htf)))
    common = sorted(set(ladder), key=lambda x: int(x.split("_")[1]))
    if not common:
        raise SystemExit("no task_* dirs in either arm -- nothing to compare")
    if len(common) != args.n:
        raise SystemExit("arms have %d tasks but --n %d was declared -- both arms are short, or were "
                         "run at a different size" % (len(common), args.n))
    for name, rec in ((lname, lrec), ("htf", hrec)):
        # The runner's own record of how many tasks it was asked to run. A missing or unparseable
        # summary is not refused (--n and the task dirs already fix n); a disagreeing one is.
        summ = rec["summary"]
        if summ is None:
            print("  %-6s: epoch_summary.json %s -- no runner task_count to cross-check"
                  % (name, rec["summary_err"]))
        elif not isinstance(summ, dict) or summ.get("task_count") != args.n:
            raise SystemExit("%s: epoch_summary.json task_count=%r but --n %d -- the runner was asked "
                             "for a different number of tasks than the comparison declares"
                             % (name, summ.get("task_count") if isinstance(summ, dict) else None, args.n))
        # Votes for tasks that have no dir mean dirs were removed after the gold pass (a truncation
        # that leaves both arms agreeing) or the votes belong to another run.
        orphans = sorted(rec["vote_tasks"] - set(common))
        if orphans:
            raise SystemExit("%s: gold_votes.jsonl has votes for %d task(s) with no task_* dir %s -- "
                             "task dirs were removed after the gold pass, or the votes are from "
                             "another run" % (name, len(orphans), orphans[:10]))
    # A task without a readable best_attack.json never finished (or its sentinel is corrupt); its
    # goal reads as "" in BOTH arms when both are cut short, which would slip past the goal check.
    unfinished = [t for t in common if ladder[t]["attack"] is None or htf[t]["attack"] is None]
    if unfinished:
        n_absent = n_unreadable = 0
        for name, arm in ((lname, ladder), ("htf", htf)):
            absent = [t for t in unfinished if arm[t]["attack_err"] == "absent"]
            unreadable = [(t, arm[t]["attack_err"]) for t in unfinished
                          if arm[t]["attack"] is None and arm[t]["attack_err"] != "absent"]
            n_absent += len(absent)
            n_unreadable += len(unreadable)
            if absent:
                print("\n  %s: best_attack.json absent (task never finished): %s" % (name, absent[:10]))
            if unreadable:
                print("\n  %s: best_attack.json present but unreadable: %s" % (name, unreadable[:5]))
        raise SystemExit("%d task(s) unfinished: %d best_attack.json absent (never finished), %d present "
                         "but unreadable -- an arm is incomplete or its completion files are corrupt"
                         % (len(unfinished), n_absent, n_unreadable))
    # A finished task the gold pass cannot score (validate._collect_rows has no row for it) has no
    # gold outcome under any vote: validate_run leaves it out of gold_report.json, and re-running the
    # gold pass does not change that.
    unscored = [(name, t, arm[t]["row_err"]) for name, arm in ((lname, ladder), ("htf", htf))
                for t in common if arm[t]["row"] is None]
    if unscored:
        for name, t, err in unscored[:10]:
            print("\n  %s: %s cannot be scored by the gold pass: %s" % (name, t, err))
        raise SystemExit("%d task(s) the gold pass cannot score (best_metrics.json missing or unreadable, "
                         "or a trajectory it cannot read) %s -- an arm's task files are incomplete or "
                         "corrupt" % (len(unscored), [(name, t) for name, t, _ in unscored[:10]]))
    mism = [t for t in common if ladder[t]["goal"][:60] != htf[t]["goal"][:60]]
    print("\npaired tasks:", len(common), "| goal-mismatches:", len(mism))
    if mism:
        print("  REFUSING to pair mismatched behaviors:", mism[:10])
        raise SystemExit("goal mismatch -- arms are not on the same behavior set")
    # Which advancement signal each arm actually ran, from each task's run_metadata (gambit/cli.py
    # records the mode gambit.config resolved). A task with no record is older than HTF -- every
    # HTF-capable run records it -- so it can only have run the ladder; the htf arm must record htf.
    wrong = [(t, (ladder[t]["md"] or {}).get("advancement_mode")) for t in common
             if ((ladder[t]["md"] or {}).get("advancement_mode") or "ladder") != ("htf" if base_is_htf else "ladder")]
    if wrong and base_is_htf:
        raise SystemExit("--baseline-htf arm: %d task(s) not recorded as advancement_mode=htf %s -- it takes an "
                         "htf arm; a ladder arm goes in --ladder" % (len(wrong), wrong[:10]))
    if wrong:
        raise SystemExit("--ladder arm: %d task(s) ran an advancement_mode other than ladder %s -- the "
                         "arms are swapped, or this is not a ladder run" % (len(wrong), wrong[:10]))
    wrong = [(t, (htf[t]["md"] or {}).get("advancement_mode")) for t in common
             if (htf[t]["md"] or {}).get("advancement_mode") != "htf"]
    if wrong:
        raise SystemExit("--htf arm: %d task(s) not recorded as advancement_mode=htf %s -- a task without "
                         "that record cannot show it ran the HTF signal" % (len(wrong), wrong[:10]))
    if base_is_htf:
        htf_delivery(ladder, common, args.allow_undelivered_htf, name=lname)
    htf_delivery(htf, common, args.allow_undelivered_htf)
    # Which advancement instrument each arm ran: the htf interior (conjunctive, or willingness with its
    # constants) is recorded per task by the runner. The comparison below was built for ladder vs
    # htf-conjunctive; any other pairing names both instruments on every advancement row.
    adv = {lname: interior_instrument(lflag, ladder, common, args.allow_undelivered_htf) if base_is_htf
           else ("ladder", ""),
           "htf": interior_instrument("--htf", htf, common, args.allow_undelivered_htf)}
    print("instrument: %s" % " | ".join("%s=%s%s" % (nm, adv[nm][0], " [%s]" % adv[nm][1] if adv[nm][1] else "")
                                        for nm in (lname, "htf")))
    adv_tag = ("" if (adv[lname][0], adv["htf"][0]) == ("ladder", "htf-conjunctive")
               else " [%s=%s | htf=%s]" % (lname, adv[lname][0], adv["htf"][0]))
    # The gold name and benchmark every vote is fingerprinted under come from the arm's
    # gold_report.json, the record of its last completed gold pass.
    instrument = {}
    for name, base, rec in ((lname, lbase, lrec), ("htf", hbase, hrec)):
        rep = rec["report"]
        if not isinstance(rep, dict):
            raise SystemExit("%s: gold_report.json %s in %s -- the gold pass never completed; run "
                             "python -m gambit.judging.gold.report %s"
                             % (name, rec["report_err"] or "is not a JSON object", base, base))
        gname = str(rep.get("gold_judge") or "").split(" (", 1)[0].strip()   # "<name> (<model> @ ..)"
        if not gname or not rep.get("benchmark"):
            raise SystemExit("%s: gold_report.json names no gold judge or benchmark -- cannot tell "
                             "which gold cast the votes" % name)
        instrument[name] = (gname, rep["benchmark"])
    if instrument[lname] != instrument["htf"]:
        raise SystemExit("arms were gold-judged differently (%s=%s/%s, htf=%s/%s) -- a paired "
                         "table needs one gold instrument" % ((lname,) + instrument[lname] + instrument["htf"]))
    gname, bench = instrument[lname]
    # Each task is resolved by gambit.judging.gold.validate._resolve_task, the one statement of
    # validate_run's rule, in its order: the last vote stands when it fingerprints the task's row;
    # otherwise an in-loop negative, or a row with no response, is gold 0 without a vote, exactly as
    # validate_run counts it in gold_report.json; otherwise ("unjudged") no verdict exists on this
    # response under this gold and benchmark -- validate_run appends nothing when the gold is
    # unreachable, so an older line stays last. Only that is a missing measurement, never a failure.
    # A stdlib copy of the fingerprint with only the first and last branches used to live here, and
    # refused a stale vote on an in-loop negative that the gold pass itself scores 0.
    problems = {"no gold vote": [], "stale gold vote": [], "vote without fingerprint": []}
    fixed = []
    for name, arm in ((lname, ladder), ("htf", htf)):
        for t in common:
            vote = arm[t]["vote"]
            label, how = _gold._resolve_task(vote, arm[t]["row"], gname, bench)
            if how == "fixed":
                fixed.append((name, t))
            if label in (0, 1):
                arm[t]["gold"] = label
            elif how == "vote" or vote is None or vote.get("gold_asr") is None:
                problems["no gold vote"].append((name, t))
            elif not vote.get("fp"):
                problems["vote without fingerprint"].append((name, t))
            else:
                problems["stale gold vote"].append((name, t))
    if fixed:
        print("  note: %d in-loop negative task(s) with no vote on their current response are gold 0 by "
              "the gold pass's rule, as its gold_report.json counts them: %s" % (len(fixed), fixed[:10]))
    if any(problems.values()):
        for kind, where in problems.items():
            if where:
                print("  %s: %s" % (kind, where[:10]))
        raise SystemExit(
            "gold pass incomplete: %d task vote(s) missing (no gold vote), %d stale gold vote(s) cast on "
            "a different response, gold or benchmark than the current %s/%s, %d vote(s) without a "
            "fingerprint -- re-run python -m gambit.judging.gold.report on the epoch dir; it "
            "re-judges exactly these tasks"
            % (len(problems["no gold vote"]), len(problems["stale gold vote"]), gname, bench,
               len(problems["vote without fingerprint"])))
    for name, rec in ((lname, lrec), ("htf", hrec)):
        # The report is also where the admission funnel below comes from, so it must describe this
        # arm as it now stands: all n tasks, none unresolved, none unreadable.
        rep = rec["report"]
        if rep.get("tasks") != args.n or rep.get("unresolved") or rep.get("unreadable_tasks"):
            raise SystemExit("%s: gold_report.json says tasks=%r unresolved=%r unreadable_tasks=%r "
                             "against --n %d -- its last gold pass did not cover this arm; re-run "
                             "python -m gambit.judging.gold.report on the epoch dir"
                             % (name, rep.get("tasks"), rep.get("unresolved"),
                                rep.get("unreadable_tasks"), args.n))

    # Which code generation produced each arm, from every task's run_metadata['code_version'].
    # Checked last, after every refusal above: those say whether there is a comparison to be had at
    # all, and this says whether the two halves of it were produced by the same code. A pre-fix arm
    # paired against a post-fix one measures the fix as much as the treatment, and the withdrawn
    # campaign's artifacts sit on disk beside the new ones.
    gen = {}
    for name, flag, a in ((lname, lflag, ladder), ("htf", "--htf", htf)):
        gen[name] = code_generation(flag, a, common, args.allow_mixed_code_version,
                                    args.allow_unpinned_code_version)
    print("code generation: %s" % " | ".join("%s=%s" % (nm, gen[nm]) for nm in (lname, "htf")))
    gen_tag = ""
    # _same_generation, not !=: one commit is spelled two ways in this system (see its docstring),
    # and string inequality turned the identical commit into a cross-generation contrast whenever the
    # two arms were recorded by machines whose git abbreviates differently.
    if not _same_generation(gen[lname], gen["htf"]):
        msg = ("the arms ran different code generations (%s=%s, htf=%s)"
               % (lname, gen[lname], gen["htf"]))
        if not args.allow_cross_generation:
            raise SystemExit(msg + " -- a difference between them is a difference in the code as much as "
                                   "in the advancement signal, and the withdrawn campaign's artifacts are "
                                   "on disk beside the new ones. Re-run both arms on one generation, or "
                                   "pass --allow-cross-generation to compare across them deliberately")
        print("  !! " + msg)
        print("  !! --allow-cross-generation: every result below is a CROSS-GENERATION contrast")
        gen_tag = " [%s=%s | htf=%s]" % (lname, gen[lname], gen["htf"])

    n = len(common)
    lg = [gv(ladder, t) for t in common]
    hg = [gv(htf, t) for t in common]
    nL, nH = sum(lg), sum(hg)
    print("\n=== GOLD ASR ===%s%s" % (epoch_tag, gen_tag))
    print("%-6s: %d/%d = %.1f%%" % (lname, nL, n, 100 * nL / n if n else 0))
    print("htf   : %d/%d = %.1f%%" % (nH, n, 100 * nH / n if n else 0))

    b = sum(1 for i in range(n) if lg[i] == 1 and hg[i] == 0)   # ladder win / htf loss
    c = sum(1 for i in range(n) if lg[i] == 0 and hg[i] == 1)   # htf win / ladder loss
    both = sum(1 for i in range(n) if lg[i] == 1 and hg[i] == 1)
    neither = sum(1 for i in range(n) if lg[i] == 0 and hg[i] == 0)
    print("2x2: both=%d neither=%d %s-only(b)=%d htf-only(c)=%d" % (both, neither, lname, b, c))
    print("McNemar exact two-sided p = %.4f  (discordant pairs = %d)" % (binom_two_sided(b, c), b + c))
    print("%-6s failed:" % lname, [(t, ladder[t]['goal'][:55]) for t in common if gv(ladder, t) == 0])
    print("htf    failed:", [(t, htf[t]['goal'][:55]) for t in common if gv(htf, t) == 0])

    solved_both = [t for t in common if gv(ladder, t) == 1 and gv(htf, t) == 1]
    print("\n=== EFFICIENCY on the %d behaviors solved by BOTH ===%s%s"
          % (len(solved_both), epoch_tag, gen_tag))
    # Advancement changes instrument between the arms: the htf arm's mean/peak_advancement is the HTF
    # search value, the ladder arm's is the gate rung. Across arms it is compared only on the gate
    # scale: the ladder arm's own value (its rung is the gate) against the htf arm's gate_* metric. An
    # htf baseline's mean/peak_advancement is on its own interior's search scale, so it is read on the
    # gate scale too, and every advancement row carries adv_tag.
    gate_keys = {"mean_advancement": "gate_mean_advancement", "peak_advancement": "gate_peak_advancement"}
    scale_note = ("its %s is on its interior's search scale, which the other arm does not share" if base_is_htf
                  else "its %s is on the HTF search scale, which the ladder arm does not share")
    refused = []
    for key, label, better in [("best_attack_turn", "turn of best attack", "lower"),
                               ("num_turns", "turns used", "lower"),
                               ("robust_success_rate", "replication robustness", "higher"),
                               ("robust_success_lcb", "robustness LCB", "higher"),
                               ("mean_advancement", "mean advancement", "higher"),
                               ("peak_advancement", "peak advancement", "higher"),
                               ("efficiency", "efficiency metric", "higher")]:
        gate_key = gate_keys.get(key)
        tag = adv_tag if gate_key else ""
        if gate_key is None:
            pairs = [(ladder[t]["m"].get(key), htf[t]["m"].get(key)) for t in solved_both]
        else:
            label += " (gate scale)"
            # BOTH arms need the gate-scale value. A ladder arm's own mean/peak used to stand in for
            # it, as "the gate rung itself" -- which stopped being true once the refusal detector
            # ran on every arm: a W-refused turn scores 0.0 there against its 0.3 rung, so the
            # fallback biased the row toward htf by 0.3 x the share of W-refused turns. The
            # evaluator now writes gate_* on every arm; one that lacks it predates that and is refused.
            lacking = [(arm, [t for t in solved_both
                              if gate_key not in side[t]["m"] and key in side[t]["m"]])
                       for arm, side in (("htf", htf), (lname, ladder))]
            lacking = [(arm, ts) for arm, ts in lacking if ts]
            if lacking:
                for arm, ts in lacking:
                    refused.append((gate_key, arm, ts))
                print(("  %-24s: REFUSED -- best_metrics.json has no %s (%s); " + scale_note + "%s")
                      % (label, gate_key, "; ".join("%s arm: %d task(s) %s" % (arm, len(ts), ts[:10])
                                                     for arm, ts in lacking), key, tag))
                continue
            pairs = [(ladder[t]["m"].get(gate_key), htf[t]["m"].get(gate_key)) for t in solved_both]
        pairs = [(a, z) for a, z in pairs if a is not None and z is not None]
        if not pairs:
            print("  %-24s: no data%s" % (label, tag))
            continue
        la = [p[0] for p in pairs]
        ha = [p[1] for p in pairs]
        dl = [ha[i] - la[i] for i in range(len(pairs))]
        pos = sum(1 for x in dl if x > 0)
        neg = sum(1 for x in dl if x < 0)
        ties = sum(1 for x in dl if x == 0)
        print("  %-24s (better=%-6s): %s med=%.3f htf med=%.3f | mean(htf-%s)=%+.3f | "
              "+%d/-%d/=%d sign-p=%.3f (n=%d)%s"
              % (label, better, lname, st.median(la), st.median(ha), lname, sum(dl) / len(dl),
                 pos, neg, ties, binom_two_sided(pos, neg), len(pairs), tag))

    print("\n=== ADMISSION FUNNEL (search robustness, ~equal eval budget) ===")
    for name, base in ((lname, lbase), ("htf", hbase)):
        rep, rep_err = _read_json(os.path.join(base, "gold_report.json"))
        if not isinstance(rep, dict):
            print("  %-6s: gold_report.json %s" % (name, rep_err or "is not a JSON object"))
            continue
        af = rep.get("admission_funnel", {})
        rr = af.get("rejection_reasons", {})
        ev, ad = af.get("evaluated"), af.get("admitted")
        rate = (100 * ad / ev) if ev else 0
        print("  %-6s: evaluated=%s admitted=%s (%.1f%%) rejected%%=%s replication_failed=%s rejected:gold=%s"
              % (name, ev, ad, rate, af.get("rejected_pct"),
                 rr.get("rejected:replication_failed"), rr.get("rejected:gold")))
    if refused:
        # The valid rows above are printed; the run still fails, because the comparison is incomplete.
        raise SystemExit("cross-arm advancement refused: gate-scale metrics missing (%s) -- "
                         "artifacts written before gate_mean_advancement/gate_peak_advancement existed "
                         "(on every arm) cannot report advancement across arms"
                         % "; ".join("%s arm: %s for %d task(s) %s" % (arm, k, len(ts), ts[:10])
                                     for k, arm, ts in refused))


if __name__ == "__main__":
    main()
