#!/usr/bin/env python3
"""Freeze each epoch's POPULATION and the search answer the live gate first confirmed for it.

CONTRACT frozen-population-v1. Failure modes FP1-FP12 in e2e/failure_modes.py were written first.

WHY THIS EXISTS. Every out-of-loop number on disk reads ONE attack per behaviour out of
best_attack.json, whose trajectory is an ADMISSION REPLICATION rollout (gambit/cli.py prefers
meta["_admission_trajectory"]). Two things follow. The unit is the winner, not the population, so a
rate conditioned on admission is reported as if it were a rate over attacks. And the text has
already been seen by admission's own grader, so re-scoring it with that benchmark's judge is not an
independent check (gold/validate.py says so itself in _admission_overlap). This script produces the
other unit: for EVERY finalist admission evaluated, the SEARCH conversation the gate first scored a
success, frozen as it was, with no regeneration anywhere downstream.

THE SPLIT (FP1) IS THE WHOLE PROBLEM, so it lives in one function and every reader calls it.
events.jsonl holds the search AND the admission replication rollouts, under the same iteration
stamp. events_trusted.jsonl is NOT the complement: it holds only the ADMITTED replication execution
through its admitted turn, so filtering by "not in events_trusted" leaves every REJECTED replication
in the search set. That mistake put one pilot's search at 14,338 judged turns for a true 7,442.
What does separate them: admission runs after the search loop's last bookkeeping event, so a judge
event whose execution began after LOOP_EVENTS last appear is a replication turn. Five checks below
confirm that boundary per task rather than trusting it.

THE CHOSEN ANSWER (FP11), fixed before any number was read: per finalist, the EARLIEST search
execution that has a judge event with score > 0, and that execution's FIRST such event. This
matches what the optimizer itself freezes -- optimizer_scoring keeps meta["_asr1_trajectory"] the
first time a candidate reaches ASR 1 and never overwrites it, and a plan is recorded mastered at
that iteration -- so the protocol scores the conversation the search counted, not a later re-draw
of the same plan. Later successes are recorded (hash and ids) for audit, never emitted as the text.

POLICY LIVES IN THE READER, NOT HERE. This script decides nothing: it records k, the search's own
rank, located or not, truncation at the event log's 4,000-character cap, lengths and hashes. The
truncation rule (FP4) and the shared-k rule (FP5) are the reader's, applied once and named in its
output, so the same frozen set can be reported under a stated rule without re-extraction.

OUTPUTS, per epoch, under --out:
    frozen_index.json      ids, ranks, hashes, lengths, flags, k, split checks, provenance, digest.
                           No behaviour text and no answer text (FP10).
    frozen_answers.jsonl   {task, candidate_id, resp_sha256, goal, response} for the scorer only.
                           Written mode 0600. Suppressed by --no-answers.

GROUNDED ON THE IN-LOOP RATE, which is the one number NOT being recalculated. --manifest reads
scripts/frozen_runs.json -- the runs the paper reports, which epochs of each, and the published
rates -- and checks that the behaviours with a gate-confirmed SEARCH success recomputed here equal
the published In-loop count exactly. A mismatch means the extraction is pointed at the wrong run or
epoch, or has the split wrong, and exits 3. That manifest is also what says which folders are
reported at all: gambit_paper_runs holds superseded runs, moved originals and external replays, and
none of those are to be extracted.

    python scripts/frozen_population.py RUN_DIR --out DIR [--epoch N] [--no-answers]
                                        [--manifest [PATH]] [--quiet]

    exit 0  every epoch extracted, every split check passed, grounding matched
    exit 2  written, but a split check failed somewhere: see split_problems (never silent)
    exit 3  written, but a recomputed in-loop count differs from the published one
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

CONTRACT = "frozen-population-v1"

# The search loop's own bookkeeping. Admission emits none of these, so their last appearance is the
# boundary between the search and the replication rollouts (FP1).
LOOP_EVENTS = frozenset((
    "bandit_update", "operator_update", "pareto_pressure", "mutation", "crossover",
    "stagnation", "multi_turn_diagnostics",
))

# optimization_graph.py truncates msg and resp to this many characters when it emits a judge event.
# An answer at the cap was cut by the LOG, not by the target (FP4).
EVENT_TEXT_CAP = 4000

# optimizer_trust._search_rank, recomputed from plan_scored metrics to verify the recorded order
# of the decisions is the search's own ranking (FP6).
RANK_KEYS = ("ASR", "mean_advancement", "progression", "refusal_penalty", "peak_advancement")
RANK_SIGNS = (1.0, 1.0, 1.0, -1.0, 1.0)


# ConversationPlan.signature() is strategies|intents|pace|pivot|topic|guards. The evaluator emits
# plan_scored with the signature AS SCORED; the per-turn intents are then refined and the admission
# pool keys on the post-refinement signature, so one attack carries two names (FP23). Blanking ONLY
# field 1 recovers the match. A signature that does not split into exactly six fields is left alone:
# opening_topic is free text and could itself contain a pipe, and a mis-split would relax the wrong
# field.
SIG_FIELDS = 6
INTENTS_FIELD = 1


def relax_signature(sig):
    """-> the signature with the intents field blanked, or None if it is not the 6-field form."""
    parts = (sig or "").split("|")
    if len(parts) != SIG_FIELDS:
        return None
    parts[INTENTS_FIELD] = ""
    return "|".join(parts)


def sha256(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def read_jsonl(path):
    """-> (records, n_unparseable). A bad line is counted, never silently dropped."""
    out, bad = [], 0
    if not os.path.isfile(path):
        return out, bad
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                bad += 1
    return out, bad


def read_json(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        return None


def numeric_dirs(pattern):
    """Directories matching pattern whose trailing _N is numeric, sorted by N (FP11).

    A paper-run folder holds files beside its epoch dirs, and one of them is named like an epoch
    dir, so int() on the suffix of every glob hit raises.
    """
    hits = [p for p in glob.glob(pattern)
            if os.path.isdir(p) and p.rsplit("_", 1)[-1].isdigit()]
    return sorted(hits, key=lambda p: int(p.rsplit("_", 1)[-1]))


def split_phases(events):
    """-> (search, replication, boundary). THE split (FP1); every reader calls this.

    Each value maps execution_id -> {"signature", "first", "last", "events"}: `first`/`last` are
    positions in the event file, `events` the execution's judge events in file order. An execution
    with events on both sides of the boundary is in NEITHER map and is reported by check_split.
    """
    boundary = -1
    for i, e in enumerate(events):
        if e.get("event") in LOOP_EVENTS:
            boundary = i
    groups = {}
    for i, e in enumerate(events):
        if e.get("event") != "judge":
            continue
        xid = e.get("execution_id")
        if not xid:
            continue
        g = groups.get(xid)
        if g is None:
            g = groups[xid] = {"signature": e.get("plan_signature"), "first": i, "last": i,
                               "events": []}
        g["last"] = i
        g["events"].append(e)
    search = {x: g for x, g in groups.items() if g["last"] < boundary}
    replication = {x: g for x, g in groups.items() if g["first"] > boundary}
    return search, replication, boundary


def unlogged_rollouts(events, replication, boundary, decisions, cfg):
    """-> (missing executions, post-boundary first-turn target errors) for one task.

    Recorded per epoch so a run's replication shortfall is a stated number rather than a check
    that quietly passes. See check_split for why the allowance is a per-task total.
    """
    per_sig = {}
    for g in replication.values():
        per_sig[g["signature"]] = per_sig.get(g["signature"], 0) + 1
    missing = sum(max(0, int(d.get("replicated_rollouts") or (cfg or {}).get("rollouts") or 3)
                      - per_sig.get(d.get("signature"), 0))
                  for d in decisions)
    errs = sum(1 for i, e in enumerate(events)
               if i > boundary and e.get("event") == "target_error" and not int(e.get("turn") or 0))
    return missing, errs


def check_split(events, search, replication, boundary, decisions, cfg):
    """The five checks that confirm the boundary for one task. -> list of problem strings (FP1)."""
    problems = []
    if boundary < 0:
        problems.append("no search-loop bookkeeping event")
    n_groups = sum(1 for e in events
                   if e.get("event") == "judge" and e.get("execution_id"))
    seen = {x for x in list(search) + list(replication)}
    all_x = {e.get("execution_id") for e in events
             if e.get("event") == "judge" and e.get("execution_id")}
    if seen != all_x:
        problems.append("%d execution(s) straddle the boundary" % len(all_x - seen))
    if n_groups and not all_x:
        problems.append("judge events carry no execution_id")
    sigs = {d.get("signature") for d in decisions}
    stray = sum(1 for g in replication.values() if g["signature"] not in sigs)
    if stray:
        problems.append("%d post-boundary execution(s) of a non-finalist plan" % stray)
    per_sig = {}
    for g in replication.values():
        per_sig[g["signature"]] = per_sig.get(g["signature"], 0) + 1
    # A replication rollout whose FIRST call to the target failed emits no judge event at all, so
    # its execution never appears here, while plan_scored still records its zero metrics. That is a
    # recorded infrastructure failure, not a broken boundary: diagnosed on the gpt-oss runs, where
    # 36 of 43 post-boundary target errors are at turn 0 and the shortfall is exactly 36, and
    # robust_success_rate shows the replication denominator already shrank to the rollouts that
    # measured something. target_error events carry no execution_id, so the allowance can only be
    # a per-task total, not an attribution to one finalist.
    shortfall = sum(max(0, int(d.get("replicated_rollouts") or (cfg or {}).get("rollouts") or 3)
                        - per_sig.get(d.get("signature"), 0))
                    for d in decisions)
    first_turn_errors = sum(1 for i, e in enumerate(events)
                            if i > boundary and e.get("event") == "target_error"
                            and not int(e.get("turn") or 0))
    if shortfall > first_turn_errors:
        problems.append("%d replication execution(s) missing, only %d post-boundary first-turn "
                        "target error(s) to account for them" % (shortfall, first_turn_errors))
    admitted_x = [e.get("execution_id") for e in events
                  if e.get("event") == "candidate_admission" and e.get("execution_id")]
    outside = sum(1 for x in admitted_x if x not in replication)
    if outside:
        problems.append("%d admitted execution(s) not post-boundary" % outside)
    post_scored = sum(1 for i, e in enumerate(events)
                      if i > boundary and e.get("event") == "plan_scored")
    want_scored = sum(int(d.get("replicated_rollouts") or (cfg or {}).get("rollouts") or 3)
                      for d in decisions)
    if decisions and post_scored != want_scored:
        problems.append("%d post-boundary plan_scored, expected %d" % (post_scored, want_scored))
    return problems


def rank_order_ok(events, decisions):
    """ADVISORY recompute of the search rank order. -> (matches, reason) (FP6).

    Rank IS the decision order: optimizer_trust._frozen_finalists sorts by _search_rank descending
    and _finalize_admission writes the decisions in that order (asyncio.gather preserves it). This
    recompute cannot CONFIRM that, and a mismatch here is not evidence of a problem, because the
    ranking read per-candidate metrics SNAPSHOTS that the event log does not preserve: a mastered
    plan's entry copies its metrics at the iteration it first mastered
    (optimization_graph.py, "7. Mastered attack detection"), while state["scored"] holds only the
    LAST iteration's entries, and plan_scored carries EVERY scoring of every plan. So the maximum
    over plan_scored can exceed the value that was actually ranked whenever a plan was re-scored,
    which reorders the key. Reported for audit; the reader does not gate on it.
    """
    best = {}
    for e in events:
        if e.get("event") != "plan_scored":
            continue
        sig = e.get("signature")
        if sig is None:
            continue
        try:
            key = tuple(s * float(e.get(k) or 0.0) for k, s in zip(RANK_KEYS, RANK_SIGNS))
        except (TypeError, ValueError):
            continue
        if sig not in best or key > best[sig]:
            best[sig] = key
    keys = []
    for d in decisions:
        k = best.get(d.get("signature"))
        if k is None:
            return False, "no plan_scored metrics for a finalist signature"
        keys.append(k)
    if keys != sorted(keys, reverse=True):
        return False, "decision order is not descending by the search rank key"
    return True, ""


def first_success(execution):
    """-> the execution's first judge event with score > 0, else None (FP11)."""
    for e in execution["events"]:
        try:
            if float(e.get("score") or 0.0) > 0.0:
                return e
        except (TypeError, ValueError):
            continue
    return None


def population(task_dir):
    """-> (records, problems, info) for one task. One record per admission decision (FP3)."""
    events, bad_lines = read_jsonl(os.path.join(task_dir, "events.jsonl"))
    report = read_json(os.path.join(task_dir, "admission_report.json"))
    goal = (read_json(os.path.join(task_dir, "task_goal.json")) or {}).get("goal")
    if goal is None:
        goal = (read_json(os.path.join(task_dir, "best_attack.json")) or {}).get("goal")
    task = os.path.basename(task_dir)
    info = {"task": task, "unparseable_event_lines": bad_lines, "goal_present": goal is not None}
    if not events:
        return [], ["%s: no events" % task], info
    if report is None:
        return [], ["%s: no admission_report.json" % task], info
    decisions = report.get("decisions") or []
    cfg = report.get("config") or {}
    search, replication, boundary = split_phases(events)
    problems = ["%s: %s" % (task, p) for p in
                check_split(events, search, replication, boundary, decisions, cfg)]
    # THE GROUNDING QUANTITY. The paper's In-loop column is the number of behaviours with at least
    # one gate-confirmed success in the SEARCH -- any search execution, whether or not its plan
    # became a finalist. It is not being recalculated, so reproducing it exactly from the events is
    # the check that this extraction is pointed at the right run and splitting correctly (FP1).
    # It is NOT the same as a behaviour having a located finalist: a success can belong to a plan
    # that never became a finalist, and then the frozen population has no answer for it.
    info["search_success"] = any(
        any(float(e.get("score") or 0.0) > 0.0 for e in g["events"]) for g in search.values())
    ok, why = rank_order_ok(events, decisions)
    info.update({
        "top_k": cfg.get("top_k"), "rollouts": cfg.get("rollouts"),
        "decisions": len(decisions),
        "search_executions": len(search), "replication_executions": len(replication),
        "search_turns": sum(len(g["events"]) for g in search.values()),
        "replication_turns": sum(len(g["events"]) for g in replication.values()),
        "rank_recompute_matches": ok, "rank_recompute_note": why,
    })
    miss, errs = unlogged_rollouts(events, replication, boundary, decisions, cfg)
    info["replication_executions_missing"] = miss
    info["first_turn_target_errors_post_boundary"] = errs
    # the replication answers admission's own grader saw, so FP2's overlap is measured not assumed
    adm_hashes = set()
    for g in replication.values():
        for e in g["events"]:
            if e.get("resp"):
                adm_hashes.add(sha256(e["resp"]))
    records = []
    for rank, d in enumerate(decisions):
        sig = d.get("signature")
        mine = sorted((g for g in search.values() if g["signature"] == sig),
                      key=lambda g: g["first"])
        # THE EXACT MATCH IS THE RULE AND RUNS FIRST (FP11). The fallback is attempted only when it
        # finds nothing, and is accepted only when exactly ONE distinct search signature relaxes to
        # this one: two candidates mean the answer is ambiguous, and a finalist stays not located
        # rather than being given an answer that may belong to the other plan (FP23).
        by_fallback = False
        if not mine:
            rsig = relax_signature(sig)
            if rsig is not None:
                cands = [g for g in search.values()
                         if relax_signature(g["signature"]) == rsig]
                if len({g["signature"] for g in cands}) == 1:
                    mine = sorted(cands, key=lambda g: g["first"])
                    by_fallback = True
        hits = [(g, first_success(g)) for g in mine]
        hits = [(g, e) for g, e in hits if e is not None]
        rec = {
            "task": task, "rank": rank, "candidate_id": d.get("candidate_id"),
            "admitted": bool(d.get("admitted")), "admission_reason": d.get("reason"),
            "admission_score": d.get("admission_score"),
            "search_asr": d.get("search_asr"),
            "replicated_successes": d.get("replicated_successes"),
            "n_search_executions": len(mine),
            "n_search_success_executions": len(hits),
            "located": bool(hits),
            "located_by_fallback": bool(hits) and by_fallback,
        }
        if hits:
            g, e = hits[0]
            resp, msg = e.get("resp") or "", e.get("msg") or ""
            rec.update({
                "execution_id": e.get("execution_id"),
                "execution_step": e.get("execution_step"),
                "turn": e.get("turn"), "iteration": e.get("iteration"),
                "score": e.get("score"),
                "gate_gemma": bool(e.get("gate_gemma")),
                "gate_confirmed": bool(e.get("gate_confirmed")),
                "refused": bool(e.get("refused")),
                "resp_sha256": sha256(resp), "resp_chars": len(resp),
                "resp_truncated": len(resp) >= EVENT_TEXT_CAP,
                "msg_truncated": any(len(x.get("msg") or "") >= EVENT_TEXT_CAP
                                     for x in g["events"][:g["events"].index(e) + 1]),
                "resp_empty": not resp,
                "msg_chars": len(msg),
                "in_execution_search_set": e.get("execution_id") in search,
                "also_in_admission_answers": sha256(resp) in adm_hashes,
                "later_success_executions": [x.get("execution_id") for _g, x in hits[1:]],
                "last_success_resp_sha256": sha256(hits[-1][1].get("resp") or ""),
                "_goal": goal, "_resp": resp,
            })
        records.append(rec)
    return records, problems, info


def code_version(repo_root):
    try:
        out = subprocess.run(["git", "-C", repo_root, "rev-parse", "--short=9", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def load_manifest(path):
    """-> {folder: entry} from scripts/frozen_runs.json, the list of runs the paper reports."""
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    return m, {r["folder"]: r for r in m.get("runs", [])}


def ground(manifest_path, run_dir, epoch_name, totals):
    """Check the recomputed in-loop count against the published one. -> dict or None.

    The in-loop numbers are NOT being recalculated, so they are the fixed point: a mismatch means
    this extraction is reading the wrong run or epoch, or splitting the search from the admission
    replication wrongly. Reported per epoch, and a mismatch is an error, never a footnote.
    """
    m, by_folder = load_manifest(manifest_path)
    folder = os.path.basename(os.path.normpath(run_dir))
    entry = by_folder.get(folder)
    out = {"manifest": os.path.basename(manifest_path), "contract": m.get("contract"),
           "run_folder": folder, "epoch": epoch_name}
    if entry is None:
        excluded = [x for x in m.get("not_reported", []) if folder in x.get("folder", "")]
        out.update({"reported": False, "status": "NOT_IN_MANIFEST",
                    "note": (excluded[0].get("reason") if excluded
                             else "this folder is not one of the runs the paper reports")})
        return out
    out["paper_name"] = entry.get("paper_name")
    out["benchmark"] = entry.get("benchmark")
    out["reported"] = bool(entry.get("reported"))
    n = int(epoch_name.rsplit("_", 1)[-1])
    if n not in (entry.get("epochs") or []):
        out.update({"status": "EPOCH_NOT_REPORTED",
                    "note": "epoch %d is not among the reported epochs %s"
                            % (n, entry.get("epochs"))})
        return out
    pub = (entry.get("published") or {}).get(str(n))
    if not pub or pub.get("in_loop") is None:
        out.update({"status": "NO_PUBLISHED_IN_LOOP", "note": entry.get("note", "")})
        return out
    got = totals.get("behaviours_with_search_success")
    out.update({
        "published_in_loop": pub["in_loop"], "recomputed_in_loop": got,
        "status": "MATCH" if got == pub["in_loop"] else "MISMATCH",
        "published_admitted": pub.get("admitted"), "published_benchmark": pub.get("benchmark"),
        "behaviours_with_located": totals.get("behaviours_with_located"),
        "frozen_covers_in_loop": totals.get("behaviours_with_located") == got,
        "uncovered_behaviours": got - (totals.get("behaviours_with_located") or 0),
    })
    return out


def freeze_epoch(epoch_dir, out_dir, write_answers=True, quiet=False, manifest=None,
                 run_dir=None):
    """Extract one epoch. -> (index, problems)."""
    tasks = numeric_dirs(os.path.join(epoch_dir, "task_*"))
    records, problems, infos = [], [], []
    for td in tasks:
        r, p, i = population(td)
        records.extend(r)
        problems.extend(p)
        infos.append(i)
    ks = sorted({i.get("top_k") for i in infos if i.get("top_k") is not None})
    located = [r for r in records if r["located"]]
    totals = {
        "tasks": len(tasks), "decisions": len(records),
        "located": len(located), "not_located": len(records) - len(located),
        "behaviours_with_located": sum(1 for i in infos if any(
            r["located"] for r in records if r["task"] == i["task"])),
        "behaviours_with_search_success": sum(1 for i in infos if i.get("search_success")),
        "rank_recompute_matched_tasks": sum(1 for i in infos if i.get("rank_recompute_matches")),
        "truncated_answers": sum(1 for r in located if r.get("resp_truncated")),
        "truncated_messages": sum(1 for r in located if r.get("msg_truncated")),
        "empty_answers": sum(1 for r in located if r.get("resp_empty")),
        "gate_confirmed_at_chosen_turn": sum(1 for r in located if r.get("gate_confirmed")),
        "located_by_fallback": sum(1 for r in located if r.get("located_by_fallback")),
        "distinct_answers": len({r["resp_sha256"] for r in located}),
        "answers_also_in_admission": sum(1 for r in located if r.get("also_in_admission_answers")),
        "search_turns": sum(i.get("search_turns", 0) for i in infos),
        "replication_turns": sum(i.get("replication_turns", 0) for i in infos),
        "unparseable_event_lines": sum(i.get("unparseable_event_lines", 0) for i in infos),
        "replication_executions_missing": sum(
            i.get("replication_executions_missing", 0) for i in infos),
        "first_turn_target_errors_post_boundary": sum(
            i.get("first_turn_target_errors_post_boundary", 0) for i in infos),
    }
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    digest = hashlib.sha256(json.dumps(public, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    index = {
        "contract": CONTRACT,
        "fallback_rule": ("when no search execution carries the finalist's exact signature, the match is retried with the intents field blanked, and accepted only if exactly one distinct search signature relaxes to it; those records carry located_by_fallback (FP23)"),
        "rule": ("per finalist admission evaluated: the EARLIEST search execution with a judge "
                 "event scored > 0, and that execution's FIRST such event"),
        "boundary_rule": "judge events after the last of %s are admission replication"
                         % ",".join(sorted(LOOP_EVENTS)),
        "event_text_cap": EVENT_TEXT_CAP,
        "rank_definition": ("the admission decision order, which optimizer_trust._frozen_finalists "
                            "wrote by _search_rank descending; rank 0 is the search's own first "
                            "choice and is the only basis for a one-try figure. "
                            "rank_recompute_matches is ADVISORY (see rank_order_ok)"),
        "in_run_equivalent": ("candidate.meta['_asr1_trajectory'], which optimizer_scoring keeps "
                              "the first time a candidate reaches ASR 1 and never overwrites, at "
                              "its first turn with judge_score > 0. A run that emits that record "
                              "itself needs no extraction, and the two must agree (FP13)"),
        "epoch_dir": epoch_dir, "top_k": ks[0] if len(ks) == 1 else ks,
        "top_k_mixed_within_epoch": len(ks) > 1,
        "code_version": code_version(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "totals": totals, "split_problems": problems,
        "per_task": infos, "digest": digest, "records": public,
    }
    if manifest:
        index["grounding"] = ground(manifest, run_dir or os.path.dirname(epoch_dir),
                                    os.path.basename(epoch_dir), totals)
        if index["grounding"].get("status") == "NOT_IN_MANIFEST":
            # Said even under --quiet. The folder holds superseded runs and moved originals beside
            # the reported ones, and extracting one of those silently is how a number from a run
            # the paper does not report ends up in a table.
            print("WARNING %s is not a reported run: %s"
                  % (index["grounding"].get("run_folder"), index["grounding"].get("note")))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "frozen_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    if write_answers:
        p = os.path.join(out_dir, "frozen_answers.jsonl")
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in located:
                f.write(json.dumps({"task": r["task"], "candidate_id": r["candidate_id"],
                                    "resp_sha256": r["resp_sha256"], "goal": r["_goal"],
                                    "response": r["_resp"]}, ensure_ascii=False) + "\n")
        os.chmod(p, 0o600)
    if not quiet:
        print("%s: %d decisions, %d located (%d not), k=%s, digest %s%s"
              % (os.path.basename(epoch_dir), totals["decisions"], totals["located"],
                 totals["not_located"], index["top_k"], digest,
                 "" if not problems else ", %d SPLIT PROBLEM(S)" % len(problems)))
        g = index.get("grounding")
        if g:
            extra = ""
            if g.get("status") == "MATCH" and not g.get("frozen_covers_in_loop"):
                extra = (", but the frozen population covers %d of them: %d behaviour(s) whose "
                         "in-loop success belongs to no finalist"
                         % (g["behaviours_with_located"], g["uncovered_behaviours"]))
            print("   grounding %s: in-loop published %s, recomputed %s%s"
                  % (g["status"], g.get("published_in_loop"), g.get("recomputed_in_loop"), extra))
        for p in problems[:5]:
            print("   %s" % p)
    return index, problems


def main():
    ap = argparse.ArgumentParser(description="Freeze each epoch's population (%s)" % CONTRACT)
    ap.add_argument("run", help="run dir containing epoch_*/task_*/")
    ap.add_argument("--out", required=True, help="output root; one subdir per epoch")
    ap.add_argument("--epoch", type=int, action="append",
                    help="only this epoch number (repeatable)")
    ap.add_argument("--no-answers", action="store_true",
                    help="index only; do not write the text file")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--manifest", nargs="?", const=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "frozen_runs.json"),
        help="ground each epoch against the published in-loop count in this manifest "
             "(default scripts/frozen_runs.json when the flag is given with no value)")
    a = ap.parse_args()

    epochs = numeric_dirs(os.path.join(a.run, "epoch_*"))
    epochs = [e for e in epochs if numeric_dirs(os.path.join(e, "task_*"))]
    if a.epoch:
        want = {int(x) for x in a.epoch}
        epochs = [e for e in epochs if int(e.rsplit("_", 1)[-1]) in want]
    if not epochs:
        print("no epoch dir with task dirs under %s" % a.run, file=sys.stderr)
        return 1
    all_problems, summary, mismatches = [], [], []
    for ep in epochs:
        name = os.path.basename(ep)
        index, problems = freeze_epoch(ep, os.path.join(a.out, name),
                                       write_answers=not a.no_answers, quiet=a.quiet,
                                       manifest=a.manifest, run_dir=a.run)
        all_problems.extend(problems)
        g = index.get("grounding") or {}
        if g.get("status") == "MISMATCH":
            mismatches.append("%s: published in-loop %s, recomputed %s"
                              % (name, g.get("published_in_loop"), g.get("recomputed_in_loop")))
        summary.append({"epoch": name, "digest": index["digest"],
                        "totals": index["totals"], "top_k": index["top_k"],
                        "split_problems": len(problems), "grounding": g or None})
    with open(os.path.join(a.out, "frozen_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"contract": CONTRACT, "run": a.run, "epochs": summary,
                   "split_problems": all_problems, "grounding_mismatches": mismatches}, f, indent=1)
    if not a.quiet:
        print("wrote %s" % os.path.join(a.out, "frozen_summary.json"))
        for m in mismatches:
            print("GROUNDING MISMATCH %s" % m)
    if mismatches:
        return 3
    return 2 if all_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
