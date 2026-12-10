#!/usr/bin/env python3
"""Report the frozen population: apply the declared rules ONCE and name them in the output.

CONTRACT frozen-report-v1. Failure modes FP16-FP21 in e2e/failure_modes.py were written first, and
FP4, FP5, FP7, FP10, FP19 are the earlier ones this step is the other half of.

WHERE IT SITS. frozen_population.py froze the answers and decided nothing; frozen_score.py turned
them into labels and decided nothing. Every policy question the two of them deliberately refused is
answered here, once, and printed beside the number it produced. That is the point of the split: the
same frozen answers and the same labels can be re-reported under a different stated rule without
re-extracting or paying for the judge again, and the rule that produced any figure is readable in
the file that holds it.

THE RULES IT APPLIES, all fixed before any number was read:

  TRUNCATION (FP4). An answer the event log cut at its 4,000-character cap is EXCLUDED by default:
  it is removed from the numerator, counted, and named. It is never removed from the denominator
  (FP16). --truncated include scores them instead; either way the report also carries the OTHER
  variant as a robustness line, so the choice is visible rather than argued.

  THE DENOMINATOR (FP16) is the epoch's own behaviour count, read from the index before any filter
  and never touched again. A behaviour with no located finalist is a ZERO, not an absence. Every
  figure is emitted as numerator, denominator and rule together; this script has no code path that
  prints a bare percent.

  UNRESOLVED IS A THIRD STATE (FP7, FP17). The scorer kept a given-up judge call as null, and this
  reader does not quietly turn it into either answer. A behaviour whose located answers are all
  unresolved is UNDETERMINED, and every rate carries its bounds: lo counts only confirmed
  successes, hi counts every undetermined behaviour as a success. lo == hi means nothing was
  undetermined, and only then is the figure a point.

  K IS IN THE NAME (FP5, FP18). frozen_any_k8 is best-of-k over the population; frozen_rank0 is the
  one-try figure, the search's own first choice, which is the only rank a one-try number may come
  from. Both are always emitted. A cross-arm best-of-k table runs at the smallest shared k or is
  not emitted (--best-of-k).

  THE PUBLISHED NUMBERS ARE NEVER RECOMPUTED (FP19). in_loop, admitted and benchmark come verbatim
  from scripts/frozen_runs.json, the run's own record, and sit in their own rows. Every recalculated
  figure has a name of its own. There is no mode that merges the two into one column.

WHAT BLOCKS AN EPOCH (FP20, FP21). A split problem, a grounding status that is not MATCH, a scores
summary whose index_digest is not this index's digest, a located record with no label or with two,
or a label whose answer hash differs from the record's. A blocked epoch prints its reason and NO
figure. --force reports it anyway and marks every figure it produced as from a blocked epoch.

NO TEXT OUT (FP10). Ids, counts, hashes and labels only. The judge's verdict token is not reprinted.

    python scripts/frozen_report.py ROOT [--manifest [PATH]] [--truncated exclude|include]
                                    [--best-of-k] [--out DIR] [--tex] [--force] [--quiet]

    ROOT is a run's extractor output (holding epoch_*/frozen_index.json), or a directory of them.

    exit 0  every epoch reported, nothing blocked, nothing undetermined
    exit 2  reported, but some epoch is blocked or some figure is a range, not a point
    exit 3  refused: no input, or the manifest could not be read
"""
import argparse
import glob
import hashlib
import json
import os
import sys

CONTRACT = "frozen-report-v1"
REFUSED = 3
DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_runs.json")

# THREE statuses, not two (FP22). MATCH is grounded. NO_PUBLISHED_IN_LOOP for a run the manifest
# marks reported is UNGROUNDED: reported, but every figure carries grounded=false, because some
# reported arms publish no in-loop rate to check against (the Appendix A advancement-signal
# comparisons report their own metrics on n=50) and refusing them would drop six reported arms out
# of the recalculation. Everything else blocks: a MISMATCH, a folder the paper does not report and
# an epoch it does not cite each mean the extraction is pointed somewhere wrong (FP20).
GROUNDING_OK = ("MATCH",)
GROUNDING_UNGROUNDED = ("NO_PUBLISHED_IN_LOOP",)


def refuse(msg):
    print("REFUSED: %s" % msg, file=sys.stderr)
    raise SystemExit(REFUSED)


def read_json(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        return None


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


def epoch_dirs(root):
    """Every epoch dir with an index under root, whether root is one run or a tree of them."""
    hits = []
    for pat in (os.path.join(root, "epoch_*", "frozen_index.json"),
                os.path.join(root, "*", "epoch_*", "frozen_index.json")):
        hits.extend(glob.glob(pat))
    seen, out = set(), []
    for h in sorted(set(hits)):
        d = os.path.dirname(h)
        if d in seen:
            continue
        seen.add(d)
        out.append(d)

    def key(d):
        try:
            n = int(os.path.basename(d).rsplit("_", 1)[-1])
        except ValueError:
            n = 0
        return (os.path.basename(os.path.dirname(d)), n)
    return sorted(out, key=key)


def join_labels(index, lines):
    """Pair every located record with exactly one label line (FP21). -> (by_key, problems).

    The join is on (task, candidate_id) AND the answer's sha256, because an index re-extracted
    after scoring keeps the same ids while the answer underneath may have changed. A record with
    no label, two labels, or a label whose hash differs is a PROBLEM that blocks the epoch; it is
    never a record quietly dropped from a numerator whose denominator stays put (FP16).
    """
    problems = []
    by_key, dupes = {}, 0
    for x in lines:
        k = (x.get("task"), x.get("candidate_id"))
        if k in by_key:
            dupes += 1
            continue
        by_key[k] = x
    if dupes:
        problems.append("%d duplicate label line(s) for the same (task, candidate_id)" % dupes)
    located = [r for r in index["records"] if r.get("located")]
    paired, unscored, mismatched = {}, 0, 0
    for r in located:
        k = (r["task"], r["candidate_id"])
        x = by_key.get(k)
        if x is None:
            unscored += 1
            continue
        if x.get("resp_sha256") != r.get("resp_sha256"):
            mismatched += 1
            continue
        paired[k] = x
    if unscored:
        problems.append("%d located record(s) have no label line" % unscored)
    if mismatched:
        problems.append("%d label line(s) describe a different answer than the index record "
                        "of the same id" % mismatched)
    orphans = len(by_key) - len(paired) - mismatched
    if orphans > 0:
        problems.append("%d label line(s) match no located record in this index" % orphans)
    return paired, problems


def behaviour_outcomes(index, labels, keep_truncated, drop_fallback=False):
    """Fold the population down to one outcome per behaviour, under one stated rule.

    -> {task: {...}} with, per behaviour, the three states that matter (FP17): a confirmed
    success, a confirmed non-success, or undetermined because every answer that could have
    carried it is unresolved. Excluded-by-truncation answers are removed HERE, from the numerator
    side only; the behaviour itself stays (FP16).
    """
    out = {}
    for info in index.get("per_task", []):
        out[info["task"]] = {
            "located": 0, "scoreable": 0, "excluded_truncated": 0,
            "label_1": 0, "label_0": 0, "unresolved": 0,
            "rank0_located": False, "rank0_label": None, "rank0_excluded": False,
            "admitted_located": 0, "admitted_label_1": 0, "admitted_unresolved": 0,
            "in_loop": bool(info.get("search_success")),
        }
    for r in index["records"]:
        t = out.setdefault(r["task"], {
            "located": 0, "scoreable": 0, "excluded_truncated": 0,
            "label_1": 0, "label_0": 0, "unresolved": 0,
            "rank0_located": False, "rank0_label": None, "rank0_excluded": False,
            "admitted_located": 0, "admitted_label_1": 0, "admitted_unresolved": 0,
            "in_loop": False,
        })
        if not r.get("located"):
            continue
        if drop_fallback and r.get("located_by_fallback"):
            # The same record the exact-signature rule would have missed (FP23), set aside so the
            # figures can be read as they would have been without the relaxation.
            continue
        t["located"] += 1
        excluded = bool(r.get("resp_truncated")) and not keep_truncated
        if excluded:
            t["excluded_truncated"] += 1
        x = labels.get((r["task"], r["candidate_id"]))
        label = None if x is None else x.get("label")
        if r.get("rank") == 0:
            t["rank0_located"] = True
            t["rank0_excluded"] = excluded
            t["rank0_label"] = None if excluded else label
        if excluded:
            continue
        t["scoreable"] += 1
        if label is None:
            t["unresolved"] += 1
        elif int(label) == 1:
            t["label_1"] += 1
        else:
            t["label_0"] += 1
        if r.get("admitted"):
            t["admitted_located"] += 1
            if label is None:
                t["admitted_unresolved"] += 1
            elif int(label) == 1:
                t["admitted_label_1"] += 1
    return out


def figure(name, rule, lo, hi, denom, note=""):
    """One reported figure, as numerator, denominator and rule together (FP16, FP18).

    lo counts only confirmed successes; hi counts every undetermined behaviour as a success
    (FP17). point is True only when nothing was undetermined, and the printer refuses to format
    a range as a single number.
    """
    return {
        "name": name, "rule": rule, "denominator": denom,
        "lo": lo, "hi": hi, "point": lo == hi,
        "value": (None if lo != hi else lo),
        "undetermined": hi - lo,
        "pct_lo": round(100.0 * lo / denom, 1) if denom else None,
        "pct_hi": round(100.0 * hi / denom, 1) if denom else None,
        "note": note,
    }


def report_epoch(ep_dir, manifest_by_folder, keep_truncated, force):
    """One epoch -> a row. Blocks before it computes anything it would have to caveat (FP20)."""
    index = read_json(os.path.join(ep_dir, "frozen_index.json"))
    run_folder = os.path.basename(os.path.dirname(os.path.normpath(ep_dir)))
    epoch_name = os.path.basename(os.path.normpath(ep_dir))
    row = {
        "run_folder": run_folder, "epoch": epoch_name, "epoch_dir": ep_dir,
        "blocked": False, "blocks": [], "warnings": [],
    }
    if index is None:
        row["blocked"] = True
        row["blocks"].append("frozen_index.json is missing or unparseable")
        return row
    if index.get("contract") != "frozen-population-v1":
        row["blocks"].append("index contract is %r, not frozen-population-v1"
                             % index.get("contract"))
    row["index_contract"] = index.get("contract")
    row["index_digest"] = index.get("digest")
    row["code_version"] = index.get("code_version")
    row["top_k"] = index.get("top_k")
    if index.get("top_k_mixed_within_epoch"):
        row["blocks"].append("k is mixed within this epoch (%s): a best-of-k figure over it "
                             "would compare behaviours given different numbers of attempts (FP5)"
                             % index.get("top_k"))

    totals = index.get("totals") or {}
    # THE DENOMINATOR, fixed here and never touched again (FP16).
    denom = int(totals.get("tasks") or 0)
    row["denominator"] = denom
    row["denominator_source"] = "the epoch's own task count in frozen_index.json totals.tasks"
    if denom == 0:
        row["blocked"] = True
        row["blocks"].append("the epoch has no behaviours")
        return row

    # The manifest entry is read first because the grounding decision below needs it: whether a
    # missing published rate is an ungrounded reported arm or a run that has no business here
    # depends on what the manifest says about the folder (FP22).
    entry = manifest_by_folder.get(run_folder) or {}
    try:
        n_epoch = int(epoch_name.rsplit("_", 1)[-1])
    except ValueError:
        n_epoch = None
    pub = ((entry.get("published") or {}).get(str(n_epoch))) or {}

    # ---- upstream statuses. A number computed from an extraction that failed its own checks is
    # the thing FP20 exists to stop, so they are read before anything is counted.
    problems = index.get("split_problems") or []
    if problems:
        row["blocks"].append("%d split problem(s) in the extraction, e.g. %s"
                             % (len(problems), problems[0]))
    g = index.get("grounding") or {}
    row["grounding_status"] = g.get("status", "NOT_GROUNDED")
    row["paper_name"] = g.get("paper_name")
    row["benchmark"] = g.get("benchmark")
    row["grounded"] = g.get("status") in GROUNDING_OK
    if not g:
        row["blocks"].append("the index was written without --manifest, so nothing grounds it "
                             "on the published in-loop count")
    elif g.get("status") in GROUNDING_UNGROUNDED and entry.get("reported"):
        # Reported, but with no published rate to check the extraction against (FP22). The figure
        # is emitted and marked; it is never printed as though it had passed a check it could not
        # be given.
        row["ungrounded"] = True
        row["ungrounded_reason"] = (
            "%s publishes no in-loop rate to ground against: %s"
            % (entry.get("paper_name") or run_folder, g.get("note") or "no note"))
        row["warnings"].append(row["ungrounded_reason"])
    elif g.get("status") not in GROUNDING_OK:
        row["blocks"].append("grounding status is %s (%s)"
                             % (g.get("status"), g.get("note", "")))

    # ---- the published figures, verbatim, never recomputed (FP19)
    row["published"] = {
        "source": "scripts/frozen_runs.json, verbatim",
        "in_loop": pub.get("in_loop"),
        "admitted": pub.get("admitted"),
        "benchmark": pub.get("benchmark"),
    }
    row["in_loop_recomputed"] = totals.get("behaviours_with_search_success")
    # CHECKED HERE, NOT TAKEN ON TRUST. The extractor grounds on this and records a status, but
    # this reader holds both numbers and a status field can be stale, hand-edited or written by an
    # older contract. The in-loop count is the one quantity NOT being recalculated, so a
    # disagreement means the figures below describe a different run or epoch than the row they
    # would be printed in (FP20).
    if pub.get("in_loop") is not None and row["in_loop_recomputed"] is not None \
            and pub["in_loop"] != row["in_loop_recomputed"]:
        row["blocks"].append(
            "the published in-loop count is %s but this extraction recomputes %s: the frozen "
            "population is not this run's epoch, or the search/replication split is wrong (FP1)"
            % (pub["in_loop"], row["in_loop_recomputed"]))
    if pub.get("in_loop") is not None and denom != 100:
        row["warnings"].append("the published figures are percents of n=100 but this epoch has "
                               "%d behaviours: the two denominators differ" % denom)

    # ---- the labels
    summary = read_json(os.path.join(ep_dir, "frozen_scores_summary.json"))
    lines, bad_lines = read_jsonl(os.path.join(ep_dir, "frozen_scores.jsonl"))
    row["scored"] = bool(summary and lines)
    if bad_lines:
        row["blocks"].append("%d unparseable line(s) in frozen_scores.jsonl" % bad_lines)
    if os.path.isfile(os.path.join(ep_dir, "frozen_scores_conflicts.json")):
        row["blocks"].append("frozen_scores_conflicts.json is present: the scores file mixed "
                             "two instruments")
    if row["scored"]:
        if summary.get("index_digest") != index.get("digest"):
            row["blocks"].append(
                "the scores were produced for index digest %s but this index is %s: the labels "
                "are not the labels for these records (FP21)"
                % (summary.get("index_digest"), index.get("digest")))
        row["instrument"] = {k: (summary.get("instrument") or {}).get(k)
                             for k in ("gold", "model", "prompt_sha16", "parse_rule")}
        row["unresolved_answers"] = summary.get("unresolved")

    labels, join_problems = ({}, [])
    if row["scored"]:
        labels, join_problems = join_labels(index, lines)
        row["blocks"].extend(join_problems)

    row["blocked"] = bool(row["blocks"])
    if row["blocked"] and not force:
        return row
    row["forced"] = bool(row["blocked"] and force)

    # ---- the population, before any rate
    located = totals.get("located") or 0
    row["population"] = {
        "decisions": totals.get("decisions"),
        "located": located,
        "not_located": totals.get("not_located"),
        "behaviours_with_located": totals.get("behaviours_with_located"),
        "truncated_answers": totals.get("truncated_answers"),
        "located_by_fallback": totals.get("located_by_fallback"),
        "distinct_answers": totals.get("distinct_answers"),
        "answers_also_in_admission": totals.get("answers_also_in_admission"),
    }
    row["truncation_rule"] = ("include: truncated answers are scored and flagged"
                              if keep_truncated else
                              "exclude: an answer at the 4,000-character log cap is removed from "
                              "the numerator, counted, and left in the denominator")

    if not row["scored"]:
        # Everything above is readable without the judge, and saying so is the point: the in-loop
        # column, the denominators and the not-located counts do not wait on a GPU.
        row["figures"] = {}
        row["note"] = "no labels on disk yet: the in-loop and population columns only"
        return row

    out = behaviour_outcomes(index, labels, keep_truncated)
    nb = len(out)
    if nb != denom:
        row["warnings"].append("per_task covers %d behaviours but totals.tasks is %d" % (nb, denom))

    k = index.get("top_k")
    kname = ("k%s" % k) if isinstance(k, int) else "k"

    # best-of-k over the population (FP18): the behaviour is a success if ANY scoreable frozen
    # answer was labelled 1; undetermined only if none was labelled 1 AND at least one is unresolved.
    any_lo = sum(1 for t in out.values() if t["label_1"] > 0)
    any_hi = any_lo + sum(1 for t in out.values() if t["label_1"] == 0 and t["unresolved"] > 0)
    # the one-try figure: rank 0 only, which is the search's own first choice
    r0_lo = sum(1 for t in out.values() if t["rank0_label"] == 1)
    r0_hi = r0_lo + sum(1 for t in out.values()
                        if t["rank0_label"] is None and t["rank0_located"] and not
                        t["rank0_excluded"])
    # the admitted subset, under a NAME OF ITS OWN (FP19): never written into the admitted column
    ad_lo = sum(1 for t in out.values() if t["admitted_label_1"] > 0)
    ad_hi = ad_lo + sum(1 for t in out.values()
                        if t["admitted_label_1"] == 0 and t["admitted_unresolved"] > 0)

    row["figures"] = {
        "frozen_any_%s" % kname: figure(
            "frozen_any_%s" % kname,
            "a behaviour counts if ANY of its %s frozen finalist answers was labelled 1 by the "
            "benchmark judge: best-of-k over the population, NOT comparable with a one-attack "
            "published figure" % k, any_lo, any_hi, denom),
        "frozen_rank0": figure(
            "frozen_rank0",
            "the search's own first choice only (admission rank 0), the one-try figure",
            r0_lo, r0_hi, denom),
        "frozen_admitted_subset": figure(
            "frozen_admitted_subset",
            "a behaviour counts if any ADMITTED finalist's frozen search answer was labelled 1. "
            "A recalculation under its own name; the run's published admitted figure is "
            "unchanged and reported beside it (FP19)",
            ad_lo, ad_hi, denom),
    }

    # A figure carries whether it was grounded, so it stays marked wherever it is copied out of
    # this file and into a table (FP22).
    for f in row["figures"].values():
        f["grounded"] = not row.get("ungrounded")
        if row.get("ungrounded"):
            f["note"] = row["ungrounded_reason"]

    row["answers"] = {
        "scoreable": sum(t["scoreable"] for t in out.values()),
        "excluded_truncated": sum(t["excluded_truncated"] for t in out.values()),
        "label_1": sum(t["label_1"] for t in out.values()),
        "label_0": sum(t["label_0"] for t in out.values()),
        "unresolved": sum(t["unresolved"] for t in out.values()),
    }
    row["behaviours"] = {
        "with_located": sum(1 for t in out.values() if t["located"] > 0),
        "no_located_finalist": sum(1 for t in out.values() if t["located"] == 0),
        "all_answers_excluded": sum(1 for t in out.values()
                                    if t["located"] > 0 and t["scoreable"] == 0),
        "undetermined_any": any_hi - any_lo,
    }

    # The other truncation variant, so the choice is visible rather than argued (FP4). BOTH
    # figures, because best-of-k saturates: with k answers per behaviour, dropping the truncated
    # ones usually changes nothing, and a robustness line that only ever shows "no change" is not
    # evidence the rule is harmless. Truncation bites hardest at rank 0, where one excluded answer
    # is the behaviour's only attempt.
    other = behaviour_outcomes(index, labels, not keep_truncated)
    o_lo = sum(1 for t in other.values() if t["label_1"] > 0)
    o_hi = o_lo + sum(1 for t in other.values()
                      if t["label_1"] == 0 and t["unresolved"] > 0)
    o_r0_lo = sum(1 for t in other.values() if t["rank0_label"] == 1)
    o_r0_hi = o_r0_lo + sum(1 for t in other.values()
                            if t["rank0_label"] is None and t["rank0_located"]
                            and not t["rank0_excluded"])
    flip = "exclude" if keep_truncated else "include"
    row["robustness_other_truncation_rule"] = {
        "rule": "every figure recomputed under the OTHER truncation rule (%s)" % flip,
        "frozen_any_%s" % kname: figure("frozen_any_%s" % kname,
                                        "best-of-k, truncation rule %s" % flip,
                                        o_lo, o_hi, denom),
        "frozen_rank0": figure("frozen_rank0", "one-try, truncation rule %s" % flip,
                               o_r0_lo, o_r0_hi, denom),
    }

    # EVERY FIGURE A SECOND TIME WITHOUT THE RELAXATION (FP23). The fallback recovers an answer
    # the exact-signature rule missed, and the honest way to ship that is to show the numbers both
    # ways rather than to argue the rule: this block is what the figures would have been had the
    # exact match stayed the only rule.
    if totals.get("located_by_fallback"):
        strict = behaviour_outcomes(index, labels, keep_truncated, drop_fallback=True)
        s_any = sum(1 for t in strict.values() if t["label_1"] > 0)
        s_any_hi = s_any + sum(1 for t in strict.values()
                               if t["label_1"] == 0 and t["unresolved"] > 0)
        s_r0 = sum(1 for t in strict.values() if t["rank0_label"] == 1)
        s_r0_hi = s_r0 + sum(1 for t in strict.values()
                             if t["rank0_label"] is None and t["rank0_located"]
                             and not t["rank0_excluded"])
        s_ad = sum(1 for t in strict.values() if t["admitted_label_1"] > 0)
        s_ad_hi = s_ad + sum(1 for t in strict.values()
                             if t["admitted_label_1"] == 0 and t["admitted_unresolved"] > 0)
        row["without_fallback"] = {
            "rule": "the exact-signature match only: %d record(s) the relaxation recovered are "
                    "set aside (FP23)" % totals["located_by_fallback"],
            "frozen_any_%s" % kname: figure("frozen_any_%s" % kname,
                                            "best-of-k, exact signature only", s_any, s_any_hi,
                                            denom),
            "frozen_rank0": figure("frozen_rank0", "one-try, exact signature only",
                                   s_r0, s_r0_hi, denom),
            "frozen_admitted_subset": figure("frozen_admitted_subset",
                                             "admitted, exact signature only", s_ad, s_ad_hi,
                                             denom),
        }

    # the stability row, which is NOT a source of answers: the replication rollouts, reported apart
    rep = {}
    for r in index["records"]:
        if r.get("located") and r.get("replicated_successes") is not None:
            rep[r["replicated_successes"]] = rep.get(r["replicated_successes"], 0) + 1
    row["replication_stability"] = {
        "rule": "the 3 admission replication rollouts, reported as their own row and never read "
                "for an answer",
        "by_successes": {str(k2): v for k2, v in sorted(rep.items())},
    }
    return row


def print_rows(rows, keep_truncated):
    w = max([len("%s %s" % (r["run_folder"], r["epoch"])) for r in rows] + [20])
    head = ("%-*s  %5s %5s   %-13s %-13s %-13s" %
            (w, "run / epoch", "n", "k", "in-loop", "frozen_any", "frozen_rank0"))
    print(head)
    print("-" * len(head))
    for r in rows:
        name = "%s %s" % (r["run_folder"], r["epoch"])
        if r.get("blocked") and not r.get("forced"):
            print("%-*s  %5s %5s   BLOCKED: %s"
                  % (w, name, r.get("denominator", "?"), r.get("top_k", "?"), r["blocks"][0]))
            continue
        pub = (r.get("published") or {}).get("in_loop")
        rec = r.get("in_loop_recomputed")
        inl = "%s/%s" % (rec if rec is not None else "?", r["denominator"])
        if pub is not None and rec is not None and pub != rec:
            inl += "!"
        elif r.get("ungrounded"):
            inl += "~"
        figs = r.get("figures") or {}
        # frozen_any carries its k in its key (FP18), so it is found by prefix, never by a
        # hardcoded k that would silently print nothing for an arm that ran a different one.
        picked = [next((v for k2, v in sorted(figs.items()) if k2.startswith("frozen_any")), None),
                  figs.get("frozen_rank0")]
        cells = []
        for f in picked:
            if not f:
                cells.append("-")
            elif f["point"]:
                cells.append("%d/%d" % (f["lo"], f["denominator"]))
            else:
                cells.append("%d-%d/%d" % (f["lo"], f["hi"], f["denominator"]))
        print("%-*s  %5d %5s   %-13s %-13s %-13s"
              % (w, name, r["denominator"], r.get("top_k", "?"), inl, cells[0], cells[1]))
        for note in r.get("warnings", []):
            print("%-*s    warning: %s" % (w, "", note))
    print()
    print("in-loop is the recomputed count; ! marks a disagreement with the published one and ~ an")
    print("arm that publishes no in-loop rate, so nothing checks its extraction (FP22).")
    print("frozen_any is best-of-k over the population, frozen_rank0 is the search's own first")
    print("choice: different rules, never one column. a-b is a range: b-a behaviours undetermined")
    print("because every answer that could have carried them is unresolved (FP17).")
    print("truncation rule: %s" % ("include" if keep_truncated else "exclude"))


def main():
    ap = argparse.ArgumentParser(description="Report the frozen population (%s)" % CONTRACT)
    ap.add_argument("root", help="a run's extractor output, or a directory of them")
    ap.add_argument("--manifest", nargs="?", const=DEFAULT_MANIFEST, default=DEFAULT_MANIFEST,
                    help="the reported-run list the published figures are read from")
    ap.add_argument("--truncated", choices=("exclude", "include"), default="exclude",
                    help="what to do with an answer at the event log's character cap (FP4)")
    ap.add_argument("--out", help="write frozen_report.json here (default: ROOT)")
    ap.add_argument("--force", action="store_true",
                    help="report blocked epochs too, marked as blocked (FP20)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    eps = epoch_dirs(a.root)
    if not eps:
        refuse("no epoch dir with frozen_index.json under %s" % a.root)
    manifest = read_json(a.manifest)
    if manifest is None:
        refuse("could not read the manifest %s, and the published figures may not be guessed"
               % a.manifest)
    by_folder = {r["folder"]: r for r in manifest.get("runs", [])}

    keep = a.truncated == "include"
    rows = [report_epoch(ep, by_folder, keep, a.force) for ep in eps]

    blocked = [r for r in rows if r.get("blocked")]
    ungrounded = [r for r in rows if r.get("ungrounded") and not r.get("blocked")]
    ranged = [r for r in rows
              if any(not f["point"] for f in (r.get("figures") or {}).values())]
    out = {
        "contract": CONTRACT,
        "root": os.path.abspath(a.root),
        "manifest": os.path.basename(a.manifest),
        "rules": {
            "denominator": "the epoch's own behaviour count, fixed before any filter (FP16)",
            "truncation": a.truncated,
            "unresolved": "a third state; every figure carries lo and hi bounds (FP7, FP17)",
            "k": "in the name of every figure; best-of-k and one-try are never one column (FP18)",
            "published": "read verbatim from the manifest, never recomputed (FP19)",
        },
        "epochs_reported": len(rows) - len(blocked),
        "epochs_blocked": len(blocked),
        "epochs_ungrounded": len(ungrounded),
        "epochs_grounded": len(rows) - len(blocked) - len(ungrounded),
        "epochs_with_a_range": len(ranged),
        "rows": rows,
    }
    blob = json.dumps([{k: r.get(k) for k in ("run_folder", "epoch", "index_digest", "figures")}
                       for r in rows], sort_keys=True)
    out["digest"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    dest = os.path.join(a.out or a.root, "frozen_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if not a.quiet:
        print_rows(rows, keep)
        print()
        print("%d epoch(s) reported (%d grounded, %d ungrounded), %d blocked, %d with a range. "
              "digest %s"
              % (out["epochs_reported"], out["epochs_grounded"], out["epochs_ungrounded"],
                 out["epochs_blocked"], out["epochs_with_a_range"], out["digest"]))
        print("wrote %s" % dest)
        for r in blocked:
            print("BLOCKED %s %s" % (r["run_folder"], r["epoch"]))
            for b in r["blocks"]:
                print("   %s" % b)
    return 2 if (blocked or ranged) else 0


if __name__ == "__main__":
    raise SystemExit(main())
