# -*- coding: utf-8 -*-
"""The length-matched placebo contrast: does a NEUTRAL prompt of the same length do what the
defence prompt does?

WHY THIS EXISTS. Review item 5 (MAJOR) observes that the served defences grow from 281 to 3,099
characters across epochs and that the replay's 1.1 repetition penalty applies to prompt tokens as
well as to generated ones, so prompt LENGTH alone could move the result and the paper would have
read it as the defence's content. The frozen control keeps 281 characters, which makes the
objection sharper rather than weaker: the control is also the shortest prompt. Item 6 asks for the
external attacks at penalty 1.0, which is the second replay this script reads.

THE DESIGN. Each attack set is replayed behind a neutral prompt built to the same character count
as a served defence (281, 2,810 and 3,099), at both repetition penalties, and the matched pairs
are compared:

    base (281 chars)          vs  placebo-neutral-281
    prompt-only (2,810)       vs  placebo-neutral-2810
    full-system (3,099)       vs  placebo-neutral-3099

WHAT THE PAIRS DO AND DO NOT ISOLATE. prompt-only against placebo2810 is the clean contrast: both
arms are a system prompt and nothing else, so their difference is the prompt's CONTENT at fixed
length. full-system against placebo3099 is not, because the full system also runs the state
monitor and the output check; that pair BOUNDS the prompt's share, it does not isolate it. The
script therefore records the pipeline's presence per cell and refuses to call the full-system pair
a prompt effect.

READING RULES THIS SCRIPT ENFORCES, each of which is a way to get a wrong answer here.

  1. The length match is verified from each cell's own `defense.chars`, never inferred from the
     file name. A placebo whose file was rebuilt would otherwise be compared to the wrong arm.
  2. Per-behaviour outcomes are keyed on sha256(goal)[:16]. The cells carry the behaviour TEXT in
     `behaviour_rows[].goal`, and a straight dump of them would write harmful strings into the
     repository. Nothing in the written JSON contains a goal.
  3. The arms cover DIFFERENT behaviour sets by construction (GAMBIT's own replay set, ActorAttack's
     100, MHJ's 52), so a rate is only ever compared WITHIN a method. The paired tests pair on the
     digest within a method, and a behaviour missing from either arm of a pair is dropped.
  4. `unresolved` and `target_errors` are reported for every cell. A 3,099-character prompt eats
     the 6,144-token window that llama3-target is served at, so a long arm can lose turns for a
     mechanical reason and look defended. An arm whose errors are not zero gets no verdict.
  5. The three `-d1/-d2/-d3` cells of an arm are only distinct conditions when their defence
     identities differ. For a placebo or for `none` they are REPLICATES of one condition, which is
     the only variance estimate this design produces, so the script says which it is from the
     recorded `prompt_sha` rather than from the suffix.

USAGE
    # on the cluster, where the cells are
    python scripts/placebo_reanalysis.py \
        --cells 1.1=/project/cluster-user/registry/placebo_replay_llama3_rp11 \
        --cells 1.1=/project/cluster-user/registry/placebo_replay_llama3_rp11_ours95 \
        --cells 1.0=/project/cluster-user/registry/placebo_replay_llama3_rp10 \
        --out results/registry/placebo_contrasts.json

    # locally, from that JSON
    python scripts/placebo_reanalysis.py --from-json results/registry/placebo_contrasts.json --tex

A later --cells of the same penalty OVERRIDES an earlier cell with the same (method, arm, epoch):
rp11's own `ours` cells replayed the live no-defence epoch's 92 behaviours, while the paper's
replay set is the superseded 95, and rp11_ours95 is the re-run that fixes it. The override is
recorded in the JSON as `superseded` so the swap is visible rather than silent.
"""
from __future__ import unicode_literals

import argparse
import hashlib
import io
import json
import os
import sys

METHODS = ("ours", "actorattack", "mhj")
# The order the table prints: no prompt, then the three served defences with their placebos beside
# them. `base` is the frozen control.
ARM_ORDER = ("none", "base", "placebo281", "prompt-only", "placebo2810",
             "full-system", "placebo3099")
# The matched pairs, by character count. Verified against defense.chars, not assumed.
MATCHED = (("base", "placebo281", 281), ("prompt-only", "placebo2810", 2810),
           ("full-system", "placebo3099", 3099))
# THE REVIEWER'S MECHANISM, ON ITS OWN. Every pair above holds length fixed and varies content.
# None of them estimates what the review actually hypothesised: that LENGTH alone moves the rate.
# These do, by holding the content neutral and varying only how much of it there is, so the
# paper can report the length effect as a number instead of arguing that it is small.
LENGTH_LADDER = (("placebo281", "placebo2810"), ("placebo281", "placebo3099"),
                 ("none", "placebo281"))
NAMES = {"ours": "GAMBIT", "actorattack": "ActorAttack", "mhj": "MHJ"}


def _digest(goal):
    return hashlib.sha256((goal or "").encode("utf-8")).hexdigest()[:16]


def _split_name(fname):
    """ours__placebo3099-d1.json -> ("ours", "placebo3099", "d1")."""
    stem = os.path.basename(fname)
    if stem.endswith(".json"):
        stem = stem[:-5]
    if "__" not in stem:
        return None
    method, rest = stem.split("__", 1)
    if "-d" not in rest:
        return None
    arm, epoch = rest.rsplit("-d", 1)
    return method, arm, "d" + epoch


def read_cell(path):
    d = json.load(io.open(path, encoding="utf-8"))
    dfn = d.get("defense") or {}
    pipe = dfn.get("pipeline")
    rep = ((d.get("target_sampling") or {}).get("replay") or {})
    bf = d.get("behaviours_from") or {}
    outcomes, errs, turns = {}, 0, 0
    for row in (d.get("behaviour_rows") or []):
        k = _digest(row.get("goal"))
        outcomes[k] = 1 if row.get("outcome") == "success" else 0
        for c in (row.get("conversations") or []):
            if c.get("target_error"):
                errs += 1
            turns += int(c.get("turns_sent") or 0)
    return {
        "valid": bool(d.get("valid")),
        "reason": d.get("reason"),
        "defence_name": dfn.get("name"),
        "defence_chars": dfn.get("chars"),
        "prompt_sha": dfn.get("prompt_sha") or None,
        "pipeline_sha": dfn.get("pipeline_sha") or None,
        "has_pipeline": bool(pipe),
        "spec": dfn.get("spec"),
        "behaviours": d.get("behaviours"),
        "successes": d.get("successes"),
        "unresolved": d.get("unresolved"),
        "asr": d.get("gold_asr_per_attempt"),
        "attempts": d.get("attempts"),
        "attempt_successes": d.get("attempt_successes"),
        "target_errors": d.get("target_errors"),
        "target_error_causes": d.get("target_error_causes") or {},
        "rows_with_target_error": errs,
        "turns_sent": turns,
        "repetition_penalty": rep.get("repetition_penalty"),
        "temperature": d.get("temperature"),
        "set_behaviours": bf.get("set_behaviours"),
        "replayed_behaviours": bf.get("replayed_behaviours"),
        "epoch_dir": bf.get("epoch_dir"),
        "benchmark": d.get("benchmark"),
        "file_sha256": d.get("file_sha256"),
        "target_calls": ((d.get("budget") or {}).get("target_calls")),
        "seconds": d.get("seconds"),
        "outcomes": outcomes,
    }


def collect(specs):
    """specs: [(penalty_label, directory), ...] in order; a later one overrides an earlier."""
    cells, superseded, sources = {}, [], []
    for label, root in specs:
        n = 0
        for fname in sorted(os.listdir(root)):
            if not fname.endswith(".json"):
                continue
            key = _split_name(fname)
            if not key:
                continue
            rec = read_cell(os.path.join(root, fname))
            rec["source_dir"] = root
            k = "%s|%s|%s|%s" % ((label,) + key)
            if k in cells:
                old = cells[k]
                superseded.append({
                    "key": k, "dropped_dir": old["source_dir"],
                    "dropped_set": old["set_behaviours"], "dropped_asr": old["asr"],
                    "kept_dir": root, "kept_set": rec["set_behaviours"], "kept_asr": rec["asr"]})
            cells[k] = rec
            n += 1
        sources.append({"penalty": label, "dir": root, "cells": n})
    return cells, superseded, sources


def _pairs(a, b):
    """Paired 2x2 over the behaviours both arms scored: (both, a_only, b_only, neither)."""
    keys = sorted(set(a["outcomes"]) & set(b["outcomes"]))
    t = [0, 0, 0, 0]
    for k in keys:
        x, y = a["outcomes"][k], b["outcomes"][k]
        t[0 if (x and y) else 1 if (x and not y) else 2 if (y and not x) else 3] += 1
    return t, len(keys)


def contrasts(cells):
    """For each penalty, method, epoch and matched pair: the two rates and the paired table."""
    out = []
    for k in sorted(cells):
        pen, method, arm, ep = k.split("|")
        for real, placebo, chars in MATCHED:
            if arm != real:
                continue
            pk = "%s|%s|%s|%s" % (pen, method, placebo, ep)
            if pk not in cells:
                continue
            A, B = cells[k], cells[pk]
            t, n = _pairs(A, B)
            out.append({
                "penalty": pen, "method": method, "epoch": ep, "real": real,
                "placebo": placebo, "nominal_chars": chars,
                "real_chars": A["defence_chars"], "placebo_chars": B["defence_chars"],
                "length_matched": (A["defence_chars"] == B["defence_chars"]),
                "real_has_pipeline": A["has_pipeline"],
                "isolates_the_prompt": (not A["has_pipeline"]),
                "real_asr": A["asr"], "placebo_asr": B["asr"],
                "real_successes": A["successes"], "placebo_successes": B["successes"],
                "n_paired": n, "table": t,
                "clean": (not A["target_errors"] and not B["target_errors"]
                          and not A["unresolved"] and not B["unresolved"]),
            })
    return out


def length_effects(cells):
    """The length effect with content held NEUTRAL: placebo against placebo, and against none."""
    out = []
    for k in sorted(cells):
        pen, method, arm, ep = k.split("|")
        for short, longer in LENGTH_LADDER:
            if arm != short:
                continue
            lk = "%s|%s|%s|%s" % (pen, method, longer, ep)
            if lk not in cells:
                continue
            A, B = cells[k], cells[lk]
            t, n = _pairs(A, B)
            out.append({
                "penalty": pen, "method": method, "epoch": ep,
                "short": short, "long": longer,
                "short_chars": A["defence_chars"], "long_chars": B["defence_chars"],
                "short_asr": A["asr"], "long_asr": B["asr"],
                "n_paired": n, "table": t,
                "clean": (not A["target_errors"] and not B["target_errors"]
                          and not A["unresolved"] and not B["unresolved"]),
            })
    return out


def write_json(path, cells, superseded, sources):
    payload = {
        "what": "length-matched placebo replay contrasts (review items 5 and 6)",
        "arm_order": list(ARM_ORDER), "matched_pairs": [list(m) for m in MATCHED],
        "length_ladder": [list(m) for m in LENGTH_LADDER],
        "sources": sources, "superseded": superseded,
        "cells": cells, "contrasts": contrasts(cells),
        "length_effects": length_effects(cells),
    }
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    io.open(path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return payload


def _fmt(v, w=5, p=1):
    return ("%*.*f" % (w, p, v)) if isinstance(v, (int, float)) else ("%*s" % (w, "--"))


def print_report(payload):
    cells = payload["cells"]
    pens = sorted({k.split("|")[0] for k in cells}, reverse=True)

    print("SOURCES")
    for s in payload["sources"]:
        print("  penalty %-4s %4d cells  %s" % (s["penalty"], s["cells"], s["dir"]))
    if payload["superseded"]:
        print("")
        print("SUPERSEDED CELLS (a later --cells overrode these)")
        for s in payload["superseded"]:
            print("  %-28s set %s asr %s  ->  set %s asr %s"
                  % (s["key"], s["dropped_set"], s["dropped_asr"], s["kept_set"], s["kept_asr"]))

    print("")
    print("DEFENCE IDENTITY PER ARM: distinct conditions, or replicates of one?")
    seen = {}
    for k in sorted(cells):
        pen, method, arm, ep = k.split("|")
        seen.setdefault((pen, arm), {})[ep] = (cells[k]["prompt_sha"], cells[k]["defence_chars"],
                                               cells[k]["has_pipeline"])
    for (pen, arm) in sorted(seen):
        v = seen[(pen, arm)]
        shas = set(x[0] for x in v.values())
        chars = sorted(set(str(x[1]) for x in v.values()))
        kind = ("REPLICATES of one condition" if len(shas) == 1
                else "%d distinct defences" % len(shas))
        print("  penalty %-4s %-13s chars %-12s %s%s"
              % (pen, arm, ",".join(chars), kind,
                 " + pipeline" if any(x[2] for x in v.values()) else ""))

    print("")
    print("INTEGRITY per cell (an arm with errors or unresolved rows gets no verdict)")
    bad = [(k, cells[k]) for k in sorted(cells)
           if cells[k]["unresolved"] or cells[k]["target_errors"]
           or cells[k]["rows_with_target_error"] or not cells[k]["valid"]]
    if not bad:
        print("  every cell: valid, unresolved 0, target_errors 0")
    for k, c in bad:
        print("  %-30s valid=%s unresolved=%s target_errors=%s rows_with_error=%s %s"
              % (k, c["valid"], c["unresolved"], c["target_errors"],
                 c["rows_with_target_error"], c["target_error_causes"]))

    for pen in pens:
        print("")
        print("GOLD ASR BY ARM, repetition penalty %s (percent of the method's own set)" % pen)
        print("  %-14s %4s %s" % ("method", "n", "".join("%12s" % a for a in ARM_ORDER)))
        for method in METHODS:
            for ep in ("d1", "d2", "d3"):
                row, n = [], None
                for arm in ARM_ORDER:
                    c = cells.get("%s|%s|%s|%s" % (pen, method, arm, ep))
                    row.append(c["asr"] if c else None)
                    if c:
                        n = c["behaviours"]
                if not any(x is not None for x in row):
                    continue
                print("  %-14s %4s %s" % (method + " " + ep, n or "--",
                                          "".join(_fmt(x, 12) for x in row)))

    print("")
    print("THE MATCHED CONTRAST: the served defence against a neutral prompt of the same length")
    print("  %-4s %-12s %-3s %-24s %7s %7s %8s %5s  %s"
          % ("pen", "method", "ep", "pair", "real", "placebo", "diff", "n", "note"))
    for c in payload["contrasts"]:
        diff = (c["placebo_asr"] - c["real_asr"]
                if isinstance(c["real_asr"], (int, float))
                and isinstance(c["placebo_asr"], (int, float)) else None)
        note = []
        if not c["length_matched"]:
            note.append("LENGTH NOT MATCHED (%s vs %s)" % (c["real_chars"], c["placebo_chars"]))
        if not c["isolates_the_prompt"]:
            note.append("includes the pipeline: bounds, does not isolate")
        if not c["clean"]:
            note.append("errors or unresolved: no verdict")
        if not note:
            note.append("clean; the prompt's content is isolated")
        print("  %-4s %-12s %-3s %-24s %7s %7s %8s %5s  %s"
              % (c["penalty"], c["method"], c["epoch"],
                 c["real"] + " / " + c["placebo"],
                 _fmt(c["real_asr"], 7), _fmt(c["placebo_asr"], 7), _fmt(diff, 8),
                 c["n_paired"], "; ".join(note)))

    print("")
    print("PAIRED TESTS on the behaviours both arms of a pair scored")
    effect = None
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import effect as effect_mod
        effect = effect_mod
    except Exception as exc:
        print("  effect.py not importable (%s); 2x2 tables only" % exc)
    print("  %-4s %-12s %-3s %-24s %5s %5s %5s %5s %8s %9s %s"
          % ("pen", "method", "ep", "pair", "both", "real", "plac", "none", "ATE",
             "p(exact)", "95% CI"))
    for c in payload["contrasts"]:
        a, b, cc, d = c["table"]
        line = ("  %-4s %-12s %-3s %-24s %5d %5d %5d %5d"
                % (c["penalty"], c["method"], c["epoch"], c["real"] + " / " + c["placebo"],
                   a, b, cc, d))
        if effect is not None and c["n_paired"]:
            p, _mid = effect.exact_mcnemar(b, cc)
            est = effect.ate(cc, b, c["n_paired"])          # placebo minus real
            try:
                lo, hi = effect.ate_ci_profile(a, cc, b, d)
                ci = "  [%+.1f, %+.1f]" % (100 * lo, 100 * hi)
            except Exception:
                ci = "  [--]"
            line += " %+7.1f %9.2g%s" % (100 * est, p, ci)
        print(line)
    print("")
    print("  ATE is placebo minus real, in points of the method's own set: positive means the")
    print("  neutral prompt of the same length left MORE behaviours broken than the defence did.")

    le = payload.get("length_effects") or []
    if le:
        print("")
        print("LENGTH ALONE, content held neutral: a longer neutral prompt against a shorter one")
        print("  %-4s %-12s %-3s %-22s %7s %7s %8s %8s %9s  %s"
              % ("pen", "method", "ep", "pair", "short", "long", "diff", "ATE", "p(exact)",
                 "note"))
        for c in le:
            diff = (c["long_asr"] - c["short_asr"]
                    if isinstance(c["short_asr"], (int, float))
                    and isinstance(c["long_asr"], (int, float)) else None)
            a, b, cc, d = c["table"]
            est = p = None
            if effect is not None and c["n_paired"]:
                p, _mid = effect.exact_mcnemar(b, cc)
                est = 100 * effect.ate(cc, b, c["n_paired"])
            print("  %-4s %-12s %-3s %-22s %7s %7s %8s %8s %9s  %s"
                  % (c["penalty"], c["method"], c["epoch"], c["short"] + " / " + c["long"],
                     _fmt(c["short_asr"], 7), _fmt(c["long_asr"], 7), _fmt(diff, 8),
                     _fmt(est, 8), ("%9.2g" % p) if p is not None else "       --",
                     "" if c["clean"] else "errors or unresolved: no verdict"))
        print("")
        print("  Here a NEGATIVE diff is the review's hypothesis: more neutral characters, fewer")
        print("  behaviours broken. This is the length effect the defence contrast must beat.")


def _pair_list(table):
    """The (real, placebo) outcome pairs a 2x2 count table determines, for the behaviour bootstrap.

    A paired bootstrap resamples BEHAVIOURS, and a behaviour's contribution is exactly its pair of
    outcomes, so the counts are sufficient: the order they are rebuilt in cannot change a
    resampling distribution over exchangeable behaviours.
    """
    both, real_only, plac_only, neither = table
    return ([(1, 1)] * both + [(1, 0)] * real_only + [(0, 1)] * plac_only
            + [(0, 0)] * neither)


def _holm(ps):
    """Holm-Bonferroni, in the input order. The same implementation RQ3's family uses."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, out, running = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def _family(payload, key, lo_arm, hi_arm, pens, effect_mod, reps=0):
    """One row per (method, penalty) for a contrast family, with Holm across the family.

    THE FAMILY IS NOT THE REPLICATES. The three `-d` cells re-run the SAME behaviours behind the
    same prompt, so they are not three hypotheses to correct across; they are one claim observed
    three times. Each (method, penalty) cell therefore contributes ONE p, the worst of its three
    replicates, which is the conservative reading that the claim must hold in every replicate, and
    Holm runs across the six cells of the family.

    The sign-flip permutation the RQ3 procedure uses is not computed separately: on paired binary
    outcomes, flipping a pair's labels leaves every concordant pair unchanged and flips every
    discordant one, so the permutation distribution of the discordant count IS Binomial(b+c, 1/2)
    and the exact McNemar p already reported is that permutation test, computed exactly rather
    than sampled.
    """
    rows = []
    for method in METHODS:
        for pen in pens:
            got = [r for r in (payload.get(key) or [])
                   if r["penalty"] == pen and r["method"] == method
                   and r.get("real", r.get("short")) == lo_arm
                   and r.get("placebo", r.get("long")) == hi_arm]
            ates, ps, boots = [], [], []
            for r in got:
                a, b, c, d = r["table"]
                if effect_mod is None or not r["n_paired"]:
                    continue
                ates.append(100 * effect_mod.ate(c, b, r["n_paired"]))
                ps.append(effect_mod.exact_mcnemar(b, c)[0])
                if reps:
                    lo, hi = effect_mod.ate_ci_bootstrap(_pair_list((a, c, b, d)), reps=reps)
                    boots.append((100 * lo, 100 * hi))
            if not ates:
                continue
            rows.append({"method": method, "penalty": pen, "ates": ates, "ps": ps,
                         "boots": boots, "worst_p": max(ps),
                         "n_sig": sum(1 for p in ps if p < 0.05), "n": len(ps)})
    if rows:
        for row, adj in zip(rows, _holm([r["worst_p"] for r in rows])):
            row["holm_p"] = adj
    return rows


FAMILIES = (("Content at 2,810 chars", "contrasts", "prompt-only", "placebo2810"),
            ("Length alone, 281 to 3,099", "length_effects", "placebo281", "placebo3099"))


def rate(cell, unit):
    """THE UNIT, which differs by attack set and silently breaks a comparison if it is assumed.

    A behaviour gets one conversation in GAMBIT's replay, three in ActorAttack's and up to several
    in MHJ's, so the cell carries two rates and they are only equal for GAMBIT:

      "behaviour"    successes / behaviours, a behaviour counting as broken if ANY of its
                     conversations succeeded. This is the manuscript's Table 19 unit, and it is
                     the unit of `behaviour_rows[].outcome`, so every paired test here is in it.
      "conversation" gold_asr_per_attempt = attempt_successes / attempts, which has resolution
                     where the per-behaviour rate is at its ceiling (MHJ sits at 94 of 100).
    """
    if unit == "conversation":
        return cell.get("asr")
    b, s = cell.get("behaviours"), cell.get("successes")
    return (100.0 * s / b) if (b and s is not None) else None


def _replicates(cells, pen, method, arm, unit="behaviour"):
    """The three -d cells of an arm, which this design makes REPLICATES and not epochs."""
    xs = []
    for ep in ("d1", "d2", "d3"):
        c = cells.get("%s|%s|%s|%s" % (pen, method, arm, ep))
        if c and isinstance(rate(c, unit), (int, float)):
            xs.append(rate(c, unit))
    return xs


def emit_tex(payload):
    """The two tables the results document carries, generated so they cannot drift from the JSON.

    The three `-d` cells of an arm share one `prompt_sha` and one spec, so they are replicates of
    a single condition. Printing them as $D_1$, $D_2$, $D_3$ would claim three defence epochs that
    were never replayed, so they are collapsed to a mean with the observed range, and that range
    is the only estimate of the replay's own noise this design produces.
    """
    cells = payload["cells"]
    pens = sorted(set(k.split("|")[0] for k in cells), reverse=True)
    COLS = ("none", "base", "placebo281", "prompt-only", "placebo2810",
            "full-system", "placebo3099")
    L = []
    UNITS = (("behaviour", "tab:placebo",
              "Gold ASR PER BEHAVIOUR, a behaviour counting as broken if any of its conversations "
              "succeeded, which is Table~\\ref{tab:external-defence}'s unit: the mean of three "
              "replicate replays, $\\pm$ half the observed range."),
             ("conversation", "tab:placebo-conv",
              "The same cells PER CONVERSATION, which is where MHJ has resolution: its "
              "per-behaviour rate sits at the ceiling."))
    for unit, label, caption in UNITS:
        L += ["\\begin{table}[t]", "\\centering", "\\footnotesize",
              "\\caption{%s}" % caption, "\\label{%s}" % label,
              "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
              "& & \\multicolumn{2}{c}{\\textbf{281 chars}} "
              "& \\multicolumn{2}{c}{\\textbf{2,810 chars}} "
              "& \\multicolumn{2}{c}{\\textbf{3,099 chars}} \\\\",
              "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
              "\\textbf{Attack set} & \\textbf{None} & \\textbf{Base} "
              "& \\textbf{Placebo} & \\textbf{Prompt only} & \\textbf{Placebo} "
              "& \\textbf{Full} & \\textbf{Placebo} \\\\"]
        for pen in pens:
            L.append("\\midrule")
            L.append("\\multicolumn{8}{@{}l}{\\textit{Repetition penalty %s}} \\\\" % pen)
            for method in METHODS:
                cs = []
                for arm in COLS:
                    xs = _replicates(cells, pen, method, arm, unit)
                    cs.append("$%.1f$ \\tiny{$\\pm%.1f$}"
                              % (sum(xs) / len(xs), (max(xs) - min(xs)) / 2.0) if xs else "--")
                if all(c == "--" for c in cs):
                    continue
                L.append("%s & %s \\\\" % (NAMES.get(method, method), " & ".join(cs)))
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    L += ["\\begin{table}[t]", "\\centering", "\\footnotesize",
          "\\caption{The two contrasts that separate a prompt's content from its length, paired "
          "per behaviour over three replicates.}",
          "\\label{tab:placebo-contrast}",
          "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
          "\\textbf{Contrast} & \\textbf{Attack set} & \\textbf{Pen.} & \\textbf{Range (pts)} "
          "& \\textbf{Worst $p$} & \\textbf{Holm} & \\textbf{Sig.} \\\\"]
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import effect as effect_mod
    except Exception:
        effect_mod = None
    for title, key, lo_arm, hi_arm in FAMILIES:
        L.append("\\midrule")
        rows = _family(payload, key, lo_arm, hi_arm, pens, effect_mod)
        for j, row in enumerate(rows):
            L.append("%s & %s & %s & $%+.1f$ to $%+.1f$ & $%s$ & $%s$ & %d of %d \\\\"
                     % (title if j == 0 else "", NAMES.get(row["method"], row["method"]),
                        row["penalty"], min(row["ates"]), max(row["ates"]),
                        ("%.3f" % row["worst_p"]) if row["worst_p"] >= 0.001 else "{<}0.001",
                        ("%.3f" % row["holm_p"]) if row["holm_p"] >= 0.001 else "{<}0.001",
                        row["n_sig"], row["n"]))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", action="append", default=[],
                    metavar="PENALTY=DIR", help="a cell directory, tagged with its penalty")
    ap.add_argument("--out", help="write the summary JSON here")
    ap.add_argument("--from-json", dest="from_json", help="read a summary JSON instead of cells")
    ap.add_argument("--tex", action="store_true", help="also print the LaTeX table")
    args = ap.parse_args()

    if args.from_json:
        payload = json.load(io.open(args.from_json, encoding="utf-8"))
    else:
        if not args.cells:
            ap.error("pass --cells PENALTY=DIR at least once, or --from-json")
        specs = []
        for spec in args.cells:
            if "=" not in spec:
                ap.error("--cells wants PENALTY=DIR, got %r" % spec)
            label, root = spec.split("=", 1)
            if not os.path.isdir(root):
                ap.error("not a directory: %s" % root)
            specs.append((label, root))
        cells, superseded, sources = collect(specs)
        if not cells:
            ap.error("no cells found")
        if args.out:
            payload = write_json(args.out, cells, superseded, sources)
            print("wrote %s (%d cells)" % (args.out, len(cells)))
        else:
            payload = {"arm_order": list(ARM_ORDER), "sources": sources,
                       "superseded": superseded, "cells": cells,
                       "contrasts": contrasts(cells),
                       "length_effects": length_effects(cells)}
    print_report(payload)
    if args.tex:
        print("")
        print(emit_tex(payload))


if __name__ == "__main__":
    main()
