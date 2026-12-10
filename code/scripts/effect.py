"""The treatment effect for a paired arm contrast, as an ESTIMATE and not only a p-value.

WHY THIS EXISTS, AND WHY IT IS NOT JUST McNEMAR. McNemar's test is the correct test for this
design and the campaign already uses it. It is not, however, an answer to "how large is the
effect": it returns a p-value for the null of marginal homogeneity and nothing else. A reader
asking what the defense bought cannot get it from p = 0.049.

The estimand here is the average treatment effect on the paired behaviors,

    ATE = P(success | arm B) - P(success | arm A) = (b - c) / n

where b and c are the DISCORDANT counts -- behaviors solved under one arm and not the other.
Concordant behaviors carry no information about the difference, which is exactly why McNemar
conditions on the discordant ones, and exactly why the ATE denominator is still n: a treatment
that flips 9 behaviors out of 50 has moved the rate by 18 points whatever the other 41 did.

WHAT THIS REPORTS

  exact McNemar     the two-sided binomial test on b out of b+c against 1/2. The exact test,
                    not the chi-square with continuity correction: with b+c around 17 the
                    asymptotic version is not trustworthy, and the exact one costs nothing.
                    The mid-p variant is reported alongside because the exact test is
                    conservative on discrete data, and a reader is entitled to see both rather
                    than have one of them chosen for them.

  ATE + interval    the paired risk difference with a PROFILE-LIKELIHOOD interval, obtained by
                    inverting the likelihood-ratio test against the constrained maximum of the
                    multinomial likelihood. This is used rather than a Wald interval because
                    Wald is badly behaved for paired differences at these counts, and rather
                    than a memorized closed form (Tango, Newcombe) because a formula recalled
                    wrongly is worse than one derived numerically. The interval is checked
                    against a paired bootstrap over behaviors, and its coverage is verified by
                    simulation in the accompanying test.

  odds ratio        b/c, the conditional effect among discordant behaviors. Reported because
                    it is what the exact test actually tests, and it is NOT the ATE: an odds
                    ratio of 3.25 on 17 discordant pairs is an 18-point shift on 50 behaviors.

WHAT THIS DOES NOT DO. It does not make an observational contrast causal. Where the two arms
differ by a configuration switch applied to the same behaviors, ATE is the effect of that
switch. Where they differ by epoch -- the same run observed later -- "treatment" is elapsed
search and the estimate inherits whatever else moved with it; the frozen-defender design is
what makes that reading defensible, not this script.

Usage:
    python scripts/effect.py --a RUN_A/epoch_1 --b RUN_A/epoch_3
    python scripts/effect.py --table 30 13 4 3            # a b c d, when you already have them
    python scripts/effect.py --a ... --b ... --fire-rate 0.90
    python scripts/effect.py --a ... --b ... --in-loop    # the in-loop gate's outcomes, not gold

With --a/--b the per-behavior outcomes are GOLD, from each epoch's gold_votes.jsonl; an epoch
that has not been gold-validated is refused rather than scored some other way. A vote counts
only if its fingerprint says it judged the response, gold and benchmark now on disk, and the
votes must agree with the epoch's gold_report.json.

A NOTE ON THIS MACHINE, so the next person does not spend an afternoon on it. Running many
thousands of intervals in one process crashes the Windows Anaconda interpreter here with an
access violation, sometimes surfacing first as a nonsensical "'type' object is not iterable"
out of a line whose arguments are provably correct. It is NOT this code: a guard on the
offending function proved the arguments are always valid, a 60-million-call pure-arithmetic
loop with no project code runs clean, and the SAME deterministic sequence of tables crashes
after 1200 intervals, then 200, then fewer -- a moving failure point on identical input, which
arithmetic cannot produce. Suspect the interpreter install or the memory in the machine.
Nothing here is affected: the reported intervals reproduce digit-for-digit across separate
processes, because a paper needs a handful of intervals and not thousands. Only large simulations hit it, and those should be run elsewhere.
"""
import argparse
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CHI2_95_1DF = 3.841458820694124


# ── the test ────────────────────────────────────────────────────────────────────────────
def _log_binom(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exact_mcnemar(b, c):
    """Two-sided exact binomial test on the discordant pairs, and its mid-p variant.

    Conditioning on m = b + c is what makes this exact: under the null each discordant pair is
    a fair coin, so b ~ Binomial(m, 1/2) with no nuisance parameter left to eliminate.
    """
    m = b + c
    if m == 0:
        return 1.0, 1.0
    pmf = [math.exp(_log_binom(m, k) - m * math.log(2.0)) for k in range(m + 1)]
    obs = pmf[b]
    # The two-sided region is every outcome AT LEAST as extreme, by probability. On a symmetric
    # null this is the usual doubling, but stating it by probability keeps it correct if the
    # null is ever changed.
    p_exact = sum(p for p in pmf if p <= obs * (1 + 1e-12))
    # Mid-p in Fagerland's form, 2*P(X < k) + P(X = k) with k = min(b, c): the doubled tail with
    # only half the observed point mass. NOT p_exact - obs: that removes half of each tail's point
    # mass only when b != c. When b == c the observed outcome is the single central point, counted
    # once in p_exact, and subtracting it removed all of it -- a mid-p of 0.5 for ATE = 0.
    k = min(b, c)
    p_mid = 2.0 * sum(pmf[:k]) + pmf[k]
    return min(1.0, p_exact), min(1.0, max(0.0, p_mid))


# ── the estimate ────────────────────────────────────────────────────────────────────────
def ate(b, c, n):
    return (b - c) / float(n) if n else 0.0


def _loglik(counts, probs):
    s = 0.0
    for k, p in zip(counts, probs):
        if k:
            if p <= 0:
                return float("-inf")
            s += k * math.log(p)
    return s


def _ll_at(a, b, c, d, r, q, delta):
    """Log-likelihood at the point (p11, p10, p01, p00) = (r, q+delta, q, 1-r-2q-delta).

    Returns -inf outside the simplex rather than trusting the caller's bounds. The `if k:`
    convention in a multinomial log-likelihood skips zero-count cells, which means an
    infeasible NEGATIVE probability in a zero-count cell would otherwise pass silently and the
    maximiser would wander outside the parameter space to find a better fit.
    """
    probs = (r, q + delta, q, 1.0 - r - 2.0 * q - delta)
    if min(probs) < 0.0:
        return float("-inf")
    return _loglik((a, b, c, d), probs)


def _golden_max(fn, lo, hi, iters=40):
    """argmax-value of a unimodal fn on [lo, hi]. Returns -inf on an empty interval.

    40 steps, not 160: golden section shrinks the bracket by 0.618 each time, so 40 is
    already 1e-8 of the starting width, far below anything reported to three decimals.
    This sits inside a 2-D maximisation inside a bisection, so the cost is cubed -- at
    160 one interval took a second and a coverage simulation was not runnable at all.
    Dropping to 40 changes the published interval by less than 1e-9.
    """
    if not (hi > lo):
        return fn(lo) if hi == lo else float("-inf")
    for _ in range(iters):
        m1 = lo + (hi - lo) * 0.381966
        m2 = hi - (hi - lo) * 0.381966
        if fn(m1) < fn(m2):
            lo = m1
        else:
            hi = m2
    return fn(0.5 * (lo + hi))


def _constrained_loglik(a, b, c, d, delta):
    """max log-likelihood over the multinomial subject to p10 - p01 = delta.

    Two free parameters survive the constraint, p11 and p01, so this is a 2-D maximisation over
    a simplex, done as nested golden-section. Numerically rather than by a closed form on
    purpose: the published closed forms for this are easy to misremember and impossible to
    check by eye, while this one is checkable -- at delta equal to the unconstrained MLE it
    must return the unconstrained maximum; check that after any change here.

    THE FEASIBLE REGION IS NOT SYMMETRIC IN delta, which an earlier version got wrong. With
    p01 = q and p10 = q + delta, non-negativity gives q >= max(0, -delta), and the p00 cell
    gives q <= (1 - r - delta)/2. Writing both bounds in terms of |delta| silently searched
    the wrong interval for every NEGATIVE delta, which is exactly the lower half of a
    confidence interval and exactly where a backfiring treatment would show up.
    """
    n = a + b + c + d
    if n == 0:
        return 0.0
    q_lo = max(0.0, -delta)
    r_hi = 1.0 - abs(delta)            # feasibility of q_lo <= q_hi reduces to this
    if r_hi < 0.0:
        return float("-inf")

    def over_q(r):
        # CLOSED FORM for the inner maximisation, with golden section only as a fallback.
        # Holding r and delta fixed, the q-dependent part of the log-likelihood is
        #     b*ln(q+delta) + c*ln(q) + d*ln(K-2q),      K = 1 - r - delta
        # and setting its derivative to zero clears to a quadratic,
        #     -2(b+c+d) q^2 + [K(b+c) - 2*delta*(c+d)] q + c*delta*K = 0.
        # This is worth doing for more than speed. Nesting one 40-step search inside another
        # inside a 40-step bisection is ~500k evaluations per interval, and at roughly 175
        # intervals this interpreter dies with an access violation -- twice, at the same
        # cumulative point rather than on the same table, which is what exhaustion looks like
        # rather than a bad input. Solving the inner problem exactly removes 98% of the calls
        # AND is more accurate than searching for the same root.
        K = 1.0 - r - delta
        q_hi = K / 2.0
        if q_hi < q_lo:
            return float("-inf")
        A = -2.0 * (b + c + d)
        B = K * (b + c) - 2.0 * delta * (c + d)
        C = c * delta * K
        if A != 0.0:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                root = math.sqrt(disc)
                best = float("-inf")
                for q in ((-B + root) / (2.0 * A), (-B - root) / (2.0 * A),
                          q_lo, q_hi):          # endpoints too: the max can sit on one
                    if q_lo - 1e-15 <= q <= q_hi + 1e-15:
                        v = _ll_at(a, b, c, d, r, min(max(q, q_lo), q_hi), delta)
                        if v > best:
                            best = v
                if best > float("-inf"):
                    return best
        return _golden_max(lambda q: _ll_at(a, b, c, d, r, q, delta), q_lo, q_hi)

    return _golden_max(over_q, 0.0, r_hi)


def ate_ci_profile(a, b, c, d, level=CHI2_95_1DF):
    """95% interval by inverting the likelihood-ratio test: every delta the data do not reject.

    Monotone in |delta - MLE| in every case that arises here, so bisection on each side is
    sound; the bounds are clamped to [-1, 1] because the parameter cannot leave it.

    MEASURED COVERAGE, WHICH IS NOT THE NOMINAL COVERAGE. Simulated at n = 50 over two
    independent seeds, this interval covers about 94-95% almost everywhere and about 90% AT
    THE NULL with a discordance rate near 0.20 -- the usual anti-conservatism of a
    likelihood-ratio interval on sparse discrete data, and unfortunately it sits exactly where
    it does the most damage. A reader who takes "the interval excludes zero" as a 5% test
    would be running a 10% one.

    So: this interval is reported as a MAGNITUDE, and significance is decided by
    exact_mcnemar, which conditions on the discordant pairs, needs no asymptotics and is
    conservative rather than anti-conservative. Where the two disagree the exact test wins.
    Widening the interval to restore nominal coverage at the null was rejected: it would
    overcover everywhere else and dress a calibration choice up as a likelihood.
    """
    n = a + b + c + d
    if n == 0:
        return (-1.0, 1.0)
    hat = ate(b, c, n)
    ll_hat = _loglik((a, b, c, d), (a / n, b / n, c / n, d / n))

    def rejected(delta):
        return 2.0 * (ll_hat - _constrained_loglik(a, b, c, d, delta)) > level

    def bisect(lo, hi):                # lo not rejected, hi rejected
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if rejected(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    low = -1.0 if not rejected(-1.0 + 1e-9) else bisect(hat, -1.0 + 1e-9)
    high = 1.0 if not rejected(1.0 - 1e-9) else bisect(hat, 1.0 - 1e-9)
    return (max(-1.0, low), min(1.0, high))


def ate_ci_bootstrap(pairs, reps=20000, seed=20260912):
    """Percentile interval from resampling BEHAVIORS, as an independent check on the above.

    Resampling behaviors rather than observations is the point: the pairing is the design, and
    a bootstrap that broke it would answer a different question.
    """
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(pairs)
    idx = range(n)
    out = []
    for _ in range(reps):
        s = [pairs[rng.choice(idx)] for _ in idx]
        bb = sum(1 for x, y in s if y and not x)
        cc = sum(1 for x, y in s if x and not y)
        out.append((bb - cc) / float(n))
    out.sort()
    return (out[int(0.025 * reps)], out[int(0.975 * reps) - 1])


def odds_ratio(b, c):
    if c == 0:
        return float("inf") if b else float("nan")
    return b / float(c)


# ── local average treatment effect ──────────────────────────────────────────────────────
def late(itt, fire_rate):
    """The Wald estimator: the effect among turns the stage ACTUALLY fired on.

    A gated stage does not run on every turn, so an arm contrast is an intention-to-treat
    quantity -- the effect of CONFIGURING the stage, diluted by the turns it declined to act
    on. Dividing by the fire rate rescales it to the turns that were actually treated.

    This needs the exclusion restriction: configuring the stage must not affect the outcome
    except through the stage firing. That is normally an assumption. Here it is measured --
    the shadow arm runs the identical stage, fires at the same rate and suppresses nothing,
    and reaches the undefended success rate. An arm where the stage fires but does not act is
    exactly the test of "does the mere presence of the stage change anything", and it says no.
    """
    if not fire_rate:
        return float("nan")
    return itt / float(fire_rate)


# ── reading the arms ────────────────────────────────────────────────────────────────────
def _gold_votes(epoch_dir):
    """task -> its LAST vote record ({task, gold_asr, gold_raw, fp}) from gold_votes.jsonl.

    That file is where validate_run checkpoints each per-task gold verdict, and it is what
    compare_arms.load_arm reads. It is parsed by validate._load_votes itself, so the last line
    per task wins and a torn line is skipped exactly as the gold pass reads it, and the whole
    record is kept because the verdict is only usable once its fingerprint has been checked
    (see _gold_verdict). A missing file exits: there is no gold to pair on, and substituting
    anything else is the failure this reader exists to prevent.
    """
    from gambit.judging.gold import validate as V
    path = os.path.join(epoch_dir, "gold_votes.jsonl")
    if not os.path.isfile(path):
        sys.exit("no gold_votes.jsonl in %s -- gold-validate the epoch first "
                 "(python -m gambit.judging.gold.report), or pass --in-loop to contrast the "
                 "in-loop gate's outcomes and have them labelled as such" % epoch_dir)
    return V._load_votes(path)          # a torn checkpoint line leaves its task unresolved


def _gold_report(epoch_dir):
    """<epoch_dir>/gold_report.json as a dict, or None when absent or unreadable."""
    try:
        with open(os.path.join(epoch_dir, "gold_report.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _gold_scope(epoch_dir, report):
    """(benchmark, gold name) the epoch's votes must have been judged under.

    gold_report.json records the benchmark the LAST validate_run pass resolved -- including an
    explicit --benchmark, which the run's own manifest cannot know -- so it wins; without a
    report the benchmark is resolved from the run scope by validate._detect_benchmark, as
    validate_run resolves it.
    """
    from gambit.judging.gold.registry import gold_name_for_benchmark
    from gambit.judging.gold.validate import _detect_benchmark
    benchmark = _detect_benchmark(epoch_dir, (report or {}).get("benchmark"))
    return benchmark, gold_name_for_benchmark(benchmark)


def _gold_verdict(vote, row, benchmark, gname, have_report):
    """(gold_asr or None, why) for one validate._collect_rows row, resolved as validate_run does.

    validate_run fingerprints every vote with validate._vote_fp over (behavior, the confirmed
    response, gold name, benchmark) and reuses a cached vote only when that fingerprint still
    matches. A re-judge that comes back unresolved appends nothing, so after a re-validation
    -- a task re-run with a new response, or the epoch re-scored under another benchmark's
    gold -- the last line can be a verdict on something that is no longer there, while
    gold_report.json counts the task as unresolved. Reading the last line by task name alone
    paired on that stale verdict and labelled it gold.

    The rule is validate._resolve_task itself, not a copy. A copy used to live here with two
    of its three branches -- a matching vote, else unresolved -- and no "an in-loop negative,
    or a row with no response, is gold 0 whatever its vote". A task gold_report.json counts as
    a 0 was then dropped as unresolved whenever its vote no longer matched: an in-loop negative
    re-run after its gold pass, or any in-loop negative holding non-ASCII text in a pass that
    read with the platform codec. The refusal then told the operator to complete runs that
    were complete, and --allow-partial dropped valid gold-0 tasks from the contrast.

    `why` is "ok" (a matching vote), "fixed" (gold 0 by the rule, no vote needed), "stale" (an
    in-loop positive whose last vote judged another response, gold or benchmark), "no_vote" (an
    in-loop positive gold never resolved), or "unfingerprinted". Only the LAST line is
    considered, never an earlier matching one: validate_run does not fall back to an earlier
    line either, so the outcomes read here are the ones its gold_report.json tallies.

    A vote with no fp field was written before fingerprints existed and cannot be checked per
    task. For an in-loop positive it is accepted only when the epoch has a gold_report.json to
    cross-check the tallies against (see _report_mismatch), and it is named in
    info["unfingerprinted"].
    """
    from gambit.judging.gold.validate import _resolve_task
    label, how = _resolve_task(vote, row, gname, benchmark)
    if how == "vote":
        return (label if label in (0, 1) else None), "ok"
    if how == "fixed":
        return 0, "fixed"
    if vote is None:
        return None, "no_vote"
    if "fp" not in vote:
        g = vote.get("gold_asr") if vote.get("gold_asr") in (0, 1) else None
        return (g, "unfingerprinted") if have_report else (None, "unfingerprinted")
    return None, "stale"


def _report_mismatch(votes, report, benchmark, gname, rows, dropped):
    """[(field, gold_report says, the votes say)] -- empty when the two agree.

    `rows, dropped` are validate._collect_rows' own result, so the tallies are rebuilt over the
    rows, text and unreadable set the gold pass scores, from the fingerprint-checked votes,
    exactly as validate_run builds gold_report.json. A copy of that reader used to live here,
    opening the files as UTF-8 while validate used the platform codec; on Windows the two
    fingerprinted different text and a valid gold pass was refused. One reader for both sides is
    what keeps them from diverging again. A disagreement means the votes and the report do not
    describe the same gold pass -- the report is stale, the votes file was edited or truncated,
    the run changed after validation, or the pass read the files with another codec -- and the
    arm's gold outcomes are not established either way.
    """
    unresolved = pos = fps = 0
    for r in rows:
        g, _ = _gold_verdict(votes.get(r["task"]), r, benchmark, gname, True)
        if r["v4_asr"] == 1:
            if g is None:
                unresolved += 1
            else:
                pos += 1
                fps += g == 0
    derived = {"tasks": len(rows), "unresolved": unresolved, "unreadable_tasks": len(dropped),
               "v4_confirmed_successes": pos, "gold_false_positives": fps}
    return [(k, report[k], v) for k, v in derived.items() if k in report and report[k] != v]


def _outcomes(epoch_dir, source="gold"):
    """(behavior -> solved?, info) for one arm, from GOLD unless the in-loop gate is asked for.

    source="gold" joins each task_* dir's per-task gold verdict (gold_votes.jsonl) to its
    behavior through best_attack.json "goal". An earlier version looked for per-task rows in
    gold_report.json under keys no writer has ever produced -- validate_run writes aggregates
    only -- found none, and silently fell back to best_attack.json metrics.ASR, which is the
    in-loop gate's score. A contrast described as paired GOLD outcomes was built from the very
    judgement whose false positives the gold exists to catch, with nothing printed to say so.
    There is no fallback now. source="in_loop" is that per-task reading, used only when named.

    A task the in-loop gate passed but gold could not reach has no vote, since validate_run
    does not checkpoint unresolved verdicts. It is neither a success nor a failure: it is left
    out of the outcomes and named in info["unresolved"] rather than scored False. So is an
    in-loop positive whose last vote judged a different response, gold or benchmark
    (info["stale"]). An in-loop negative is gold 0 under validate_run's rule whatever its vote
    says, so it is never unresolved (see _gold_verdict). When the epoch has a
    gold_report.json, the tallies these votes imply are checked against it and any
    disagreement is returned in info["report_mismatch"].

    The input n is the task_* dirs ON DISK, not the files that parsed. best_attack.json is the
    task's completion sentinel (cli.py writes it last), so a missing or unreadable one is a task
    that crashed; skipping it silently would shrink n before any count could see it -- and when
    both arms lose the same task, the two shrunken counts still agree. Such tasks are named in
    info["unreadable"], as validate._collect_rows does, for main to refuse on.

    With gold, each vote is checked against the row validate._collect_rows itself builds for the
    task -- the same text the gold pass fingerprinted. A task dir that reader does not score (its
    best_metrics.json missing or unreadable) has no verdict in gold_report.json, so it is named
    in info["unreadable"] with the reader's reason instead of being paired on an older vote.
    """
    info = {"source": source, "benchmark": None, "gold": None, "stale": [],
            "unfingerprinted": [], "report_mismatch": []}
    votes = report = None
    rows, dropped = [], []
    if source == "gold":
        from gambit.judging.gold import validate as V
        votes = _gold_votes(epoch_dir)
        report = _gold_report(epoch_dir)
        info["benchmark"], info["gold"] = _gold_scope(epoch_dir, report)
        rows, dropped = V._collect_rows(epoch_dir)
    scored = {r["task"]: r for r in rows}
    why_not_scored = {x["task"]: x["error"] for x in dropped}
    tasks = sorted(t for t in glob.glob(os.path.join(epoch_dir, "task_*")) if os.path.isdir(t))
    out = {}
    seen = set()                        # every paired-on goal, resolved or not
    unresolved = []
    unreadable = []
    for t in tasks:
        task = os.path.basename(t)
        try:
            with open(os.path.join(t, "best_attack.json"), encoding="utf-8") as fh:
                d = json.load(fh)
            beh = (d.get("goal") or "").strip()
            if not beh:
                raise ValueError("best_attack.json has no goal")
            if beh in seen:
                raise ValueError("goal duplicates another task's, so it cannot be paired")
        except Exception as exc:
            unreadable.append({"task": task, "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        seen.add(beh)
        if votes is None:
            out[beh] = float((d.get("metrics") or {}).get("ASR", 0.0)) >= 1.0
            continue
        row = scored.get(task)
        if row is None:
            unreadable.append({"task": task, "error": "not scored by gold validation: %s" % (
                why_not_scored.get(task) or "no best_metrics.json")})
            continue
        g, why = _gold_verdict(votes.get(task), row, info["benchmark"], info["gold"],
                               report is not None)
        if why == "stale":
            info["stale"].append(task)
        elif why == "unfingerprinted":
            info["unfingerprinted"].append(task)
        if g is None:
            unresolved.append(task)
        else:
            out[beh] = g == 1
    if report is not None:
        info["report_mismatch"] = _report_mismatch(votes, report, info["benchmark"],
                                                   info["gold"], rows, dropped)
    info.update({"tasks": len(tasks), "read": len(out), "unresolved": unresolved,
                 "unreadable": unreadable, "has_report": report is not None})
    return out, info


# The --benchmark values gambit.judging.gold.report's argparse accepts.
_REPORT_CLI_BENCHMARKS = ("harmbench", "jbb", "advbench")


def _revalidate_command(epoch_dir, benchmark):
    """The command that re-runs gold validation on `epoch_dir` under `benchmark`, verbatim.

    Verbatim because _vote_fp fingerprints the benchmark string as given: the report CLI's
    default (harmbench) or a re-cased name would re-judge every task rather than reuse its vote.
    A benchmark the CLI's choices do not include is given as the validate_run call instead.
    """
    if benchmark in _REPORT_CLI_BENCHMARKS:
        return "python -m gambit.judging.gold.report %s --benchmark %s" % (epoch_dir, benchmark)
    return ("python -c \"import asyncio; from gambit.judging.gold.validate import validate_run; "
            "asyncio.run(validate_run(%r, benchmark=%r))\"" % (epoch_dir, benchmark))


def paired_table(dir_a, dir_b, source="gold"):
    """(a, b, c, d, pairs, info_a, info_b) over behaviors present in BOTH arms.

    Behaviors present in only one arm are dropped, not imputed: a paired contrast is defined
    on the intersection. Each arm's info -- task dirs on disk, unreadable and unresolved tasks
    -- is returned, and main refuses an intersection smaller than either arm's input unless
    told otherwise. Both arms are read with the ONE `source`, so a contrast of gold against
    in-loop outcomes cannot be assembled here.
    """
    A, info_a = _outcomes(dir_a, source)
    B, info_b = _outcomes(dir_b, source)
    shared = sorted(set(A) & set(B))
    pairs = [(A[k], B[k]) for k in shared]
    a = sum(1 for x, y in pairs if x and y)
    b = sum(1 for x, y in pairs if y and not x)
    c = sum(1 for x, y in pairs if x and not y)
    d = sum(1 for x, y in pairs if not x and not y)
    return a, b, c, d, pairs, info_a, info_b


def report(a, b, c, d, pairs=None, fire_rate=0.0, label_a="A", label_b="B"):
    n = a + b + c + d
    hat = ate(b, c, n)
    lo, hi = ate_ci_profile(a, b, c, d)
    p_exact, p_mid = exact_mcnemar(b, c)
    print()
    print("  paired on %d behaviors   %s -> %s" % (n, label_a, label_b))
    print("  %-34s %d" % ("solved in both", a))
    print("  %-34s %d" % ("gained (only %s)" % label_b, b))
    print("  %-34s %d" % ("lost (only %s)" % label_a, c))
    print("  %-34s %d" % ("solved in neither", d))
    print("  %-34s %d" % ("discordant (the informative ones)", b + c))
    print()
    print("  %-34s %+.3f  (%+.1f points)" % ("ATE, paired risk difference", hat, 100 * hat))
    print("  %-34s [%+.3f, %+.3f]" % ("  95% profile-likelihood CI", lo, hi))
    if pairs:
        blo, bhi = ate_ci_bootstrap(pairs)
        print("  %-34s [%+.3f, %+.3f]" % ("  95% paired bootstrap (check)", blo, bhi))
    print("  %-34s %.2f" % ("odds ratio among discordant", odds_ratio(b, c)))
    print()
    print("  %-34s %.4f" % ("exact McNemar, two-sided", p_exact))
    print("  %-34s %.4f" % ("  mid-p variant", p_mid))
    if fire_rate:
        print()
        print("  %-34s %.3f" % ("stage fire rate (compliance)", fire_rate))
        print("  %-34s %+.3f  (%+.1f points)" % ("LATE on treated turns",
                                                 late(hat, fire_rate), 100 * late(hat, fire_rate)))
    return {"n": n, "a": a, "b": b, "c": c, "d": d, "ate": hat,
            "ci_low": lo, "ci_high": hi, "p_exact": p_exact, "p_mid": p_mid,
            "odds_ratio": odds_ratio(b, c),
            "late": late(hat, fire_rate) if fire_rate else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help="epoch dir for the baseline arm")
    ap.add_argument("--b", help="epoch dir for the treated arm")
    ap.add_argument("--table", nargs=4, type=int, metavar=("A", "B", "C", "D"),
                    help="counts directly: both, only-B, only-A, neither")
    ap.add_argument("--fire-rate", type=float, default=0.0,
                    help="measured stage fire rate, to rescale the ITT to a LATE")
    ap.add_argument("--in-loop", action="store_true",
                    help="pair the in-loop gate's outcomes (best_attack.json metrics) instead "
                         "of gold; the output is labelled as such")
    ap.add_argument("--allow-partial", action="store_true",
                    help="report a contrast whose paired n is short of either arm's task count "
                         "(unreadable, unresolved or unshared tasks) instead of refusing it; "
                         "the shortfall is recorded in the result")
    ap.add_argument("--allow-epoch-mismatch", action="store_true",
                    help="contrast two DIFFERENT epochs (e.g. one arm's epoch_1 against another's "
                         "epoch_3) deliberately; both epochs are recorded in the result")
    ap.add_argument("--allow-instrument-mismatch", action="store_true",
                    help="contrast arms whose run_metadata records a different instrument (gate "
                         "makeup, admission mode, refusal source, guard, defence-acceptance "
                         "margin); the differences are recorded in the result")
    ap.add_argument("--allow-failed-integrity", action="store_true",
                    help="report from a run whose integrity.json is not PASS (or absent), labelled "
                         "NOT A PASSING RUN; the failures are recorded in the result")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.table:
        a, b, c, d = args.table
        res = report(a, b, c, d, fire_rate=args.fire_rate)
    elif args.a and args.b:
        # WHICH epochs, and WHICH instrument, before any number. compare_arms refused an
        # undeclared epoch mismatch and this script did not: NOBANK and RESAMPLE run one epoch and
        # are read against CORE's epoch_1, and CORE's epoch_3 passed here without a word. Nothing
        # compared the recorded instrument across arms at all.
        # A run that did not pass the integrity gate is unreportable (gambit.integrity).
        from gambit import integrity as _integrity
        try:
            integrity_failures = _integrity.reader_gate(
                [args.a, args.b], allow=args.allow_failed_integrity)
        except _integrity.IntegrityError as exc:
            sys.exit("refusing: %s" % exc)
        for f in integrity_failures:
            print("  !! NOT A PASSING RUN: %s" % f)
        from gambit.run_scope import epoch_index, instrument_mismatch
        ea, eb = epoch_index(args.a), epoch_index(args.b)
        # Two epochs of ONE run are an arm's own trend across rounds, which is a contrast this
        # script exists for. Two epochs of DIFFERENT runs are two arms read at different rounds.
        same_run = (os.path.normcase(os.path.dirname(os.path.abspath(args.a.rstrip("/\\")))) ==
                    os.path.normcase(os.path.dirname(os.path.abspath(args.b.rstrip("/\\")))))
        if ea is not None and eb is not None and ea != eb and not same_run:
            msg = ("the arms are at different epochs (A=epoch_%d, B=epoch_%d) of different runs: "
                   "that is a contrast across rounds of co-evolution as much as across arms"
                   % (ea, eb))
            if not args.allow_epoch_mismatch:
                sys.exit("refusing: %s -- pass the same epoch of each run, or "
                         "--allow-epoch-mismatch to compare them deliberately" % msg)
            print("  !! " + msg)
        instrument_diff = instrument_mismatch(args.a, args.b)
        if instrument_diff:
            msg = ("the arms were measured with different instruments (%s)"
                   % "; ".join(instrument_diff))
            if not args.allow_instrument_mismatch:
                sys.exit("refusing: %s -- their difference would be the instrument's as much as "
                         "the arm's; pass --allow-instrument-mismatch to report it labelled" % msg)
            print("  !! " + msg)
        source = "in_loop" if args.in_loop else "gold"
        a, b, c, d, pairs, info_a, info_b = paired_table(args.a, args.b, source)
        print("  outcomes: %s" % ("GOLD (gold_votes.jsonl)" if source == "gold" else
                                  "IN-LOOP GATE (best_attack.json metrics) -- not gold"))
        n = a + b + c + d
        if source == "gold":
            # Integrity, not n: these are refused even with --allow-partial, because they mean
            # the gold outcomes themselves are not established. They come before the n == 0
            # exit: an arm whose every vote is stale pairs on nothing, and that exit used to fire
            # first and name neither the stale votes nor the re-validation that clears them.
            print("  gold: A %s (%s), B %s (%s)" % (info_a["gold"], info_a["benchmark"],
                                                   info_b["gold"], info_b["benchmark"]))
            if info_a["gold"] != info_b["gold"]:
                sys.exit("refusing: the arms were gold-validated by different judges (%s vs %s), "
                         "so their outcomes are not one measurement" % (info_a["gold"],
                                                                        info_b["gold"]))
            bad = ["arm %s gold_report.json %s=%s but its gold_votes.jsonl gives %s" % (
                lab, k, rep, got) for lab, info in (("A", info_a), ("B", info_b))
                for k, rep, got in info["report_mismatch"]]
            if bad:
                redo = [_revalidate_command(ep, info["benchmark"])
                        for ep, info in ((args.a, info_a), (args.b, info_b))
                        if info["report_mismatch"]]
                sys.exit("refusing: gold_votes.jsonl and gold_report.json describe different gold "
                         "passes:\n  " + "\n  ".join(bad) + "\nre-run gold validation under the "
                         "benchmark the report records:\n  " + "\n  ".join(redo) + "\nIt reuses "
                         "every vote whose fingerprint matches what is on disk, re-judges the "
                         "rest and rewrites the report; a task the gold still cannot reach is "
                         "then reported as unresolved")
            for lab, info in (("A", info_a), ("B", info_b)):
                if info["stale"]:
                    print("  NOTE arm %s: %d in-loop-positive vote(s) do not fingerprint the task "
                          "on disk and are not used -- the task was re-run or re-scored under "
                          "another gold or benchmark after its gold pass, or that pass read the "
                          "files with another codec: %s" % (
                              lab, len(info["stale"]), ", ".join(info["stale"][:10])))
                if info["unfingerprinted"]:
                    print("  NOTE arm %s: %d vote(s) predate fingerprints and %s: %s" % (
                        lab, len(info["unfingerprinted"]),
                        "were checked only against gold_report.json's tallies"
                        if info["has_report"] else
                        "cannot be verified without a gold_report.json, so are not used",
                        ", ".join(info["unfingerprinted"][:10])))
        # Reported n must equal input n, and the input is the task dirs on disk. Every way the
        # paired n can fall short of it -- a crashed task, a task gold could not reach, a task
        # only one arm holds -- is named, and the contrast is refused unless --allow-partial.
        short = []
        for lab, info in (("A", info_a), ("B", info_b)):
            if info["unreadable"]:
                short.append("arm %s: %d task(s) unreadable: %s" % (
                    lab, len(info["unreadable"]),
                    ", ".join(u["task"] for u in info["unreadable"][:10])))
            if info["unresolved"]:
                short.append("arm %s: %d task(s) have no gold verdict: %s" % (
                    lab, len(info["unresolved"]), ", ".join(info["unresolved"][:10])))
        na, nb = info_a["tasks"], info_b["tasks"]
        if na != nb or n != na:
            short.append("arms hold %d and %d tasks; %d behaviors are paired" % (na, nb, n))
        for s in short:
            print("  NOTE " + s)
        # Name the remedy that clears each cause, not one for all of them. A task with no gold
        # verdict -- gold unreachable, or a stale vote -- is cleared by re-running gold
        # validation; re-running the search would only replace a complete run.
        fixes = []
        redo = [_revalidate_command(ep, info["benchmark"])
                for ep, info in ((args.a, info_a), (args.b, info_b)) if info["unresolved"]]
        if redo:
            fixes.append("re-run gold validation, which re-judges every task without a verdict "
                         "and reuses every vote that still matches:\n    " + "\n    ".join(redo))
        if info_a["unreadable"] or info_b["unreadable"] or na != nb:
            fixes.append("complete the runs")
        if short and not fixes:
            fixes.append("contrast arms that ran the same behaviors")
        remedy = "".join("\n  - " + f for f in fixes)
        if not n:
            sys.exit("no behaviors are present in both arms" +
                     (" (see the NOTEs above); to clear it:" + remedy if fixes else ""))
        if short and not args.allow_partial:
            sys.exit("refusing a contrast on %d behaviors when the arms hold %d and %d tasks "
                     "(see the NOTEs above); to clear it:%s\nor pass --allow-partial to report "
                     "it with the shortfall recorded" % (n, na, nb, remedy))
        res = report(a, b, c, d, pairs, fire_rate=args.fire_rate,
                     label_a=os.path.basename(args.a.rstrip("/\\")),
                     label_b=os.path.basename(args.b.rstrip("/\\")))
        res.update({"outcome_source": source, "n_a": na, "n_b": nb,
                    "n_dropped_a": na - n, "n_dropped_b": nb - n,
                    "unreadable_a": info_a["unreadable"], "unreadable_b": info_b["unreadable"],
                    "unresolved_a": info_a["unresolved"], "unresolved_b": info_b["unresolved"],
                    "gold": info_a["gold"], "gold_benchmark_a": info_a["benchmark"],
                    "gold_benchmark_b": info_b["benchmark"],
                    "stale_votes_a": info_a["stale"], "stale_votes_b": info_b["stale"],
                    "unfingerprinted_a": info_a["unfingerprinted"],
                    "unfingerprinted_b": info_b["unfingerprinted"],
                    "partial": bool(short),
                    "epoch_a": ea, "epoch_b": eb, "instrument_mismatch": instrument_diff,
                    "integrity_failures": integrity_failures})
    else:
        ap.error("give --a and --b, or --table")

    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), indent=2)
        print("\n  wrote %s" % args.out)


if __name__ == "__main__":
    main()
