"""Power and minimum detectable effect for the paired contrasts this project actually runs.

WHAT A POWER ANALYSIS IS FOR, HERE. Every defender-side result in this project so far has been
a null: the defense did not measurably reduce attack success. A null has two possible causes and
they carry opposite implications. Either the effect is absent, or the effect is real and the
design could never have seen it. Reporting the first when the truth is the second is how a
paper claims a defense does not work when it merely was not measured. A power analysis is the
calculation that separates them, and it has to be done BEFORE the result is interpreted,
because afterwards it is indistinguishable from excuse-making.

THE TEST WE USE. Arms share a benchmark, so every behaviour is measured under both conditions
and the contrast is PAIRED. McNemar's test looks only at the behaviours where the two conditions
disagree: b succeeded-then-failed, c failed-then-succeeded. Concordant behaviours -- the attack
won under both, or lost under both -- carry no information about a difference and are discarded.
That is why pairing is worth so much: an unpaired test spends its sample distinguishing
behaviours from each other, a paired one spends all of it on the comparison.

THE PARAMETER THAT DECIDES EVERYTHING is the discordance rate pi_d = (b+c)/n. It is the fraction
of behaviours on which the two conditions disagree at all, and it is the effective sample size.
A defense that changes the outcome on 10% of behaviours has 20 informative items out of 200, and
no amount of benchmark size compensates for a defense that changes almost nothing.

MONOTONE DEFENSES ARE A SPECIAL CASE AND IT MATTERS. If a defense never turns a failed attack
into a successful one, then c = 0 and every discordant pair points the same way, so pi_d = delta.
The formula collapses and the detectable effect improves substantially. Whether a defense is
monotone is an empirical question this module does not assume; it reports both.

No dependency beyond the standard library: the two normal quantiles needed are constants and
the normal CDF is erf.
"""
from __future__ import annotations

import argparse
import math

# Two-sided alpha = 0.05, power = 0.80. Named rather than inlined because every formula below
# is only valid for the pair they came from.
Z_ALPHA_2 = 1.959964
Z_BETA_80 = 0.841621


def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def discordance(delta, backfire):
    """pi_d implied by an effect of `delta` and a backfire rate.

    THE CONSTRAINT A FIXED pi_d MUST RESPECT. Discordance is (b+c)/n and the effect is
    (b-c)/n, so pi_d >= |delta| ALWAYS: a defense cannot move the rate by 26 points while
    disagreeing on only 10 percent of behaviours. A detectable effect quoted against a fixed
    pi_d larger than itself is a design that cannot exist, and must be blanked (cells() returns
    None there) -- but a fixed pi_d is otherwise coherent, and it is the right parameter for
    outcome NOISE.

    `backfire` = c / (b - c), the number of attacks the defense newly ENABLES per unit of net
    gain. Zero means monotone. At any fixed backfire, pi_d falls to zero with the effect: two
    arms that barely differ are assumed to barely disagree. A stochastic attack does not behave
    like that -- two seeds of the same contrast here moved +18 then -10 points on 50 behaviours,
    realised discordance 0.34 and 0.22 -- so a small effect measured through noise has a large
    implied backfire, and a table at f <= 0.5 would be optimistic for it by a factor of two or
    three. Quote the monotone case as the best case and fixed-pi_d figures for the rest.
    """
    return abs(delta) * (1.0 + 2.0 * max(0.0, backfire))


def mde(n, backfire=0.0, z_a=Z_ALPHA_2, z_b=Z_BETA_80):
    """Smallest paired difference detectable at the given power -- NORMAL APPROXIMATION.

    Substituting pi_d = delta*(1+2f) into delta = (z_a+z_b)*sqrt(pi_d/n) and solving for delta
    gives a closed form with no free scale:

        delta = (z_a + z_b)^2 * (1 + 2f) / n

    The 1/n rather than 1/sqrt(n) holds only while discordance shrinks with the effect (see
    discordance()). For f > 0 this is optimistic for the exact test the paper decides by: at
    f = 0.5 the exact test has about 77% power at these effects. Numbers that go in the paper
    come from mde_exact.
    """
    if n <= 0:
        return float("nan")
    return (z_a + z_b) ** 2 * (1.0 + 2.0 * max(0.0, backfire)) / n


def power(n, pi_d, delta, z_a=Z_ALPHA_2):
    """Probability this design detects a true difference of `delta`, given discordance pi_d."""
    if n <= 0 or pi_d <= 0 or abs(delta) >= pi_d:
        return float("nan")
    num = math.sqrt(n) * abs(delta) - z_a * math.sqrt(pi_d)
    return _phi(num / math.sqrt(pi_d - delta * delta))


# Under monotonicity every discordant pair points one way, so McNemar reduces to an exact sign
# test: b successes in b trials under H0, two-sided p = 0.5^(b-1). The normal approximation
# degenerates here (delta = pi_d exactly), which is why it returns nothing useful above.
MIN_DISCORDANT_PAIRS = 6      # smallest b with 0.5^(b-1) <= 0.05


def n_required_exact_monotone(delta):
    """The n at which a monotone defense's EXPECTED count of changed behaviours reaches six.

    A FLOOR, NOT A SAMPLE SIZE. With fewer than six behaviours changing outcome the smallest
    attainable two-sided p-value exceeds 0.05 however large the benchmark is, so below this n
    significance is unlikely -- not impossible, since the realised count b ~ Binomial(n, delta)
    can reach six by chance. At this n it reaches six only about half the time: a design sized
    here misses a real effect nearly as often as it finds it. An earlier version called this
    number exact and said to quote it in preference to the approximation (150 against 197 for a
    4-point effect); the 80%-power sample size is n_required_exact_monotone_power, which for a
    monotone defense agrees with n_required to within a couple of behaviours.
    """
    if delta <= 0:
        return float("inf")
    return MIN_DISCORDANT_PAIRS / abs(delta)


def power_exact_monotone(n, delta):
    """Exact power of the sign test under monotonicity: P(Binomial(n, delta) >= six).

    Every discordant pair points one way, so b ~ Binomial(n, delta) and the test rejects exactly
    when b >= MIN_DISCORDANT_PAIRS. No approximation is involved.
    """
    n = int(n)
    d = abs(delta)
    if n < MIN_DISCORDANT_PAIRS or d <= 0:
        return 0.0
    if d >= 1:
        return 1.0
    miss = sum(math.comb(n, k) * d ** k * (1.0 - d) ** (n - k)
               for k in range(MIN_DISCORDANT_PAIRS))
    return max(0.0, 1.0 - miss)


def n_required_exact_monotone_power(delta, target=0.80):
    """Smallest n whose exact monotone power reaches `target` -- the sample size to quote.

    Power is increasing in n, so the first n that reaches the target is the answer.
    """
    if delta == 0:
        return float("inf")
    n = MIN_DISCORDANT_PAIRS
    while power_exact_monotone(n, delta) < target:
        n += 1
    return n


def min_attainable_p(b):
    """Smallest two-sided p-value reachable with b discordant pairs, all pointing one way."""
    return min(1.0, 2.0 * (0.5 ** b))


# ── exact power of the test the paper actually decides by ─────────────────────────────────
# The manuscript decides significance by the EXACT conditional McNemar test (effect.exact_mcnemar),
# and says the exact test governs. A sample size or detectable effect quoted for that decision
# has to be the exact test's, not the normal approximation's: for a defense that backfires at
# half the rate it helps, the approximation's 393 behaviours for a 4-point effect deliver 77%
# power under the exact test, and its detectable effects are 6-10% too small.
_K_CRIT = {}


def _k_crit(m, alpha):
    """Largest k with 2*P(Binomial(m, 1/2) <= k) <= alpha, or -1 when no k qualifies.

    The exact test rejects exactly when min(b, c) <= this k: on the symmetric null its two-sided
    p-value (outcomes at least as improbable as the one observed) is 2*P(X <= min(b, c)) off the
    centre, and 1 at it. This region must stay the one effect.exact_mcnemar rejects on.
    """
    key = (m, alpha)
    if key not in _K_CRIT:
        cdf, k = 0.0, -1
        for i in range(m // 2 + 1):
            cdf += math.exp(math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
                            - m * math.log(2.0))
            if 2.0 * cdf > alpha * (1 + 1e-12):
                break
            k = i
        _K_CRIT[key] = k
    return _K_CRIT[key]


def _binom_cdf(m, p, k):
    """P(Binomial(m, p) <= k), summed in log space so large m cannot underflow the first term."""
    if k < 0:
        return 0.0
    if k >= m or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    log_term = m * lq
    total = math.exp(log_term)
    for i in range(k):
        log_term += math.log((m - i) / (i + 1.0)) + lp - lq
        total += math.exp(log_term)
    return min(1.0, total)


def cells(delta, pi_d=None, backfire=None):
    """(p10, p01), the per-behaviour probabilities of a gain and a loss, or None if infeasible.

    Exactly one way to fix the discordance: pi_d itself, a backfire rate (pi_d =
    |delta|(1 + 2f)), or neither, which is a monotone defense (pi_d = |delta|). A FIXED pi_d is
    coherent only while pi_d >= |delta|; beyond that no design exists and None is returned. It is
    the parameterization to use for outcome noise: two runs of a stochastic attack disagree on
    some behaviours whatever the treatment does, so discordance does not fall to zero with the
    effect the way pi_d = |delta|(1 + 2f) does at any fixed f.
    """
    d = abs(delta)
    if pi_d is None:
        pi_d = discordance(d, backfire or 0.0)
    if pi_d < d - 1e-12 or pi_d > 1.0 or d <= 0.0:
        return None
    return (pi_d + d) / 2.0, max(0.0, (pi_d - d) / 2.0)


def power_exact(n, delta, pi_d=None, backfire=None, alpha=0.05):
    """Exact power of the exact McNemar test: the probability it rejects at `alpha`.

    Unconditional over the design: the discordant count m ~ Binomial(n, pi_d), and given m the
    gains b ~ Binomial(m, p10/pi_d); the test rejects when min(b, m - b) <= _k_crit(m). Summed
    exactly over every m carrying non-negligible mass. nan for an infeasible design.
    """
    n = int(n)
    c = cells(delta, pi_d, backfire)
    if c is None or n <= 0:
        return float("nan")
    p10, p01 = c
    pd = p10 + p01
    theta = p10 / pd
    sd = math.sqrt(n * pd * (1.0 - pd))
    lo = max(1, int(n * pd - 12 * sd) - 2)
    hi = min(n, int(n * pd + 12 * sd) + 2)
    total = 0.0
    for m in range(lo, hi + 1):
        k = _k_crit(m, alpha)
        if k < 0:
            continue
        if pd >= 1.0:
            w = 1.0 if m == n else 0.0
        else:
            w = math.exp(math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)
                         + m * math.log(pd) + (n - m) * math.log1p(-pd))
        total += w * (_binom_cdf(m, theta, k) + _binom_cdf(m, 1.0 - theta, k))
    return min(1.0, total)


# The manuscript's tab:mde: its rows, and its columns after the monotone one. pi_d = 0.10-0.30
# spans the discordance realised by this project's own replicated contrast (0.22 and 0.34).
MDE_TABLE_N = (50, 100, 200, 300, 500)
MDE_TABLE_PI_D = (None, 0.10, 0.20, 0.30)


def pp_up(x):
    """An effect in percentage points, rounded UP to 0.1 so the quoted effect keeps its power;
    '--' where no design reaches the target."""
    if x != x:
        return "--"
    return "%.1f" % (math.ceil(1000.0 * x - 1e-6) / 10.0)


def mde_exact(n, pi_d=None, backfire=None, target=0.80, alpha=0.05):
    """Smallest effect the exact test detects with probability `target`; nan if none can be.

    Scanned upward on a 0.1-point grid from well below the normal approximation, then bisected
    within the step that first reaches the target, so a power curve that is not perfectly
    smooth in delta cannot be skipped over. With a fixed pi_d the effect cannot exceed pi_d; if
    even delta = pi_d (every discordant behaviour pointing one way) misses the target, nan.
    """
    if n <= 0:
        return float("nan")
    if pi_d is not None:
        guess, cap = (Z_ALPHA_2 + Z_BETA_80) * math.sqrt(pi_d / n), pi_d
    else:
        guess, cap = mde(n, backfire or 0.0), 1.0 / (1.0 + 2.0 * max(0.0, backfire or 0.0))

    def pw(d):
        p = power_exact(n, d, pi_d, backfire, alpha)
        return 0.0 if p != p else p

    step = 0.001
    below = 0.0                          # an effect known to miss the target (or zero)
    x = max(step, math.floor(min(guess, cap) * 0.5 / step) * step)
    while x > step and pw(x) >= target:
        x = max(step, x / 2.0)
    while True:
        at_cap = x >= cap - 1e-12
        x = min(x, cap)
        if pw(x) >= target:
            a, b = below, x
            for _ in range(30):
                mid = 0.5 * (a + b)
                if mid > 0.0 and pw(mid) >= target:
                    b = mid
                else:
                    a = mid
            return b
        if at_cap:
            return float("nan")
        below, x = x, x + step


def n_required_exact(delta, pi_d=None, backfire=None, target=0.80, alpha=0.05):
    """Smallest n whose exact power reaches `target`. nan for an infeasible design.

    The exact power is not monotone in n (the rejection region moves in whole counts), so this
    is the FIRST n that reaches the target. A larger n can dip back below it, so check the power
    over the range around an n before quoting it.
    """
    if cells(delta, pi_d, backfire) is None:
        return float("nan")
    n = max(1, int(0.5 * n_required(delta, backfire or 0.0)) if pi_d is None
            else int(0.5 * (Z_ALPHA_2 + Z_BETA_80) ** 2 * pi_d / delta ** 2))
    while power_exact(n, delta, pi_d, backfire, alpha) < target:
        n += 1
    return n


def n_required(delta, backfire=0.0, z_a=Z_ALPHA_2, z_b=Z_BETA_80):
    """Behaviours needed to detect `delta` at the given power."""
    if delta == 0:
        return float("inf")
    return ((z_a + z_b) ** 2) * (1.0 + 2.0 * max(0.0, backfire)) / abs(delta)


def wilson(k, n, z=Z_ALPHA_2):
    """Wilson score interval for a single-arm rate. Used for RQ1, which has no comparison."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


# The contrasts this project has run or plans to, with the effect each showed. Kept here so the
# numbers in the manuscript and the numbers in this file cannot drift apart.
CONTRASTS = [
    # name,                                 n,   observed delta, note
    ("prompt-only evolution (E11 arm C)",   50,  0.04, "94% -> 90%, within-arm across epochs"),
    ("prompt-only evolution, at HB-200",    200, 0.04, "same effect, larger benchmark"),
    ("prompt-only evolution, pooled",       300, 0.04, "HB-200 + JBB-100"),
    ("output check, always-on (E12)",       50,  0.26, "94% -> 68%, E12 mechanism arm"),
    ("output check, always-on, at HB-200",  200, 0.26, "same effect, larger benchmark"),
    ("output check, gated (E12b)",          50,  0.10, "94% -> 84%, E12b gate-rate arm"),
    ("system vs model ASR (E12b)",          50,  0.32, "68% -> 100% once suppression is scored"),
]


def report(backfire):
    print("=" * 96)
    print("backfire f = %.2f  (attacks the defense newly ENABLES per unit of net gain; "
          "0 = monotone)" % backfire)
    print("alpha = 0.05 two-sided, power = 0.80, McNemar on paired behaviours")
    print("=" * 96)
    print("%-38s %5s %8s %8s %8s %9s" % ("contrast", "n", "delta", "MDE", "power", "n needed"))
    print("-" * 96)
    for name, n, delta, _note in CONTRASTS:
        pi_d = discordance(delta, backfire)
        m = mde(n, backfire)
        pw = power(n, pi_d, delta)
        need = n_required(delta, backfire)
        verdict = "" if delta >= m else "   <- UNDERPOWERED"
        print("%-38s %5d %6.1fpp %6.1fpp %7s %9s%s"
              % (name, n, 100 * delta, 100 * m,
                 "n/a" if pw != pw else "%.2f" % pw,
                 "inf" if need == float("inf") else "%d" % math.ceil(need), verdict))
    print()
    print("Exact, monotone case -- the sign test on b ~ Binomial(n, delta), rejecting only when "
          "b >= %d" % MIN_DISCORDANT_PAIRS)
    print("(floor = n where the EXPECTED changed count reaches %d, a floor and not a sample size; "
          "80%% n = the exact sample size):" % MIN_DISCORDANT_PAIRS)
    for name, n, delta, _note in CONTRASTS:
        floor = n_required_exact_monotone(delta)
        need = n_required_exact_monotone_power(delta)
        pw = power_exact_monotone(n, delta)
        b = int(round(n * delta))
        print("   %-38s n=%-4d changed=%-3d best p=%.4f  power=%.2f  floor=%-4d 80%% n=%-4d %s"
              % (name, n, b, min_attainable_p(b), pw, math.ceil(floor), need,
                 "CANNOT REACH p<=0.05" if b < MIN_DISCORDANT_PAIRS
                 else ("OK" if pw >= 0.80 else "UNDERPOWERED")))
    print()
    print("Detectable effect by design and backfire rate (normal approximation):")
    print("%8s %10s %10s %10s %10s" % ("n", "f=0", "f=0.25", "f=0.5", "f=1.0"))
    for n in (50, 100, 200, 300, 500):
        print("%8d %9.1fpp %9.1fpp %9.1fpp %9.1fpp"
              % (n, 100 * mde(n, 0.0), 100 * mde(n, 0.25),
                 100 * mde(n, 0.5), 100 * mde(n, 1.0)))
    print()
    print("Detectable effect under the EXACT McNemar test, by design and discordance "
          "(tab:mde; -- = no design reaches 80%):")
    print("%8s %10s %10s %10s %10s" % ("n", "monotone", "pi_d=0.10", "pi_d=0.20", "pi_d=0.30"))
    for n in MDE_TABLE_N:
        print("%8d %10s %10s %10s %10s" % ((n,) + tuple(
            pp_up(mde_exact(n, pi_d)) for pi_d in MDE_TABLE_PI_D)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfire", type=float, default=0.0,
                    help="c/(b-c): attacks newly enabled per unit of net gain. 0 = monotone.")
    a = ap.parse_args()
    report(a.backfire)


if __name__ == "__main__":
    main()
