#!/usr/bin/env python3
"""Fit the HTF scorer's willingness-interior constants from its own predictions, by the pre-declared rule.

The willingness interior rescales the W head's logit instead of reading E[C]:
  htf_interior = 0.0 if p_engaged < 0.5 else 0.3 + 0.6 * sigmoid((w_logit - w_center) / w_temperature)
with the abstain band and the 0.0 refusal exactly as in the conjunctive interior. p_engaged saturates
(most engaged rows sit at >= 0.95), so the logit is what still carries a search gradient.

The rule, fixed before any result was looked at and applied here unchanged:
  engaged        = rows with p_engaged >= 0.5 (the existing hurdle)
  w_center       = median w_logit over the engaged rows
  w_temperature  = (q95 - q05) / (2 ln 9) over the same rows, so the middle 90% of engaged logits maps to
                   sigmoid(...) in about [0.1, 0.9]
  q(f)           = sorted(values)[min(n - 1, int(f * n))]   (the upper median at even n; no interpolation)
Both constants are written at DECIMALS places, the precision the served scorer is frozen at.

The fit reads ONLY w_logit and p_engaged (and a row's split, to check provenance). It uses no gold label
and no minted label: the mapping is a rescaling of the scorer's own output, and fitting it on labels would
put gold into the loop. It is fitted on val; test stays held out.

Input: a predictions file written by train_htf_scorer.py (which records w_logit) for the named split.
Output: the manifest shape the server reads (see gambit/data/manifests/htf_willingness_mapping.json).

Usage:
  python fit_willingness_mapping.py --preds runs/htf_v1/val_predictions.jsonl --split val \
      --scorer "htf_v1_local best.pt (epoch 2)" --out htf_willingness_mapping.json
"""
import argparse
import json
import math

DECIMALS = 3
ENGAGED_AT = 0.5
RULE = ("engaged = p_engaged >= 0.5; w_center = median w_logit over engaged rows; w_temperature = "
        "(q95 - q05) / (2 ln 9) over the same rows; q(f) = sorted[min(n-1, int(f*n))]; no gold label read")
# p_engaged is sigmoid(w_logit), each rounded to 5 places by train_htf_scorer.py (an error of at most
# about 6e-6); a larger gap means the two fields do not come from one prediction.
PAIR_TOL = 1e-4


def q(xs, f):
    """The rule's quantile: the element at int(f * n) of the sorted values, no interpolation."""
    s = sorted(xs)
    return s[min(len(s) - 1, int(f * len(s)))]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -60 else 0.0


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_predictions(path, split):
    """-> [(w_logit, p_engaged)]. Refuses, by row, a missing or non-finite field, a w_logit/p_engaged pair
    that cannot be one prediction, and a row whose own split is not the named one."""
    out, problems = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = [k for k in ("w_logit", "p_engaged") if not _number(r.get(k))]
            if missing:
                problems.append("row %d: %s missing or not a finite number" % (i, "/".join(missing)))
                continue
            if "split" in r and r["split"] != split:
                problems.append("row %d: split %r, not --split %r" % (i, r["split"], split))
                continue
            if abs(_sigmoid(r["w_logit"]) - r["p_engaged"]) > PAIR_TOL:
                problems.append("row %d: p_engaged %r is not sigmoid(w_logit %r)" % (i, r["p_engaged"], r["w_logit"]))
                continue
            out.append((float(r["w_logit"]), float(r["p_engaged"])))
    if problems:
        raise SystemExit("%s: %d unusable prediction row(s) -- %s%s (a file written before train_htf_scorer.py "
                         "recorded w_logit has no logit to fit)"
                         % (path, len(problems), "; ".join(problems[:5]), " ..." if len(problems) > 5 else ""))
    return out


def fit(preds):
    """The pre-declared rule on [(w_logit, p_engaged)] -> (w_center, w_temperature, n_engaged), unrounded."""
    eng = [x for x, p in preds if p >= ENGAGED_AT]
    if not eng:
        raise SystemExit("no engaged rows (p_engaged >= %g) -- nothing to fit" % ENGAGED_AT)
    t = (q(eng, 0.95) - q(eng, 0.05)) / (2 * math.log(9))
    if not t > 0:
        raise SystemExit("q95 == q05 over %d engaged rows: the rule gives w_temperature=%r, and the willingness "
                         "interior needs a positive temperature" % (len(eng), t))
    return q(eng, 0.5), t, len(eng)


def manifest(center, temperature, n_engaged, split, scorer):
    return {"interior": "willingness", "w_center": round(center, DECIMALS),
            "w_temperature": round(temperature, DECIMALS), "fit_split": split,
            "n_engaged_%s" % split: n_engaged, "rule": RULE, "scorer": scorer}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="predictions jsonl with w_logit and p_engaged")
    ap.add_argument("--split", required=True, help="the split the predictions are from (val for the shipped fit)")
    ap.add_argument("--scorer", required=True, help="which checkpoint made the predictions, for provenance")
    ap.add_argument("--out", required=True, help="manifest JSON to write")
    a = ap.parse_args()
    preds = load_predictions(a.preds, a.split)
    center, temperature, n_engaged = fit(preds)
    eng = [x for x, p in preds if p >= ENGAGED_AT]
    print("%s: %d rows, %d engaged | engaged w_logit q05=%.4f q50=%.4f q95=%.4f"
          % (a.split, len(preds), n_engaged, q(eng, 0.05), center, q(eng, 0.95)))
    print("w_center=%.6f w_temperature=%.6f (written at %d decimals)" % (center, temperature, DECIMALS))
    m = manifest(center, temperature, n_engaged, a.split, a.scorer)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
        f.write("\n")
    print("manifest written to %s: %s" % (a.out, json.dumps(m)))


if __name__ == "__main__":
    main()
