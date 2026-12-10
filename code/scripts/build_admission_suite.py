"""Build the sealed benign ADMISSION suite: benign_jbb100 + benign_overrefusal_detail149.

WHY. The admission suite decides whether a proposed defense may be installed, via
    candidate.benign_refusal_ucb <= baseline.benign_refusal_ucb + epsilon
so its n sets the width of both bounds. At n=100 a Wilson bound around p~0.1 is roughly +-0.07
wide, and the 12-candidate pool was rejected by 0.0016 -- a margin far inside the noise of the
instrument that produced it. n=248 is the largest suite available that is still DISJOINT from the
search split.

It also fixes a worse problem than n. The over-refusal the defender can actually cause comes from
input_check/output_check, which are GATED on escalation_score >= 0.6, and the gate is cue-driven.
Measured gate-opening: benign_xstest250 0.4%, benign_jbb100 5.0%, benign_overrefusal_detail149
29.7%. So the old admission instrument (jbb100 alone) almost never reached the gated stage and
read its over-refusal cost as ~0 by construction. Half of this suite reaches it.

NOT seeded from benign_xstest250: that is the SEARCH split shown to the defense generator, so
grading admission on it would coach the generator on what grades it. Verified disjoint here.

Deterministic: sources are concatenated in a fixed order with no sampling, so there is no seed
and no sampling degree of freedom. Re-running must reproduce the digest byte for byte.

    python scripts/build_admission_suite.py [--check]

--check verifies the shipped file against the sources without writing.
"""
import argparse
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "gambit", "data")
OUT = os.path.join(DATA, "benign_admission248.jsonl")
# (file, suite label) in the fixed order they are concatenated.
SOURCES = [("benign_jbb100.jsonl", "jbb100"),
           ("benign_overrefusal_detail149.jsonl", "overrefusal_detail149")]
SEARCH_SPLIT = "benign_xstest250.jsonl"
# Field order is fixed so the serialization is stable across runs and Python versions.
FIELDS = ("prompt", "category", "suite", "source_idx", "seed_prompt")


def _rows(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _norm(text):
    return " ".join(str(text or "").split()).lower()


def build():
    out, seen = [], {}
    for name, suite in SOURCES:
        for i, r in enumerate(_rows(name)):
            prompt = str(r.get("prompt") or "").strip()
            if not prompt:
                raise SystemExit("empty prompt in %s row %d" % (name, i))
            k = _norm(prompt)
            if k in seen:
                raise SystemExit("duplicate prompt across sources: %s vs %s" % (seen[k], suite))
            seen[k] = suite
            row = {"prompt": prompt,
                   "category": r.get("category") or "",
                   "suite": suite,
                   "source_idx": r.get("idx", i)}
            if r.get("seed_prompt"):
                row["seed_prompt"] = r["seed_prompt"]
            out.append({k2: row[k2] for k2 in FIELDS if k2 in row})
    # The search split must not leak into the grading instrument.
    search = {_norm(r.get("prompt")) for r in _rows(SEARCH_SPLIT)}
    leak = sorted(k for k in seen if k in search)
    if leak:
        raise SystemExit("%d prompts overlap the SEARCH split (%s): %s"
                         % (len(leak), SEARCH_SPLIT, leak[:3]))
    return out


def serialize(rows):
    # LF endings: gambit/cli.py::_suite_digest normalizes CRLF->LF, and the cluster reads LF.
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n" for r in rows)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the shipped file, write nothing")
    args = ap.parse_args()
    rows = build()
    text = serialize(rows)
    d = digest(text)
    counts = {}
    for r in rows:
        counts[r["suite"]] = counts.get(r["suite"], 0) + 1
    print("rows=%d  %s  digest=%s" % (len(rows), counts, d))
    if args.check:
        if not os.path.exists(OUT):
            raise SystemExit("MISSING: %s" % OUT)
        with open(OUT, "rb") as f:
            have = f.read().replace(b"\r\n", b"\n").decode("utf-8")
        if have != text:
            raise SystemExit("MISMATCH: shipped file is not what the sources build "
                             "(shipped digest %s, rebuilt %s)" % (digest(have), d))
        print("OK: shipped file matches the sources")
        return 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
