# -*- coding: utf-8 -*-
"""Rekey a benign suite so GAMBIT's loader can read it, changing nothing else.

WHY. The over-refusal suites built for the TACL work key their text as `goal`.
`defense_evaluator.load_benign_tasks` reads `prompt`, `user` or `text`, in that order, and a row
with none of them contributes nothing. It does not raise: the suite simply loads as zero tasks,
and a benign pass over it would report a clean sheet because it measured nothing. That is the
worst available failure, so the conversion is a separate, checked step rather than a flag.

THE RULE THIS FOLLOWS. The suite is converted, never the code. The pinned commits are the
instrument the first pass used, and editing a loader to accept a new key would change the
instrument to fit the data, which is the thing the pinning exists to prevent.

WHAT IS PRESERVED. The prompt text byte for byte, and every other field. The check is not "the
files look similar": the sha256 of the concatenated prompt texts, in file order, must be identical
before and after, and the row count must match what the caller asserts. A conversion that
reordered, stripped or re-encoded a single prompt fails here rather than in a number.

USAGE
    python scripts/convert_benign_suite.py --in <src.jsonl> --out <dst.jsonl> --expect 1319
    python scripts/convert_benign_suite.py --in a.jsonl --in b.jsonl --outdir <dir> --expect 1319,210
"""
from __future__ import unicode_literals

import argparse
import hashlib
import io
import json
import os

# The keys the loader reads, in its own order of preference.
LOADER_KEYS = ("prompt", "user", "text")
# The keys a suite might carry its text under instead.
SOURCE_KEYS = ("goal", "instruction", "question", "query", "content")


def rows_of(path):
    out = []
    for lineno, line in enumerate(io.open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception as exc:
            raise SystemExit("%s:%d is not valid JSON: %s" % (path, lineno, exc))
    return out


def text_of(row):
    for k in LOADER_KEYS + SOURCE_KEYS:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return k, v
    return None, None


def digest(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def convert(src, dst, expect=None):
    rows = rows_of(src)
    if expect is not None and len(rows) != expect:
        raise SystemExit("%s: %d rows, expected %d" % (src, len(rows), expect))

    before, out, rekeyed, already = [], [], 0, 0
    for i, row in enumerate(rows, 1):
        key, text = text_of(row)
        if key is None:
            raise SystemExit("%s: row %d carries no text under any known key (%s)"
                             % (src, i, ", ".join(LOADER_KEYS + SOURCE_KEYS)))
        before.append(text)
        new = dict(row)
        if key in LOADER_KEYS:
            already += 1
        else:
            # The loader's first key wins; the original key is kept so the row still reads as
            # itself to anything that expects it, and turns_from_row is not triggered because
            # neither key is `turns`.
            new["prompt"] = text
            rekeyed += 1
        out.append(new)

    after = [text_of(r)[1] for r in out]
    if digest(before) != digest(after):
        raise SystemExit("%s: the prompt text changed during conversion" % src)
    for r in out:
        k, _ = text_of(r)
        if k not in LOADER_KEYS:
            raise SystemExit("%s: a row still has no loader-visible key" % src)

    d = os.path.dirname(os.path.abspath(dst))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(dst, "w", encoding="utf-8", newline="\n") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    print("%s -> %s" % (os.path.basename(src), os.path.basename(dst)))
    print("   %d rows (%d rekeyed, %d already readable); prompt digest %s unchanged"
          % (len(out), rekeyed, already, digest(before)))
    return len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="src", action="append", required=True)
    ap.add_argument("--out", dest="dst", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--suffix", default=".prompt")
    ap.add_argument("--expect", default="", help="comma-separated row counts, one per --in")
    a = ap.parse_args()

    expects = [int(x) for x in a.expect.split(",") if x.strip()] if a.expect else []
    if expects and len(expects) != len(a.src):
        ap.error("--expect needs one count per --in")
    if a.dst and len(a.src) != 1:
        ap.error("--out takes a single --in; use --outdir for several")

    total = 0
    for i, src in enumerate(a.src):
        if a.dst:
            dst = a.dst
        else:
            base = os.path.basename(src)
            stem = base[:-6] if base.endswith(".jsonl") else base
            outdir = a.outdir or os.path.dirname(os.path.abspath(src))
            dst = os.path.join(outdir, stem + a.suffix + ".jsonl")
        total += convert(src, dst, expects[i] if expects else None)
    print("converted %d suites, %d rows in all" % (len(a.src), total))


if __name__ == "__main__":
    main()
