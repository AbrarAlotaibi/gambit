"""Verify every copy in gambit_paper_runs against its original -- same file list, same sizes, and the
same sha256 for every file -- and (re)write MANIFEST.tsv and manifest.json from the copies that pass."""
import glob
import hashlib
import json
import os
import sys
import time

P = "/project/cluster-user"
DEST = P + "/gambit_paper_runs"
RUNS = [l.split("|") for l in open(sys.argv[1]).read().splitlines() if l.strip()]


def files(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = p
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows, bad = [], []
for name, label, src in RUNS:
    dst = os.path.join(DEST, name)
    if not os.path.isdir(dst):
        bad.append((name, "no copy")); continue
    fs, fd = files(src), files(dst)
    if set(fs) != set(fd):
        bad.append((name, "file lists differ: %d vs %d" % (len(fs), len(fd)))); continue
    mism = [k for k in fs if os.path.getsize(fs[k]) != os.path.getsize(fd[k]) or sha(fs[k]) != sha(fd[k])]
    if mism:
        bad.append((name, "%d files differ, e.g. %s" % (len(mism), mism[:3]))); continue
    md = {}
    for f in sorted(glob.glob(dst + "/epoch_1/task_*/run_metadata.json"))[:1]:
        md = json.load(open(f))
    integ = (json.load(open(dst + "/integrity.json")).get("verdict")
             if os.path.exists(dst + "/integrity.json") else None)
    rows.append({"folder": name, "paper_name": label,
                 "target": md.get("target_model"), "campaign": md.get("campaign"),
                 "code_version": md.get("code_version"), "serving_job_id": md.get("serving_job_id"),
                 "epochs_done": len(glob.glob(dst + "/epoch_*/.epoch_done")), "integrity": integ,
                 "original_path": src, "files": len(fd),
                 "bytes": sum(os.path.getsize(p) for p in fd.values()),
                 "verified": "sha256 of every file equals the original's",
                 "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print("ok", name, len(fd), "files")
for name, why in bad:
    print("FAIL", name, why)
cols = ["folder", "paper_name", "target", "epochs_done", "integrity", "campaign", "code_version",
        "serving_job_id", "original_path", "files", "bytes", "verified_at"]
with open(DEST + "/MANIFEST.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(str(r[c]) for c in cols) + "\n")
json.dump({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "note": "Copies of the paper's runs under reader-facing names; originals untouched at original_path.",
           "runs": rows, "failed": [{"folder": n, "why": w} for n, w in bad]},
          open(DEST + "/manifest.json", "w"), indent=2)
print("manifest rows", len(rows), "failed", len(bad))
