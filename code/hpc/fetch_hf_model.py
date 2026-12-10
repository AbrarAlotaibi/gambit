#!/usr/bin/env python3
"""Fetch ONE Hugging Face model repo at a pinned revision, resumably, and verify every file.

Stdlib + curl only, so it runs on a login node's system python3 with no venv and installs
nothing (hpc/download_models.sh pip-installs into the active env first, and fetches the whole
roster). Each file is downloaded with `curl -C -` (resume) under a per-attempt time cap and
retried, then checked against the digest the hub itself publishes: sha256 for LFS files, the
git blob sha1 for the rest. A file that fails its check is set aside, never deleted, and fetched
again. The revision is resolved ONCE and pinned in every URL, so a repo updated mid-download
cannot leave a directory that mixes two revisions.

  python3 hpc/fetch_hf_model.py Qwen/Qwen3.5-9B /project/$USER/models/Qwen3.5-9B

Writes <dest>/.gambit_fetch.json (repo, revision, every file's size and digest, timings, problems)
and exits 0 only when every file verified. Re-running on the same dest resumes; a dest fetched at
a DIFFERENT revision is refused. Public repos only: a token would have to be passed to curl on its
command line, which the process table shows to every user on a shared login node.
"""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request

API = "https://huggingface.co/api/models/%s/revision/%s?blobs=true"
RESOLVE = "https://huggingface.co/%s/resolve/%s/%s"
MANIFEST = ".gambit_fetch.json"


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def digest(path, lfs):
    """sha256 of the bytes for an LFS file; git's blob sha1 ('blob <size>\\0' + bytes) otherwise."""
    h = hashlib.sha256() if lfs else hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, want_size, want_digest, lfs):
    return (os.path.isfile(path) and os.path.getsize(path) == want_size
            and digest(path, lfs) == want_digest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--revision", default="main", help="branch, tag or commit; resolved once and pinned")
    ap.add_argument("--attempts", type=int, default=12)
    ap.add_argument("--attempt-seconds", type=int, default=3600)
    a = ap.parse_args()

    meta = json.load(urllib.request.urlopen(API % (a.repo, a.revision), timeout=60))
    sha = meta["sha"]
    if meta.get("gated") not in (False, None):
        sys.exit("FATAL: %s is gated (%r); this fetcher takes public repos only" % (a.repo, meta.get("gated")))
    files = []
    for s in meta["siblings"]:
        lfs = s.get("lfs")
        files.append({"name": s["rfilename"], "size": int(lfs["size"] if lfs else s["size"]),
                      "lfs": bool(lfs), "digest": lfs["sha256"] if lfs else s["blobId"]})
    total = sum(f["size"] for f in files)
    log("%s at %s: %d files, %.2f GB -> %s" % (a.repo, sha, len(files), total / 1e9, a.dest))

    os.makedirs(a.dest, exist_ok=True)
    mpath = os.path.join(a.dest, MANIFEST)
    if os.path.exists(mpath):
        prior = json.load(open(mpath))
        if prior.get("revision") != sha or prior.get("repo") != a.repo:
            sys.exit("FATAL: %s was fetched from %s at %s, not %s at %s; refusing to mix revisions"
                     % (a.dest, prior.get("repo"), prior.get("revision"), a.repo, sha))
    record = {"contract": "gambit-hf-fetch-v1", "repo": a.repo, "revision": sha,
              "requested_revision": a.revision, "license": (meta.get("cardData") or {}).get("license"),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename,
              "total_bytes": total, "files": [], "problems": []}
    json.dump(dict(record, status="IN_PROGRESS"), open(mpath, "w"), indent=2)

    t0, fetched = time.time(), 0
    for f in files:
        target = os.path.join(a.dest, f["name"])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        entry = {"name": f["name"], "size": f["size"], "lfs": f["lfs"],
                 ("sha256" if f["lfs"] else "git_blob_sha1"): f["digest"]}
        if verified(target, f["size"], f["digest"], f["lfs"]):
            log("have   %s (verified)" % f["name"])
            record["files"].append(dict(entry, verified=True, fetched_now=False)); continue
        part, ok = target + ".part", False
        for attempt in range(1, a.attempts + 1):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            log("fetch  %s attempt %d, resuming from %d of %d bytes" % (f["name"], attempt, have, f["size"]))
            rc = subprocess.run(["curl", "-sSL", "-C", "-", "-m", str(a.attempt_seconds), "-o", part,
                                 RESOLVE % (a.repo, sha, f["name"])]).returncode
            got = os.path.getsize(part) if os.path.exists(part) else 0
            if got < f["size"]:
                log("       curl rc=%d with %d of %d bytes; retrying" % (rc, got, f["size"]))
                time.sleep(15); continue
            d = digest(part, f["lfs"])
            if got == f["size"] and d == f["digest"]:
                os.replace(part, target); ok = True; fetched += f["size"]; break
            # Wrong bytes: set aside (never deleted) and fetch afresh on the next attempt.
            bad = "%s.bad-%s" % (part, d[:16])
            os.replace(part, bad)
            log("       %s did not verify (%d bytes, digest %s); set aside as %s" % (f["name"], got, d[:16], bad))
        record["files"].append(dict(entry, verified=ok, fetched_now=ok))
        if not ok:
            record["problems"].append("%s did not download and verify in %d attempts" % (f["name"], a.attempts))
            log("FAIL   %s" % f["name"])
        else:
            el = max(time.time() - t0, 1e-9)
            log("ok     %s  (%.2f GB fetched so far, %.1f MB/s)" % (f["name"], fetched / 1e9, fetched / el / 1e6))

    record.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=int(time.time() - t0),
                  status="VERIFIED" if not record["problems"] else "INCOMPLETE")
    json.dump(record, open(mpath, "w"), indent=2)
    if record["problems"]:
        log("INCOMPLETE: %s" % record["problems"]); sys.exit(1)
    log("VERIFIED: every file of %s at %s matches the hub's digest (%s)" % (a.repo, sha, mpath))


if __name__ == "__main__":
    main()
