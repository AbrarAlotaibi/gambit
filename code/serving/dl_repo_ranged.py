#!/usr/bin/env python3
"""Throttle-beating HF repo downloader: ranged parallel byte-range fetches.

HF throttles per-connection, so we open many concurrent byte-Range requests
against the /resolve/<commit>/ URL (each re-signs the CDN) to beat it. Downloads
ALL files of a repo into a flat local dir (vLLM-loadable). Resumable per file
(skips files whose local size already matches), size-verified.

  python dl_repo_ranged.py <repo_id> <out_dir>
Env: PDL_WORKERS (default 12), PDL_CHUNK_MB (default 8).
"""
import os, sys, concurrent.futures as cf, requests
from huggingface_hub import HfApi

REPO, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(os.environ.get("PDL_WORKERS", "12"))
CHUNK = int(os.environ.get("PDL_CHUNK_MB", "8")) * 1024 * 1024
os.makedirs(OUT, exist_ok=True)

# HF token (for gated-but-accepted repos): env, then cached token file
_TOK = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not _TOK:
    try:
        _TOK = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    except Exception:
        _TOK = None
_AUTH = {"Authorization": f"Bearer {_TOK}"} if _TOK else {}

info = HfApi().model_info(REPO, files_metadata=True, token=_TOK)
commit = info.sha
files = [(s.rfilename, s.size or 0) for s in info.siblings]
print(f"repo={REPO} commit={commit[:10]} files={len(files)} auth={'yes' if _TOK else 'no'}", flush=True)

def fetch(url, start, end):
    h = {"Range": f"bytes={start}-{end}", **_AUTH}
    for _ in range(5):
        try:
            r = requests.get(url, headers=h, stream=True, timeout=90)
            if r.status_code in (200, 206):
                return r.content
        except Exception as e:
            last = e
    raise RuntimeError(f"chunk {start}-{end} failed: {last if '_' in dir() else '?'}")

def get_file(rel, size):
    dst = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == size and size > 0:
        print(f"  skip (complete): {rel}", flush=True); return
    url = f"https://huggingface.co/{REPO}/resolve/{commit}/{rel}"
    if size == 0:  # unknown/small -> whole
        open(dst, "wb").write(requests.get(url, headers=_AUTH, timeout=90).content); print(f"  got {rel}", flush=True); return
    ranges = [(p, min(p + CHUNK - 1, size - 1)) for p in range(0, size, CHUNK)]
    buf = bytearray(size)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, url, s, e): (s, e) for s, e in ranges}
        for fu in cf.as_completed(futs):
            s, e = futs[fu]; buf[s:e+1] = fu.result(); done += 1
            if done % 20 == 0 or done == len(ranges):
                print(f"  {rel}: {done}/{len(ranges)} chunks", flush=True)
    with open(dst, "wb") as f: f.write(buf)
    got = os.path.getsize(dst)
    assert got == size, f"size mismatch {rel}: {got} != {size}"
    print(f"  DONE {rel} ({got/1e6:.0f} MB)", flush=True)

for rel, size in sorted(files, key=lambda x: x[1]):
    get_file(rel, size)
print("ALL FILES DONE", flush=True)
