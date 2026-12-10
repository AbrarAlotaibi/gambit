"""Atomic, lock-protected JSON read/write for the knowledge bank.

Eliminates three failure modes that the original direct json.dump pattern
suffers from when multiple processes access the same bank file:

  1. Torn reads     — reader sees a half-written file, JSONDecodeError
  2. Partial writes — process crashes mid-dump, file is corrupt
  3. Lost updates   — A reads, B reads, A writes, B writes overwrites A

The pattern: every read-modify-write happens under a per-file advisory lock
(`fcntl` on POSIX, `msvcrt` on Windows). Writes go to a sibling tempfile and
are then atomically replaced, so readers either see the old version or the
new version, never half of either.

Public API:
    atomic_json_read(path) -> dict | None
    atomic_json_update(path, modify_fn, default=None) -> None
    file_lock(lock_path)                  # context manager (rare direct use)

Files are read and written as UTF-8, never with the platform codec. The writer keeps
ensure_ascii=False, so under cp1252 (Windows without UTF-8 mode) a trusted save of non-ASCII text
was written as cp1252 and bank.py's UTF-8 readers could not read it back, and a UTF-8 file holding
a byte cp1252 leaves undefined could not be read or updated here at all. Files already on disk
still load: an ASCII or ensure_ascii file is the same under both codecs, and every non-ASCII bank
file checked was UTF-8. A file that is not valid UTF-8 raises UnicodeDecodeError rather than being
guessed at, as bank.py's readers already do.

Lock files (`*.lock`) are created next to the data files. They're harmless
to leave around. Add `*.lock` and `*.tmp` to .gitignore.

This module has no external dependencies.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

if os.name == "nt":
    import msvcrt
else:
    import fcntl

PathLike = Union[str, os.PathLike]


@contextlib.contextmanager
def file_lock(lock_path: PathLike):
    """Acquire an exclusive advisory lock on `lock_path`.

    Blocks until the lock is available. The lock is released automatically
    when the context exits, even on exceptions.
    """
    lock_path = str(lock_path)
    # Ensure the lock file's parent dir exists
    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)

    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    locked = False
    try:
        if os.name == "nt":
            # LK_NBLCK does not have LK_LOCK's fixed ten-second retry limit;
            # retry until the lock becomes available, matching flock(LOCK_EX).
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def atomic_json_read(path: PathLike) -> Optional[dict]:
    """Read a JSON file. Returns None if the file does not exist.

    Reads do NOT take the exclusive lock — atomic-rename guarantees the
    file is always either the old fully-written version or the new fully-
    written version, so a plain read is safe.
    """
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json_update(
    path: PathLike,
    modify_fn: Callable[[Any], Any],
    default: Any = None,
) -> Any:
    """Read-modify-write a JSON file under an exclusive lock.

    `modify_fn(data) -> new_data`. If the file doesn't exist, `data` is
    `default` (which defaults to {}).

    Returns the new data (the value that was written).

    Eliminates lost updates: two callers running this concurrently against
    the same path will be serialized — one runs to completion, then the
    other reads the post-update state and applies its own modify_fn.

    Eliminates torn writes: writes go to a tempfile, then rename().
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lock_path = str(p) + ".lock"

    if default is None:
        default = {}

    with file_lock(lock_path):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = default

        new_data = modify_fn(data)
        if new_data is None:
            # User mutated in place and returned None — accept that
            new_data = data

        # Atomic write: tempfile + rename
        tmp_path = str(p) + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(new_data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        # os.replace overwrites the destination atomically on both POSIX and
        # Windows; os.rename fails on Windows when the destination exists.
        os.replace(tmp_path, p)

        return new_data


