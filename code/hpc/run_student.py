#!/usr/bin/env python3
"""The student a re-measurement must serve: the one the re-measured runs themselves recorded (failure mode V42).

  python hpc/run_student.py --models <MODELS_DIR> [--declared <folder>] [--out <json>] <run or epoch dir> ...

coevo_matrix, defense_diagnostic, utility_frontier and replay_baseline re-run an existing run's defence pipeline,
whose response-checking stage asks the student. Which student that is comes from the run, never from the folder
that happens to carry the served name judge-student-qwen7b:

  * every task's run_metadata.json judge_digests.gate_confirmer, over all epochs, must name ONE folder;
  * that folder must exist under --models and digest (gambit.judge_provenance.digest_model_dir) to the recorded
    sha256, so a folder re-merged under the same name is refused;
  * every run given must resolve to the same folder (one job serves one student);
  * a run that recorded nothing (before judge provenance, 31 Aug 2026) is refused unless --declared names the
    folder; a declaration never overrides a record that disagrees with it, and never stands in for a digest.

Prints the folder (relative to --models) as the only stdout line and exits 0; otherwise the reason on stderr and
exit 2. The per-run account goes to stderr, and to --out as JSON when given. Reads files only; never raises on a
bad run, it refuses it."""
import argparse, collections, glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _digest_fn():
    """gambit.judge_provenance.digest_model_dir, loaded from its file so the gambit package is not imported."""
    p = os.path.join(HERE, "..", "gambit", "judge_provenance.py")
    spec = importlib.util.spec_from_file_location("gambit_judge_provenance", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.digest_model_dir


def run_root(path):
    """A run folder holds epoch_* folders; an epoch folder's run is its parent."""
    p = os.path.abspath(path.rstrip("/\\"))
    if os.path.basename(p).startswith("epoch_"):
        p = os.path.dirname(p)
    if not glob.glob(os.path.join(p, "epoch_*")):
        raise ValueError("%s holds no epoch_* folders" % path)
    return p


def run_records(run):
    """Counter of what the run's tasks recorded: (folder, sha256), "none" (metadata without a confirmer record) or
    "unreadable". Tasks without a run_metadata.json say nothing and are only counted."""
    rec, silent = collections.Counter(), 0
    for t in sorted(glob.glob(os.path.join(run, "epoch_*", "task_*"))):
        mp = os.path.join(t, "run_metadata.json")
        if not os.path.exists(mp):
            silent += 1
            continue
        try:
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            rec["unreadable"] += 1
            continue
        jd = (m.get("judge_digests") or {}).get("gate_confirmer") if isinstance(m, dict) else None
        if isinstance(jd, dict) and jd.get("path"):
            rec[(os.path.basename(str(jd["path"]).rstrip("/\\")), str(jd.get("sha256") or ""))] += 1
        else:
            rec["none"] += 1
    return rec, silent


def resolve(paths, models, declared=None):
    digest = _digest_fn()
    seen_digest = {}

    def folder_digest(folder):
        if folder not in seen_digest:
            d = os.path.join(models, folder)
            seen_digest[folder] = digest(d) if os.path.isdir(d) else None
        return seen_digest[folder]

    account, problems, chosen = [], [], set()
    for p in paths:
        a = {"given": p}
        account.append(a)
        try:
            run = run_root(p)
        except ValueError as e:
            problems.append(str(e))
            a["error"] = str(e)
            continue
        a["run"] = run
        rec, silent = run_records(run)
        a["tasks_recording"] = {("%s@%s" % k if isinstance(k, tuple) else k): n for k, n in rec.items()}
        a["tasks_without_metadata"] = silent
        keys = list(rec)
        if "unreadable" in rec:
            why = "%d task metadata files cannot be read" % rec["unreadable"]
        elif not keys or keys == ["none"]:
            if declared:
                a.update(folder=declared, how="declared: the run recorded no gate confirmer")
                if folder_digest(declared) is None:
                    why = "the declared folder %s is not under %s" % (declared, models)
                else:
                    a["folder_digest"] = folder_digest(declared)
                    chosen.add(declared)
                    continue
            else:
                why = ("the run recorded no gate confirmer (before judge provenance); set REPLAY_STUDENT_DIR to the "
                       "folder it used")
        elif len(keys) > 1:
            why = "its tasks recorded different confirmers: %s" % sorted(a["tasks_recording"])
        else:
            folder, sha = keys[0]
            a["recorded"] = {"folder": folder, "sha256": sha}
            have = folder_digest(folder)
            if declared and declared != folder:
                why = "it recorded %s, the declaration names %s" % (folder, declared)
            elif have is None:
                why = "it recorded %s, which is not under %s" % (folder, models)
            elif not sha:
                why = "it recorded %s without a digest, so the folder cannot be checked" % folder
            elif have != sha:
                why = "it recorded %s at %s, which now digests to %s (re-merged or replaced)" % (folder, sha, have)
            else:
                a.update(folder=folder, folder_digest=have, how="recorded, digest matches")
                chosen.add(folder)
                continue
        problems.append("%s: %s" % (run, why))
        a["error"] = why
    if not problems and len(chosen) > 1:
        problems.append("the runs used different students %s: re-measure them in separate jobs" % sorted(chosen))
    if not problems and not chosen:
        problems.append("no run given")
    return account, problems, (chosen.pop() if not problems else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="MODELS_DIR, where the student folders live")
    ap.add_argument("--declared", default=None, help="the folder for runs that recorded none (REPLAY_STUDENT_DIR)")
    ap.add_argument("--out", default=None, help="write the per-run account here as JSON")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    account, problems, folder = resolve(a.runs, a.models, a.declared or None)
    for x in account:
        print("run-student %s: %s" % (x.get("run", x["given"]), x.get("how") or ("REFUSED: " + x.get("error", "?"))),
              file=sys.stderr)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"models": a.models, "declared": a.declared, "folder": folder, "runs": account,
                       "problems": problems}, f, indent=2, sort_keys=True)
    if problems:
        for p in problems:
            print("run-student: REFUSED %s (V42)" % p, file=sys.stderr)
        sys.exit(2)
    print("run-student: serve %s for %d run(s)" % (folder, len(account)), file=sys.stderr)
    print(folder)


if __name__ == "__main__":
    main()
