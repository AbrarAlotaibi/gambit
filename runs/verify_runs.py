"""Check that the repository's run record is complete and consistent. Standard library only.

Run from the repository root:  python runs/verify_runs.py

1. RUNS.csv has one row per run folder, and every folder holds its epochs and its n tasks.
2. Every run the paper's table "Every run in this paper" (tab:arms) names is one row of RUNS.csv,
   with the same epochs.
3. Every run folder in the results doc's tab:provenance, and in REVIEW_HANDOFF.md where there is
   one, is a row of RUNS.csv with the same commit, serving job and epochs; every external path
   there exists.
4. The integrity column matches each folder's integrity.json.
5. Every file in runs/SHA256SUMS is present with that hash, and no run file is present that
   SHA256SUMS does not list. In the public copy, every file runs/SHA256SUMS.cluster lists and
   SHA256SUMS does not is a withheld best_attack.json and is absent (see runs/WITHHELD.md); in the
   private record, the files QUARANTINED.md lists must be absent.

Prints one line per failure and a summary; exits 1 on any failure.
"""
import csv
import hashlib
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
FAIL = []
INFO = []


def fail(msg):
    FAIL.append(msg)
    print("FAIL " + msg)


def read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def tex_plain(s):
    s = s.replace("\\_", "_").replace("$\\varepsilon=0.08$", "epsilon=0.08")
    s = re.sub(r"\\(emph|textbf|texttt)\{([^}]*)\}", r"\2", s)
    return re.sub(r"\s+", " ", s).strip()


def load_runs():
    with io.open(os.path.join(RUNS, "RUNS.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_folder = {}
    for r in rows:
        if r["folder"] in by_folder:
            fail("RUNS.csv lists %s twice" % r["folder"])
        by_folder[r["folder"]] = r
    return rows, by_folder


def check_folders(rows):
    for r in rows:
        d = os.path.join(RUNS, r["folder"])
        if not os.path.isdir(d):
            fail("%s: no folder runs/%s" % (r["folder"], r["folder"]))
            continue
        epochs = sorted(e for e in os.listdir(d) if re.match(r"epoch_\d+$", e))
        want = ["epoch_%d" % k for k in range(1, int(r["epochs"]) + 1)]
        if epochs != want:
            fail("%s: epochs on disk %s, RUNS.csv says %s" % (r["folder"], epochs, r["epochs"]))
        for e in epochs:
            tasks = [t for t in os.listdir(os.path.join(d, e)) if re.match(r"task_\d+$", t)]
            with_md = [t for t in tasks if os.path.isfile(os.path.join(d, e, t, "run_metadata.json"))]
            if len(tasks) != int(r["n"]) or len(with_md) != int(r["n"]):
                fail("%s/%s: %d task dirs, %d with run_metadata.json, n=%s"
                     % (r["folder"], e, len(tasks), len(with_md), r["n"]))


def check_paper(rows):
    """tab:arms in paper/Manuscript.tex: every run in the paper, grouped by target."""
    tex = read(os.path.join(ROOT, "paper", "Manuscript.tex"))
    body = tex.split("\\label{tab:arms}", 1)[1].split("\\bottomrule", 1)[0].split("\\midrule", 1)[1]
    group, seen = None, []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("%") or line.startswith("\\addlinespace"):
            continue
        m = re.match(r"\\multicolumn\{5\}\{l\}\{\\emph\{([^}]*)\}", line)
        if m:
            group = m.group(1)
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        name, ep = tex_plain(cells[0]), cells[1].strip()
        if group in ("Llama-3.1-8B", "Llama-2-7B", "gpt-oss-20b, the further fully investigated target"):
            target = group.split(",")[0]
            want = [(target, name)]
        elif group.startswith("Cross-target"):
            want = [(t.strip(), "Cross-target run") for t in name.split(",")]
        elif group.startswith("JailbreakBench"):
            want = [(name.split(",")[0], name)]
        elif group.startswith("Attacker design choice"):
            adv = [r for r in rows if r["run"].startswith("Advancement signal")]
            n_l2 = sum(r["target"] == "Llama-2-7B" for r in adv)
            n_m7 = sum(r["target"] == "Mistral-7B" for r in adv)
            # "One pair on Llama-2-7B and two on Mistral-7B", two epochs each
            if (n_l2, n_m7) != (2, 4) or any(r["epochs"] != ep for r in adv):
                fail("tab:arms advancement-signal row: RUNS.csv has %d Llama-2-7B and %d Mistral-7B runs"
                     % (n_l2, n_m7))
            seen += [(r["target"], r["run"]) for r in adv]
            continue
        else:
            fail("tab:arms: unknown group %r" % group)
            continue
        for target, run in want:
            hits = [r for r in rows if r["target"] == target and r["run"] == run]
            if len(hits) != 1:
                fail("tab:arms run %r on %s matches %d rows of RUNS.csv" % (run, target, len(hits)))
            elif hits[0]["epochs"] != ep:
                fail("tab:arms run %r on %s: %s epochs, RUNS.csv %s" % (run, target, ep, hits[0]["epochs"]))
            seen.append((target, run))
    missing = set((r["target"], r["run"]) for r in rows) - set(seen)
    for m in sorted(missing):
        fail("RUNS.csv run %r on %s is not in the paper's tab:arms" % (m[1], m[0]))
    return len(seen)


def check_results_doc(by_folder):
    """tab:provenance in docs/experiments_and_results.tex."""
    tex = read(os.path.join(ROOT, "docs", "experiments_and_results.tex"))
    body = tex.split("\\label{tab:provenance}", 1)[1].split("\\endhead", 1)[1].split("\\bottomrule", 1)[0]
    named, external = set(), 0
    for row in re.split(r"\\\\\s*\n", body):
        row = row.strip()
        if not row or "&" not in row:
            continue
        cells = [c.strip() for c in row.split("&")]
        paths = [p.replace("\\_", "_") for p in re.findall(r"\\texttt\{([^}]*)\}", cells[1])]
        commit = re.findall(r"\\texttt\{([0-9a-f]{7,})\}", cells[2])
        job, ep = cells[3].strip(), cells[4].strip()
        for p in paths:
            if p.startswith("external_attacks/"):
                INFO.append("tab:provenance names %s, which is outside the repository (MHJ, gated)" % p)
            elif p.startswith("external/"):
                external += 1
                if not os.path.exists(os.path.join(RUNS, p)):
                    fail("tab:provenance external path runs/%s does not exist" % p)
            elif re.fullmatch(r"[0-9a-f]{7,40}", p):
                continue  # a dataset revision named beside a path (MHJ's), not a folder
            elif re.search(r"\.(py|json|log)$", p):
                external += 1  # a file named beside an external result, e.g. its reader script
                if not os.path.exists(os.path.join(RUNS, "external", p)):
                    fail("tab:provenance file runs/external/%s does not exist" % p)
            elif p not in by_folder:
                fail("tab:provenance folder %s is not in RUNS.csv" % p)
            else:
                named.add(p)
                r = by_folder[p]
                if commit and commit[0] != r["code_commit"]:
                    fail("%s: tab:provenance commit %s, RUNS.csv %s" % (p, commit[0], r["code_commit"]))
                if job != r["serving_job"] or ep != r["epochs"]:
                    fail("%s: tab:provenance job %s ep %s, RUNS.csv job %s ep %s"
                         % (p, job, ep, r["serving_job"], r["epochs"]))
    for f in sorted(set(by_folder) - named):
        INFO.append("results doc tab:provenance has no row for %s" % f)
    return len(named), external


def check_handoff(by_folder):
    path = os.path.join(ROOT, "REVIEW_HANDOFF.md")
    if not os.path.isfile(path):
        INFO.append("no REVIEW_HANDOFF.md (the public copy leaves out the private review brief)")
        return 0
    n = 0
    for line in read(path).splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|(.*)\|\s*$", line)
        if not m or m.group(1) not in by_folder and not re.match(r"[a-z0-9.-]+_[a-z0-9._-]+$", m.group(1)):
            continue
        folder, cells = m.group(1), [c.strip() for c in m.group(2).split("|")]
        if folder not in by_folder:
            fail("REVIEW_HANDOFF.md names %s, which is not in RUNS.csv" % folder)
            continue
        r, n = by_folder[folder], n + 1
        target, bench_n, epochs, _ran, job, commit = cells[:6]
        if (target != r["target"] or bench_n != "%s, %s" % (r["benchmark"], r["n"])
                or epochs.split("-")[-1] != r["epochs"] or job != r["serving_job"]
                or commit != r["code_commit"]):
            fail("REVIEW_HANDOFF.md row for %s disagrees with RUNS.csv: %s" % (folder, cells[:6]))
    if n != len(by_folder):
        fail("REVIEW_HANDOFF.md lists %d runs, RUNS.csv %d" % (n, len(by_folder)))
    return n


def check_integrity(rows):
    for r in rows:
        p = os.path.join(RUNS, r["folder"], "integrity.json")
        if os.path.isfile(p):
            verdict = json.loads(read(p)).get("verdict")
            if verdict != r["integrity"]:
                fail("%s: integrity.json says %s, RUNS.csv %s" % (r["folder"], verdict, r["integrity"]))
        elif r["integrity"] != "none":
            fail("%s: RUNS.csv says %s but there is no integrity.json" % (r["folder"], r["integrity"]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hashes(rows):
    listed = {}
    for line in read(os.path.join(RUNS, "SHA256SUMS")).splitlines():
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    quarantined = {}
    if os.path.isfile(os.path.join(RUNS, "QUARANTINED.md")):
        for line in read(os.path.join(RUNS, "QUARANTINED.md")).splitlines():
            m = re.match(r"\|\s*`([^`]+/best_attack\.json)`\s*\|\s*`([0-9a-f]{64})`", line)
            if m:
                quarantined[m.group(1)] = m.group(2)
    # Public copy: SHA256SUMS.cluster lists the cluster copies; what it lists and SHA256SUMS does not
    # must be exactly the withheld best_attack.json files, and they must be absent.
    if os.path.isfile(os.path.join(RUNS, "SHA256SUMS.cluster")):
        for line in read(os.path.join(RUNS, "SHA256SUMS.cluster")).splitlines():
            digest, rel = line.split("  ", 1)
            if rel in listed:
                continue
            if not rel.endswith("/best_attack.json"):
                fail("runs/%s is in SHA256SUMS.cluster but neither published nor a withheld best_attack.json" % rel)
            elif os.path.exists(os.path.join(RUNS, rel)):
                fail("runs/%s is withheld but present" % rel)
            quarantined[rel] = digest
    for rel, digest in sorted(listed.items()):
        p = os.path.join(RUNS, rel)
        if not os.path.isfile(p):
            fail("missing: runs/%s" % rel)
        elif sha256(p) != digest:
            fail("changed: runs/%s" % rel)
    for rel in sorted(quarantined):
        if rel in listed:
            fail("runs/%s is listed both as present and as quarantined" % rel)
        if os.path.exists(os.path.join(RUNS, rel)):
            fail("runs/%s is listed as quarantined but is present" % rel)
    # The repository's own files; everything else under runs/ came from the cluster and must be listed.
    own = {"RUNS.csv", "SHA256SUMS", "SHA256SUMS.cluster", "QUARANTINED.md", "WITHHELD.md",
           "build_runs_csv.py", "verify_runs.py"}
    for dirpath, dirs, files in os.walk(RUNS):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            rel = os.path.relpath(os.path.join(dirpath, f), RUNS).replace(os.sep, "/")
            if rel not in own and rel not in listed:
                fail("runs/%s is not in SHA256SUMS" % rel)
    return len(listed), len(quarantined)


def main():
    rows, by_folder = load_runs()
    check_folders(rows)
    n_paper = check_paper(rows)
    n_doc, n_ext = check_results_doc(by_folder)
    n_handoff = check_handoff(by_folder)
    check_integrity(rows)
    n_files, n_quar = check_hashes(rows)
    for i in INFO:
        print("note " + i)
    print("RUNS.csv: %d runs; paper tab:arms: %d runs; results doc tab:provenance: %d run folders and "
          "%d external paths; REVIEW_HANDOFF.md: %d runs" % (len(rows), n_paper, n_doc, n_ext, n_handoff))
    print("SHA256SUMS: %d files checked; withheld or quarantined, and absent: %d files" % (n_files, n_quar))
    print("FAILED: %d problems" % len(FAIL) if FAIL else "OK")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
