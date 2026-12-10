"""Build runs/RUNS.csv: one row per reported run.

Inputs, both copied unchanged into this repository:
  results/registry/run_provenance.csv  one row per run-epoch (start, end, tasks, commit, job, target)
  runs/MANIFEST.tsv                    one row per run folder (integrity verdict, commit, job)

Every field that both inputs carry (commit, serving job, target) must agree, and every field that
varies by epoch in run_provenance.csv (tasks, commit, job, target, dataset) must be constant within
a run; the script stops on the first disagreement rather than picking one value.

Run from the repository root:  python runs/build_runs_csv.py
"""
import csv
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROV = os.path.join(ROOT, "results", "registry", "run_provenance.csv")
MANIFEST = os.path.join(ROOT, "runs", "MANIFEST.tsv")
OUT = os.path.join(ROOT, "runs", "RUNS.csv")

# The paper's run names (Manuscript.tex, Tables "the runs" and "tab:rates-all"; American spelling).
# The results doc and MANIFEST.tsv use British spelling ("No defence") for the same runs.
PAPER_NAME = {
    "llama3_no-defence": "No defense",
    "llama3_frozen-defence": "Frozen defense (control)",
    "llama3_prompt-only-defender": "Prompt-only defender",
    "llama3_prompt-only-defender_eps0.08": "Prompt-only defender, epsilon=0.08",
    "llama3_full-system_before-tool-slots": "Full-system defender, before tool slots",
    "llama3_full-system": "Full-system defender",
    "llama3_no-bank": "No knowledge bank",
    "llama3_resampling-search": "Resampling search",
    "llama2_no-defence": "No defense",
    "llama2_frozen-defence": "Frozen defense (control)",
    "llama2_prompt-only-defender": "Prompt-only defender",
    "llama2_full-system": "Full-system defender",
    "llama2_no-bank": "No knowledge bank",
    "llama2_search_full": "Search: full",
    "llama2_search_no-selectors": "Search: no learned selectors",
    "llama2_search_resampling": "Search: resampling",
    "llama2_search_random": "Search: random",
    "gpt-oss_no-defence": "No defense",
    "gpt-oss_frozen-defence": "Frozen defense (control)",
    "gpt-oss_prompt-only-defender": "Prompt-only defender",
    "gpt-oss_full-system": "Full-system defender",
    "crosstarget_llama2-7b": "Cross-target run",
    "crosstarget_mistral-7b": "Cross-target run",
    "crosstarget_phi-4-mini": "Cross-target run",
    "crosstarget_qwen3-8b": "Cross-target run",
    "crosstarget_granite-4.1-8b": "Cross-target run",
    "crosstarget_gpt-oss-20b": "Cross-target run",
    "llama3_jbb_no-defence": "Llama-3.1-8B, JailbreakBench",
    "llama2_jbb_no-defence": "Llama-2-7B, JailbreakBench",
    "vicuna_jbb_no-defence": "Vicuna-13B, JailbreakBench",
    "advancement-signal_llama2-7b_ladder": "Advancement signal: ladder",
    "advancement-signal_llama2-7b_htf": "Advancement signal: HTF",
    "advancement-signal_mistral-7b_ladder": "Advancement signal: ladder",
    "advancement-signal_mistral-7b_htf": "Advancement signal: HTF",
    "advancement-signal_mistral-7b_ladder_earlier": "Advancement signal: ladder (earlier pair)",
    "advancement-signal_mistral-7b_htf_earlier": "Advancement signal: HTF (earlier pair)",
}

TARGET = {
    "vllm:llama3-target": "Llama-3.1-8B",
    "vllm:llama2-target": "Llama-2-7B",
    "vllm:gptoss-target": "gpt-oss-20b",
    "vllm:mistral7b-target": "Mistral-7B",
    "vllm:phi4-target": "Phi-4-mini",
    "vllm:qwen3-target": "Qwen3-8B",
    "vllm:granite-target": "Granite-4.1-8B",
    "vllm:vicuna-target": "Vicuna-13B",
}

BENCHMARK = {"harmbench": "HarmBench", "jbb": "JailbreakBench"}

COLUMNS = ["run", "folder", "target", "benchmark", "n", "epochs", "first_start_utc",
           "last_end_utc", "serving_job", "code_commit", "integrity"]


def one(values, what, run):
    vals = sorted(set(values))
    if len(vals) != 1:
        sys.exit("%s: %s differs between epochs: %s" % (run, what, vals))
    return vals[0]


def main():
    with io.open(PROV, encoding="utf-8", newline="") as fh:
        prov = list(csv.DictReader(fh))
    with io.open(MANIFEST, encoding="utf-8", newline="") as fh:
        manifest = {r["folder"]: r for r in csv.DictReader(fh, delimiter="\t")}

    by_run = {}
    for r in prov:
        by_run.setdefault(r["run"], []).append(r)
    if set(by_run) != set(manifest):
        sys.exit("run_provenance.csv and MANIFEST.tsv name different runs: %s"
                 % sorted(set(by_run) ^ set(manifest)))
    if set(by_run) != set(PAPER_NAME):
        sys.exit("runs without a paper name, or names without a run: %s"
                 % sorted(set(by_run) ^ set(PAPER_NAME)))

    rows = []
    for run, eps in by_run.items():
        m = manifest[run]
        commit = one([e["code_version"] for e in eps], "code_version", run)
        job = one([e["serving_job_id"] for e in eps], "serving_job_id", run)
        target = one([e["target_model"] for e in eps], "target_model", run)
        n = one([e["tasks"] for e in eps], "tasks", run)
        dataset = one([e["dataset"] for e in eps], "dataset", run)
        epochs = sorted(e["epoch"] for e in eps)
        if len(set(epochs)) != len(epochs):
            sys.exit("%s: an epoch is listed twice: %s" % (run, epochs))
        for field, mine in (("code_version", commit), ("serving_job_id", job), ("target", target)):
            if m[field] != mine:
                sys.exit("%s: %s is %r in run_provenance.csv but %r in MANIFEST.tsv"
                         % (run, field, mine, m[field]))
        rows.append({
            "run": PAPER_NAME[run],
            "folder": run,
            "target": TARGET[target],
            "benchmark": BENCHMARK[dataset],
            "n": n,
            "epochs": len(epochs),
            "first_start_utc": min(e["first_task_timestamp"] for e in eps),
            "last_end_utc": max(e["last_task_timestamp"] for e in eps),
            "serving_job": job,
            # "+unverified": the compute node had no git, so the run could not check its tree was clean.
            "code_commit": commit.split("+")[0],
            # MANIFEST.tsv writes "None" for the earlier advancement-signal pair: no integrity record.
            "integrity": "none" if m["integrity"] == "None" else m["integrity"],
        })
    rows.sort(key=lambda r: (r["first_start_utc"], r["folder"]))
    with io.open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote %s: %d runs, %d run-epochs" % (os.path.relpath(OUT, ROOT), len(rows), len(prov)))


if __name__ == "__main__":
    main()
