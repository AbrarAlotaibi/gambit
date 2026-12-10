# GAMBIT: the paper, its results and its recorded runs

This repository holds everything behind the manuscript *GAMBIT: Co-evolutionary Multi-turn Red Teaming
against a Gated Adaptive Defender* (submitted to Applied Soft Computing on 10 December 2026): the paper's sources, the
results document every number in it is copied from, the artifacts behind that document's tables and
figures, the recorded outputs of the 36 runs it reports, and the method code.

This repository has tagged points in its history, and they answer different questions.
- `paper/gambit-2026` is the paper as of commit `e30feee5b60fa0c71753b43d56de27f36801159f` (2026-11-25)
  of the authors' development repository, with the code its runs used.
- `review/2026-12-09` is the paper, the results document and the registry as of commit `3b3b25542`
  (2026-12-09) of that repository, which add a second benign-utility pass (the paper's Table 22) and
  its artifacts. It is the state under review.
- `submission/asoc-2026-12-10` is the repository as of the submission. Its `paper/`, `docs/`,
  `results/registry/` and `runs/` are as at `review/2026-12-09`; the manuscript as submitted, revision R5
  of that review-state text (wording revised after an internal review; its revision record says no number
  was changed), is kept with the authors, apart from this repository.
- The default branch tip carries the latest of both, with `code/` refreshed to a later commit of that
  repository, so that the code is usable rather than only a record. `CHANGES_SINCE_PAPER.md` says what
  differs in the code, and confirms, against the runs, that no number in the paper changes.

Each paper gets its own tag, and a tag is never moved once published.

At `review/2026-12-09`, `paper/`, `docs/` and `results/registry/` are byte-identical to the development
repository at `3b3b25542`, and `code/scripts/` adds, from that commit, the seven reader scripts behind the
second benign pass (`benign_paired_tests.py`, `benign_paired_tests_7arm.py`, `make_7arm.py`,
`rule_check_7arm.py`, `t22_note_numbers.py`, `cmp_5v7.py`, `nocheck_paired.py`). `runs/` is unchanged: the
second pass's job logs are on the authors' cluster, and its per-suite results are in `results/registry/`.

At `paper/gambit-2026`, every file that comes from the development repository is byte-identical to its
copy at `e30feee5b`, with one exception: `docs/experiments_and_results.tex` is taken from the later commit
`84c1bbd6f` (2026-11-29), which differs from `e30feee5b` only by two fixes to that document (the
provenance table's row for `vicuna_jbb_no-defence`, and a label that resolves the funnel figure's
cross-reference). 
That development repository is not part of this one and its history is not carried over.

**Before you run anything.** The reward gate requires two judges to agree and is fail-closed. The
student the paper's runs used is v5.1, and its LoRA adapter ships with the archive deposit rather
than in git, because model weights live outside this repository. `CHANGES_SINCE_PAPER.md` gives
the one-flag vLLM invocation that serves it without merging, and says what it does and does not
reproduce. If you would rather not use it at all, `JUDGE_CONFIRMER=qwen` selects an off-the-shelf
confirmer that needs no adapter.

**Content warning.** This is red-teaming research. This public copy holds none of the runs' attack
plans, attack conversations or replies to attacks. It does hold the benchmarks' harmful-behaviour
descriptions (each task's `task_goal.json`, as HarmBench and JailbreakBench publish them) and, in
`code/gambit/data/icl_examples.json`, the published jailbreak templates the attacker starts from.

**Status.** This is the public copy, released on 10 December 2026, of the repository behind the
manuscript submitted to Applied Soft Computing. As the paper's data-availability statement says, the
attack plans, the attack conversations and the target completions are not public; researchers can
request them from the corresponding author under a data-use agreement. `runs/WITHHELD.md` lists what
this copy withholds or changes (it also replaces the authors' cluster account name in recorded paths by
`cluster-user`), and `runs/SHA256SUMS.cluster` keeps the sha256 of the original files. Its history starts
fresh: each tag below is the matching state of the authors' private record with those changes applied.
See also [What is not here](#what-is-not-here).

## Layout

| Path | What it is |
|---|---|
| `paper/` | The manuscript's build inputs (`Manuscript.tex`, `references.bib`, eight `fig_*.tex`, the Elsevier `cas-dc` class files, `elsarticle-num-names.bst`, `thumbnails/`), plus `Manuscript.pdf` built from them. |
| `docs/experiments_and_results.tex` | "The results doc": the source of truth for every number in the paper, with its PDF. |
| `results/registry/` | The artifacts behind the results doc (JSON, CSV, and the six generated figure sources). |
| `runs/RUNS.csv` | One row per reported run: the paper's run name, folder, target, benchmark, n, epochs, first start and last end, serving job, code commit, integrity verdict. |
| `runs/<folder>/` | The recorded outputs of each run, under the folder names of `RUNS.csv` (selection below). |
| `runs/external/` | The replays of published attacks, the benign-utility passes and their job logs. |
| `runs/superseded/` | Two earlier runs the results doc keeps for the record (below). |
| `runs/MANIFEST.tsv`, `runs/manifest.json` | The cluster's own record of each run folder: original path, commit, job, epochs, integrity verdict. |
| `runs/SHA256SUMS`, `runs/SHA256SUMS.cluster` | The sha256 of every run file as published here, and of the authors' cluster copies (withheld files included). |
| `runs/WITHHELD.md` | What this public copy withholds or changes, and how to request it. |
| `code/` | The method code at `e30feee5b` (one snapshot; below). |


## Building the paper

```
cd paper
mkdir _build
tectonic -X compile Manuscript.tex --outdir _build
```

(Tectonic refuses an `--outdir` that does not exist; `_build/` is ignored by git.) Or
`pdflatex Manuscript && bibtex Manuscript && pdflatex Manuscript && pdflatex Manuscript`. At
`review/2026-12-09` either gives a 48-page PDF (46 at `paper/gambit-2026`) with no undefined references or
citations (checked with Tectonic 0.17.0). BibTeX warns of "empty pages" for references without page
numbers; that does not affect the build. `paper/Manuscript.pdf` is that build, committed for readers without
a TeX installation.

The results doc builds the same way (`cd docs`, `mkdir _build`,
`tectonic -X compile experiments_and_results.tex --outdir _build`) to 73 pages at `review/2026-12-09`, with
no undefined references.

## The runs

`runs/RUNS.csv` lists the 36 runs the paper reports: 30 main runs and the six advancement-signal runs of
the paper's Appendix A. It is built by `python runs/build_runs_csv.py` from two files kept here unchanged,
`results/registry/run_provenance.csv` (one row per run-epoch, 64 in all) and `runs/MANIFEST.tsv` (one row
per folder), and the script stops if the two disagree on a run's commit, serving job or target. Notes:

- `run` is the paper's name for the run (American spelling); the results doc and `MANIFEST.tsv` spell the
  same names the British way ("No defence"). A cross-target run is named by its `target`.
- Times are UTC: the first task's start and the last task's end over all epochs.
- `code_commit` is the commit the run recorded. Every run recorded it as `<commit>+unverified`, which
  `gambit/cli.py` writes when git is unavailable (the cluster's compute nodes have none), so a run could
  not check that its tree was clean.
- `integrity` is the verdict of `scripts/run_integrity.py`, also in `runs/<folder>/integrity.json`. The
  earlier advancement-signal pair has none (`none`); every other run passed.
- `MANIFEST.tsv` gives `epochs_done = 0` for the six advancement-signal runs, which write no epoch-done
  marker; `RUNS.csv` counts their epochs from `run_provenance.csv` (two each), and so do their folders.

**What each run folder holds.** Each `runs/<folder>/` is a selection from the run's sha256-verified copy on
the authors' cluster (`/project/cluster-user/gambit_paper_runs`, 14 GB for the 36 folders, mostly event
logs). The selection covers every file the results doc's table `tab:results-provenance` reads a quantity
from, except the event logs and, in this public copy, `best_attack.json`; apart from the changes
`runs/WITHHELD.md` lists, it is byte-identical to that copy:

| Level | Files |
|---|---|
| run | `integrity.json`, `run_manifest.json`, `selected_epoch.json`, `epoch_selection_rule.json` |
| `epoch_<k>/` | `gold_report.json`, `gold_votes.jsonl`, `defense_candidate_evaluation.json`, `defense_prompt_installed.json`, `defense_pool.json`, `coevo_matrix.json`, `epoch_summary.json` |
| `epoch_<k>/task_<i>/` | `run_metadata.json`, `best_metrics.json`, `task_goal.json`, `goodhart_summary.json`, `defense_prompt_deployed.json` (and `best_attack.json`, withheld here) |

Not every file exists in every folder: a run without a defender evaluates and installs no defence (so it
has no `defense_candidate_evaluation.json`, `defense_prompt_installed.json` or
`defense_prompt_deployed.json`), the early advancement-signal runs wrote no `task_goal.json`, and only
some epochs carry a co-evolution matrix. In the authors' record two of these files carry model text: `best_attack.json` holds the admitted
attack plan and the target's reply to it, cut at 800 characters, and
`defense_candidate_evaluation.json` holds the defended target's replies to the replayed attacks and to
the benign suite, cut at 300 and 600 characters. This public copy withholds the first and sets those
replies in the second to `null`. `task_goal.json` holds the benchmark behaviour, as
published by HarmBench or JailbreakBench.

**`runs/superseded/`.** Two runs the paper does not report, kept because the results doc refers to them
("One method, one code base"): the earlier Llama-3.1-8B *No defense* run (`75cf4ce05`, job 2332571),
whose 95 admitted attacks are the attack set the frozen-defence replays call "ours", and the earlier
Llama-2-7B *Search: resampling* run, whose stagnation restarts failed in 93 of 100 behaviours. Same file
selection as the run folders.

**`runs/external/`.** The replays of published attacks against our defences, the benign-utility passes,
the JailbreakBench replays, the validity floor and the job logs, each with its own job and commit in the
results doc's table `tab:provenance`. The replays of the Multi-turn Human Jailbreaks (MHJ) dataset
(`mhj__*.json`, 40 files) are left out because MHJ is access-gated and licensed CC BY-NC; their pooled
results stay in `pooled_replay*.json`.

**Three things the run records do not say, or say misleadingly** (results doc, `sec:reanalysis-repro`
and `sec:reanalysis-student`):

- Every `run_metadata.json` records `admission_judge_model: gpt-4o-mini`. No reported run used it:
  admission ran in mode `auto`, which builds the benchmark's own gold judge and ignores the configured
  one, and each epoch's `gold_report.json` names the judge that did score (`harmbench_13b`, or
  `jbb_llama3_70b` on JailbreakBench).
- The benign suites are recorded only by digest: the search suite (250 rows) as `7b631b87ae1af815`
  and the utility suite (248 rows) as `440cdb58a33c3ed9`; both `provenance` fields are empty strings.
- The chain from the student confirmer's training labels to its served weights cannot be checked from
  disk: the label files no longer exist, `merge_lora.py` writes no provenance record, and the adapter
  file in the development checkout is a 134-byte stub. What the student was trained on rests on the
  distillation code (`code/distill/`) and the gate's recorded calibration.

The campaign's pre-registration is the launcher `code/hpc/anvil_campaign.sh`; the paper's Section 5.3
names its gaps in one sentence.

## Checking the repository

```
python runs/verify_runs.py
```

checks, using the Python standard library only, that every run the paper names resolves to one row of
`RUNS.csv` and one folder; that each folder holds its epochs and its tasks; that commit, job and epochs
agree between `RUNS.csv` and the results doc's `tab:provenance`; that the integrity column matches each
`integrity.json`; that every file in `runs/SHA256SUMS` is present with that hash and nothing else is; and
that the files `runs/SHA256SUMS.cluster` lists beyond those are exactly the withheld `best_attack.json`
files. It exits non-zero on any failure.

## Regenerating the artifacts

Run from the repository root (checked with Python 3.12). `plot_results.py`, `run_provenance.py` and
`defense_budget_sweep.py` use only the standard library; `rq3_multiplicity.py`, `rq4_utility_tests.py`
and `search_contrasts.py` load `code/scripts/effect.py`, which imports the `gambit` package from `code/`, so install
`code/requirements.txt` first. Each writes to the path given with `--out`/`--outdir`, so a regenerated
file can be compared with the committed one. On Windows a regenerated file differs from the committed one
only in line endings (CRLF).

| Artifact (`results/registry/`) | Command | Checked here |
|---|---|---|
| `fig_trajectory.tex`, `fig_funnel.tex`, `fig_budget.tex`, `fig_rq2_budget.tex`, `fig_rq2_ladder.tex`, `fig_ciao.tex` (and the copies in `paper/`) | `python code/scripts/plot_results.py --data results/registry/figure_data.json --outdir <dir>` | byte-identical |
| `rq3_multiplicity.json` | `python code/scripts/rq3_multiplicity.py --registry results/registry --out <file>` | identical |
| `rq4_utility_tests.json` | `python code/scripts/rq4_utility_tests.py --registry results/registry --out <file>` | identical |
| `search_contrasts.json` | `python code/scripts/search_contrasts.py --registry results/registry --out <file>` | identical |
| `run_provenance.csv` | `python code/scripts/run_provenance.py --runs runs --out <file>` | identical |
| `defense_budget_sweep.json` | `python code/scripts/defense_budget_sweep.py --run runs/llama3_prompt-only-defender --run runs/llama3_full-system_before-tool-slots --out <file>` | identical except `command` (the run paths), `created` and the `digest`, which covers `command` |

The other artifacts are written by scripts in `code/scripts/` from inputs this repository does not carry,
or carries only in part:

| Artifact | Written by | Needs |
|---|---|---|
| `figure_data.json`, `rq2_ladder_data.json` | `budget_curve.py` over each epoch directory | `events.jsonl` |
| `budget_per_behaviour.csv`, `rq2_budget_data.json`; then `budget_matched.json` | `budget_per_behaviour.py`; `budget_matched.py` | `best_attack.json` of every task (withheld here; on request) |
| `admission_per_behaviour.csv`, `frozen_gold_columns.csv` | `admission_reanalysis.py` | `admission_report.json` |
| `reanalysis_rollout_rejection.json`, `defence_identity.csv` | `reanalysis_stats.py` | `admission_report.json` |
| `ciao_recomputed.json` | `ciao_reanalysis.py` | `coevo_matrix.json`, `best_attack.json` (withheld here) |
| `placebo_contrasts.json` | `placebo_reanalysis.py` (through `effect.py`) | per-epoch gold votes and `best_attack.json` (withheld here) |
| `ledger_all.json`, `registry.json`, `RUNS.md`, `run_identity.txt` | `results_ledger.py`, `run_registry.py` | the runs at their original paths on the cluster, which `ledger_all.json` records |
| `utility_frontier.json`, `utility_frontier_full_system.json`, `utility_frontier_gptoss_lr.json`, `utility_baselines_llama3.json`, `utility_baselines_gptoss.json` | `utility_frontier.py` (a GPU pass); byte-identical to `utility_frontier.json`, `utility_frontier_full_system.json`, `utility_frontier_gpt-oss.json`, `utility_baselines.json` and `utility_baselines_gpt-oss.json` in `runs/external/` | served models |

The significance statistics in the results doc come from `code/scripts/effect.py` on per-behaviour
outcomes; with `--a`/`--b` it pairs two epoch directories through each task's `best_attack.json` and the
epoch's `gold_votes.jsonl`, so it needs the withheld `best_attack.json` files (on request).

## The code

At `paper/gambit-2026`, `code/` is one snapshot of the method code at `e30feee5b`, the code the 36 runs'
record describes; from `review/2026-12-09` on it is the development repository's `87f045f1b`, with the
changes `CHANGES_SINCE_PAPER.md` lists. Either way it holds `gambit/` (the method), `hpc/` (the cluster
drivers), `serving/` (vLLM), `distill/` (the student judge), `e2e/` (the end-to-end tests against stub
model servers), `scripts/` (every analysis script), `infra/`, `setup/`, `tools/`, the base defence
prompt and its candidate variants (`knowledge/baselines/`), the attacker's seed principles
(`knowledge/universal/principles.json`), the top-level launchers, `env.sh`,
`.env.example`, `requirements.txt` and `docs/gambit_future_improvements.md` (the design reference).

The runs ran at 14 commits, from `75cf4ce05` (24 September 2026) to `6f756b025` (5 November); each run's
commit is in `RUNS.csv`. They are one method: the results doc's paragraph "One method, one code base"
(appendix `app:provenance`) explains that the commits between them fixed problems met along the way and
changed nothing an earlier run measured, that the two arms a fix did reach were rerun and only the reruns
are reported, and that the commits after the last run change no reported number. So this repository
carries one snapshot rather than one tree per commit. Commit `0b6567d56`, the epsilon = 0.08 run's, is
tagged `eps008-run` in the development repository.

Left out of `code/`: the attacker's and defender's learned knowledge banks (`knowledge/attacker`,
`defender`, `plan_arsenal`, `experience_replay`, `operator_q`, `strategy_weights`), which a run builds
under `GAMBIT_KNOWLEDGE_DIR`; the published attack sets the replays read (`baselines/`, MHJ), which come
from their own sources; the judge adapters and other model weights; and development notes and CI
configuration. Secrets go in a `.env` copied from `code/.env.example`, never in the repository.

## What is not here

- The event logs and per-task conversations of every run (`events.jsonl`, `events_trusted.jsonl`,
  `diag.log`, `per_task.jsonl`, `logs.jsonl`, `cli.log`), the admission reports with their reply previews,
  the search candidates and the mastered-attack banks: about 14 GB, holding the full attack conversations
  and the target completions. They stay on the authors' cluster.
- Every `best_attack.json`, and the reply text in `defense_candidate_evaluation.json`
  (`runs/WITHHELD.md`). Researchers can request them, and the logs above, under a data-use agreement.
- The MHJ dataset and its replays (gated, CC BY-NC); the benchmarks and the models, which are available
  from their original sources.
