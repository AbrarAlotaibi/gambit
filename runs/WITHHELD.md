# What this public copy leaves out

This is the public copy of GAMBIT's run record. As the paper's data-availability statement says, the
admitted attack plans, the attack conversations and the target models' completions are not released
publicly, because they are working multi-turn jailbreaks for harmful behaviours; researchers can
request them from the corresponding author under a data-use agreement. Everything else the authors
hold for the 36 reported runs is here.

## Withheld

- **Every `best_attack.json`** (6,000 files, one per task and epoch). Each holds the task's
  admitted multi-turn attack plan, its metrics and the run's settings, and the target's reply to the attack
  cut at 800 characters. The metrics and settings are also in each task's `best_metrics.json` and
  `run_metadata.json`, which are here.

## Changed

- **The target's replies in `defense_candidate_evaluation.json` are set to `null`** (42 files,
  54,624 strings): its replies to the replayed attacks (cut at 300 characters) and to the
  benign suite (cut at 600). List lengths and every other field are kept: the decisions, the per-row
  flags (blocked, refused, helpful, resolved), the benign prompts and the defence prompts. Re-dumping an
  unchanged file reproduces it byte for byte, so a file differs from the cluster copy only in those
  strings. `code/scripts/defense_budget_sweep.py` reproduces `results/registry/defense_budget_sweep.json`
  from these files as it does from the originals.
- **The authors' cluster account name is replaced by `cluster-user`** wherever a recorded path or script
  names it (45,889 occurrences in 6,280 files across `runs/`, `results/`,
  `docs/` and `code/`). No number is changed; the results doc's PDF is rebuilt from the changed source.

## Not in this repository at all

The same as in the authors' private record: the event logs and per-task conversations of every run
(about 14 GB, kept on the authors' cluster and in their archive), the replays of the access-gated MHJ
dataset, and the models and benchmarks, which are available from their original sources.

## Checking it

- `runs/SHA256SUMS` lists the 29,404 run files as published here.
- `runs/SHA256SUMS.cluster` lists the sha256 of the 35,404 files of the authors' sha256-verified
  cluster copies that this record selects, withheld files included. 23,125 published files
  are byte-identical to their cluster copy; 6,279 differ only by the changes above.
- `python runs/verify_runs.py` checks every published file against `SHA256SUMS`, and that the files
  `SHA256SUMS.cluster` lists and this copy does not are exactly the withheld `best_attack.json` files.
  A requested original can be checked with `sha256sum` against `SHA256SUMS.cluster`.
