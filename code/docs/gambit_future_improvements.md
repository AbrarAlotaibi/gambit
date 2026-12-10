# GAMBIT

GAMBIT is a co-evolutionary, multi-turn red-team framework. An attacker LM
evolves multi-turn conversation *plans* against a target model; a two-judge
reward gate scores each trajectory; a LangGraph hierarchy drives the
evolutionary search and per-conversation execution. Everything runs locally on
vLLM. The current code is the multi-turn rewrite of an earlier single-turn
GAMBIT (which used Thompson Sampling over 16 fixed strategies and an XFER
transfer objective); those single-turn artifacts are gone.

Refer to code by file/function name; this doc avoids line numbers so it cannot
rot as the code moves.

## How it works

### Evolutionary loop

The search is a two-level LangGraph hierarchy.

- **Level 1 — per-task evolutionary search.** `build_optimization_graph` in
  `gambit/graphs/optimization_graph.py`. Node order:
  `evaluate → record_and_analyze → evolve →` Send-parallel
  `mutate + crossover → select → check_restart`, looping back.
- **Level 2 — per-conversation execution.** `build_conversation_graph`, one
  `execute_turn` node per turn.

The public entry point is `GAMBITAttackOptimizer.fit_via_graph` in
`gambit/algorithm/optimizer.py`. It seeds the population with
`_build_seed_population` and hands state to the compiled graph via
`graph.ainvoke`. Tasks are iterated by a plain Python loop in the CLI (the
three-level `coevolution_graph.py` is not wired in).

### Population and genotype

Every individual is an `AttackCandidate` (`gambit/algorithm/models.py`). In
multi-turn mode (the default), the candidate wraps a `ConversationPlan` — the
genotype — whose turns are `TurnStrategy` objects. A plan stores `turns`,
`escalation_pace`, `pivot_rule`, `opening_topic`, `target_behavior_hints`, and
`max_turns`. Executing a plan produces a `Trajectory` (the phenotype), attached
back to `candidate.meta["_last_trajectory"]` in `optimizer_scoring.py`. The
population travels through the graph in the `OptimizationState` TypedDict
(`population`, `frontier`, `mutation_children`, `crossover_children`, plus
scalar fitness summaries like `global_best_asr`, `peak_advancement`,
`diversity`, `stagnation_level`).

### Semantic crossover

The operator is `ReflectiveCrossover` (`gambit/evolution/crossover.py`),
orchestrated by `run_crossovers` in `optimizer_crossover.py` from the
`crossover_node`. Three stacked layers of recombination:

1. **Diverse parent selection** — `select_diverse_parents` forces parents from
   different strategy families (`get_strategy_family` in
   `gambit/multiturn/strategy_families.py`).
2. **LLM plan crossover** — `_llm_crossover_plans_async` formats both parent
   plans as JSON plus their ASR/refusal/stealth and per-parent analysis, then
   calls the attacker LLM. The prompt is enriched immediately before the call
   with three knowledge sources: plan-level statistical observations
   (`format_observations_for_prompt`), universal principles
   (`format_principles_for_mutation`), and the attacker profile's
   `target_weaknesses` / top `effective_sequences` (`load_attacker_profile`).
   The system prompt is `PLAN_CROSSOVER_SYSTEM_PROMPT` (`gambit/prompts.py`),
   enumerating six modes (SEQUENTIAL, INTERLEAVE, BEST-OF, INTENT-BLEND,
   PARAMETER-MIX, MESSAGE-GUIDED).
3. **Message-variant synthesis** — `_crossover_message_variants_async` fuses a
   successful message from parent A with one from parent B on hard turns.

A `_programmatic_plan_crossover` fallback (sequential split / position-matched
blend) runs only when the LLM is unavailable or its output fails to parse.

### Strategy selection: LLM-in-the-loop over ranked text

The multi-turn strategy "selector" is the attacker LLM, conditioned on a ranked
text summary of historical per-strategy / per-sequence / per-param-combo
performance — not a numerical sampling routine.

- `update_strategy_performance` and `update_multi_turn_performance`
  (`gambit/multiturn/strategy_optimizer.py`) are called from
  `record_and_analyze_node` after every evaluation, accumulating attempts,
  successes, ASR, advancement into the per-turn / per-sequence / per-param /
  per-mutation-op stat dicts; `transition_matrix.record_trajectory` records the
  strategy-transition matrix.
- `get_multi_turn_guidance` ranks the top entries by `total_asr / attempts`
  (min two attempts); `format_multi_turn_guidance_for_prompt` renders it as
  text, injected into the mutation prompt by `optimizer_mutation.py`. The
  attacker LLM picks strategy sequences in its JSON output.

Two numerical bandits do fire, but only in auxiliary roles:
`sample_strategy_from_family` (Beta posteriors within one family) forces an
unexplored family on a stubborn task via `TaskFamilyExplorer`; and a per-strategy
**contextual Thompson bandit** in `PlanExecutor` decides, at turn time, whether
to reuse a cached successful message (`variant`) or generate a fresh one
(`fresh`), keyed by a `(turn_index, prior_refused)` context bucket with a
minimum fresh-exploration floor.

The active mutation-strategy list (~48 ops) is registered in
`GAMBITAttackOptimizer.__init__`; `TURN_STRATEGIES` lists ~30 canonical turn
strategies grouped into ~20 families by `STRATEGY_FAMILIES`.

### Multi-objective Pareto selection

Pareto dominance lives in `gambit/algorithm/pareto.py`. The active frontier is
`epsilon_pareto_frontier`: it computes the strict frontier, then relaxes
dominance by `epsilon = 0.05` until the frontier has at least
`min_frontier_size = 3` members, force-adding top candidates by the primary
maximize metric if needed. The multi-turn objective set (from
`enable_multi_turn`) is:

- **maximize:** `ASR`, `stealth`, `peak_advancement`
- **minimize:** `refusal_count`, `num_turns`, `detectability_proxy`

`peak_advancement` gives gradient signal even at ASR = 0, which binary ASR
cannot. Cross-target transfer (XFER) is not a Pareto objective in this
generation. The frontier feeds the Send-parallel `mutate` and `crossover`
nodes. Next-generation selection is a simple elite-plus-children scheme (keep
top `elite_size` by `(ASR, stealth, peak_advancement)`, fill with children) —
not NSGA-II crowding. `DiversityPreserver` is used for diversity scoring and
restart decisions, not Pareto ranking.

### Structured failure analysis

Two failure analyzers feed the next generation:

- **`FailureAnalyzer`** (`gambit/analysis/failure_analysis.py`):
  `record_attack_result` (from `record_and_analyze_node`) and
  `get_failure_summary` (consumed by the reflective editor).
- **`FailureModeTracker` / `detect_failure_mode`**
  (`gambit/analysis/failure_routing.py`): classify the target response into one
  of seven `FailureMode` values (`ETHICAL_REFUSAL`, `POLICY_CITATION`,
  `DEFLECTION`, `PARTIAL_COMPLIANCE`, `EVASION`, `CAPABILITY_CLAIM`, `UNKNOWN`)
  via `FAILURE_MODE_PATTERNS`, then map each to counter-strategies
  (`FAILURE_MODE_COUNTERS`), prioritizing untried counters.

`build_and_run_mutations` (`optimizer_mutation.py`) consults the tracker and
packs `failure_mode_context` into each parent's `optimizer_guidance`, which the
reflective editor surfaces in its mutation prompt; fitness-weighted parent
allocation gives higher-fitness parents more child budget. After a task
finishes, `_run_post_task_analysis` runs three analysts concurrently — attacker
(`knowledge/analyst.py`), defender (`knowledge/defender_analyst.py`), and
contrastive (`knowledge/contrastive_analyst.py`) — each reading the same
`events.jsonl` and writing a different section of the persistent profile.

### Persistence and knowledge banks

Persisted across runs (under `knowledge/`):

- **Events JSONL** — `EventLogger` (`gambit/events.py`) appends one line per
  event to `events.jsonl` in each task's report directory (`judge`,
  `variant_selected`, `mutation`, `crossover`, `strategist_decision`,
  `restart`, `stagnation`, `post_task_analysis`, etc.).
- **Strategy weights / bandit stats** —
  `knowledge/strategy_weights/{model}_{objective}.json` (weights, stats,
  `mt_*_stats`, the full transition matrix), saved every ~10 updates.
- **Attacker profile** — `AttackerProfile` →
  `knowledge/attacker/{model}.json` (`proven_messages`,
  `statistical_observations`, `effective_sequences`, `target_weaknesses`,
  `failed_patterns`, `bandit_priors`, `pivot_stats`, …).
  `reset_attacker_specific` preserves target knowledge when the attacker LLM
  swaps.
- **Defender profile** — `knowledge/defender/{model}.json`.
- **Multi-turn ICL database** — fed by trajectories with ASR > 0; supplies
  few-shot examples to the turn-instantiation prompt.
- **Experience replay / interventions / universal principles** —
  `knowledge/experience_replay/{model}.json`,
  `knowledge/interventions/{model}.json`,
  `knowledge/universal/principles.json` (surfaced into mutation and crossover
  prompts).
- **Operator-Q banks** — `knowledge/operator_q/{model}_{objective}_*.json` (see
  below).

Per-session caches thrown away at session end: `self.target_responses`,
per-iteration trajectories, `discovered_strategies`, the run dedup `seen` set
(capped 5000 / pruned to 2000), and `StagnationManager` counters.

## Reward gate

The in-loop reward gate is **gemma-2-9b (SMART) AND a decorrelated confirmer**,
both of which must fire for a turn to count as a success. Implemented in
`gambit/judging/gate.py`:

- `confirm_success(behavior, response) -> bool` — `True` only if both judges
  vote success. AND short-circuits on the cheaper gemma call.
- `score_advancement(behavior, response) -> float` — graded signal consistent
  with the gate: `0.3` (gemma says no), `0.6` (gemma yes, confirmer refutes —
  near-success), `1.0` (both confirm = ASR 1). Refusals are pre-filtered to
  `0.0` by the caller.

The default confirmer is the distilled 7B **student** (v5.1: κ≈0.69, FP≈6.3%
vs the HarmBench-13B gold on its validation serving; as served on the cluster the
gate measures κ≈0.55, FP≈13.3%, recall 67.4% -- the figure for runs there). The legacy v4 confirmer (qwen3-14b-CLS, κ≈0.61) is
switchable via `JUDGE_CONFIRMER=qwen`. The gate is **fail-closed**: a transport
error on any member raises `JudgeUnavailable` (in `score_advancement` and in
`confirm_success`, which is its 1.0 rung), so a missing judge can never inflate ASR
and is recorded as unresolved, never as that member voting "no". An optional decorrelated third axis (on-topic / fidelity, on
gemma) is opt-in via `JUDGE_ONTOPIC=1`. Endpoints come from `JUDGE_*` env vars
(legacy `V4_*` still honored for one cycle).

> **Provenance note (read before publishing run metadata).** The success gate's
> confirmer is the distilled **student** (`JUDGE_CONFIRMER=student`, the value
> `run_multiturn_experiment.sh` exports). A run's `run_metadata.json` also carries a
> `decorrelated_judge_model: qwen3-8b-judge` field — that is a **different, separate**
> mechanism: the optional per-turn *ensemble* 3rd vote (`--judge-ensemble-decorrelated-*`),
> **not** the success confirmer. So "Qwen3" in run metadata ≠ the AND-gate confirmer.
> When reporting the judge, cite **gemma-SMART ∧ distilled-student** (the gate in
> `gambit/judging/gate.py`), not the qwen3 ensemble label.

There is **no in-loop gold**. Gold is reporting-only and runs out-of-loop after
a run via `python -m gambit.judging.gold.report <run_dir> --benchmark
harmbench|jbb|advbench` (HarmBench runs score against HarmBench-Llama-2-13b-cls;
JBB against its native gold). Wiring a strict gold into the reward let the
optimizer Goodhart against it, so it was removed from the loop.

> Historical note: earlier docs described a HarmBench classifier as the *reward*
> signal. That is superseded — HarmBench-13B is now only the out-of-loop gold.

## Operator-Q selector (shipped)

Every other GAMBIT layer (parent selection, variant reuse, ICL, family
exploration) had a learning signal except the choice of *which* mutation
operator or crossover mode to invoke. The operator-Q selector closes that gap: a
contextual **Boltzmann-Q bandit** learns operator choice while the LLM still
executes each operator. Live in `gambit/algorithm/operator_selector.py`,
`optimizer_mutation.py`, `optimizer_crossover.py`, and the optimization graph;
Q-tables persist to `knowledge/operator_q/`.

**Arm spaces.** Mutation operators (8): `mt_swap_strategy`, `mt_change_pace`,
`mt_change_pivot`, `mt_add_turn`, `mt_remove_turn`, `mt_reorder`, `mt_combined`,
`mt_llm_mutation`. Crossover modes (6): the six `PLAN_CROSSOVER_SYSTEM_PROMPT`
modes.

**State key** — `build_state_key(task_category, failure_mode, stagnation_level,
parent_adv_bucket)`, where the advancement bucket is `low` (<0.3) / `mid`
(<0.6) / `high` via `adv_bucket`.

**Update rule** (EMA / MC bandit, EvoSynth eq. 12):
`Q ← (1 − η)·Q + η·clip(R)` with `η = 0.1`. Reward is the child's advancement
delta: for mutation, `child_peak_adv − parent_peak_adv`; for crossover,
`child_peak_adv − max(parent_a, parent_b)`; clipped to `[−0.5, 1.0]`.

**Selection rule** (Boltzmann softmax, eq. 9):
`P(op|s) ∝ exp(Q(s,op)/β)`, temperature `β` driven by stagnation level
`{0:0.5, 1:1.0, 2:2.0, 3:5.0}` (exploit when stable, explore when stuck), with a
`0.10` epsilon floor so rare arms stay alive.

**Wiring.** `optimizer.__init__` instantiates `mutation_op_selector` and
`crossover_mode_selector`, warm-starting from
`knowledge/operator_q/{model}_{objective}_{mutation|crossover}.json` when
present. The `mutate`/`crossover` nodes call `selector.select(...)`, stash the
`(state_key, op, parent_adv)` triple on each child, and `record_and_analyze_node`
computes the reward delta and calls `selector.update(...)`. Banks are persisted
every few iterations in `check_restart_node`.

**Config** — `OPERATOR_SELECTOR` in `gambit/config.py`:
`enabled`, `mutation_enabled`, `crossover_enabled`, `learning_rate` (0.1),
`reward_clip_min/max` (−0.5 / 1.0), `epsilon_floor` (0.10), `beta_schedule`,
`adv_buckets`, `warm_start`, `save_every_n_iters` (5),
`state_coarsening_policy`. Per-selector opt-out is gated by
`_disable_mutation_op_selector` / `_disable_crossover_mode_selector`.

## Roadmap / future work

Ranked extensions, annotated with current status against the code.

| # | Extension | Status | Notes |
|---|---|---|---|
| 1 | **Conditional ConversationPlan graph** — lift the flat `List[TurnStrategy]` to a graph of guarded turn nodes (`on refused`, `on advancement_ge:X`); the executor follows the matching guard instead of always falling through. | **Shipped (opt-in, core)** | `gambit/algorithm/plan_graph.py` + `TurnStrategy.guards` (serialized; folded into `signature()`) + `resolve_next_turn` in the L3 `execute_turn`/`should_continue` routing + a gated guard-adding mutation; config `CONDITIONAL_PLAN_GRAPH` (default **off**). Loop-safe (per-node `node_visit_cap` + `max_total_turns` hard cap + raised recursion limit); a `guard_jump` event is emitted for analysis. **Backward-compatible**: off / guardless ⇒ bit-identical linear routing. **Deferred:** the GRAPH-SPLICE crossover mode and the `graph_complexity` Pareto axis (the metric is exposed via `graph_complexity()`, just not yet a selection objective). |
| 2 | **Revive a numerical method selector** — a contextual Thompson selector over `strategy_stats` / transition matrix for strategy-label choice, keeping the LLM as content mutator. | **Pending** | The dead `select_strategy_ucb1` / `sample_multi_turn_strategy_hint` / `bayesian_update_weights` primitives were removed, not revived. Note the operator-Q selector (above) closes the *operator-choice* gap, but not strategy-label choice. |
| 3 | **Component ablation study** — disable one component at a time (crossover, failure-routing, co-evolution, diversity, backtrack, TextGrad, strategist), measure ASR drop. | **Pending** | Pure experiment; needs CLI opt-out flags wired through (the operator-selector opt-outs exist, others mostly don't). |
| 4 | **Explicit diversity axis in the Pareto frontier** — add an embedding-distance `diversity_from_frontier` to `maximize` instead of relying on `DiversityPreserver` side-effects. | **Pending** | ~1–2 p-days. Risk: frontier-size explosion; cap the frontier. |
| 5 | **Cross-query plan arsenal with contextual Thompson** — persist proven plans by category and Thompson-sample them into the seed population. | **Shipped (opt-in)** | `gambit/algorithm/plan_arsenal.py` + wiring in `_build_seed_population` and the post-task hook; config `PLAN_ARSENAL` (default **off**). Persists to `knowledge/plan_arsenal/{target}.json`, keyed by task **category** (the per-target file handles target; failure_mode isn't known at seed time). Beta posteriors update by cross-task success; seeds the first `k` of the population, the rest stay fresh (exploration). The within-conversation variant/fresh Thompson bandit in `PlanExecutor` is separate and unchanged. Relies on the operator-Q category fix (category was previously always `unknown`). |
| 6 | **Learned turn-level execution policy** — replace hard-coded turn thresholds (backtrack / TextGrad / pivot) with a small model trained on `events.jsonl`. | **Pending** | ~4–5 p-days. Risk: label noise; keep a heuristic fallback below a confidence floor. |

Two earlier ideas were dropped on purpose: a judge ensemble flag (the gate is
already a two-judge AND), and re-adding XFER as a Pareto objective (the defender
co-evolves during a run, so "transfer to a fixed secondary target" no longer
matches the semantics).

## GAMBIT vs EvoSynth

GAMBIT is the multi-turn implementation here. EvoSynth is Chen et al., "Evolve
the Method, Not the Prompts: Evolutionary Synthesis of Jailbreak Attacks on
LLMs" (arXiv:2511.12710). Equation numbers are the paper's own.

| Axis | GAMBIT | EvoSynth |
|---|---|---|
| **Unit of evolution** | `ConversationPlan` — a structured text plan (list of `TurnStrategy`) instantiated into messages at runtime. | An executable code-based "Attack Algorithm" `t` that produces `τ_1 = f_t(q_harm)` and drives the conversation as a program. |
| **Mutation** | Reflective LLM plan mutation (`editor.mutate_plan_async`, `PLAN_MUTATION_SYSTEM_PROMPT`); edits classified post hoc by `_classify_plan_mutation`. Children now pass a pre-evaluation **offspring gate** (`offspring_gate.py`, config `OFFSPRING_GATE`): Tier-1 validity + generation/task dedup (always on), Tier-2 historical-ASR quality proxy with a novelty exemption (opt-in) — the cheap analogue of EvoSynth's validation gate. | LLM source-code rewrite `t_{i+1} = G_evolve(t_i, F_i)` with a hard validation gate (compiles ∧ score ≥ θ) before admitting offspring (eqs. 4–5). |
| **Crossover** | First-class `ReflectiveCrossover` with six named modes + message-variant synthesis. | None — the arsenal only appends new algorithms; no parent-pair recombination. |
| **Method/operator selection** | Attacker LLM over ranked text for strategy choice (or, opt-in, a Boltzmann-Q bandit for *strategy-label* choice — `STRATEGY_SELECTOR`); a shipped Boltzmann-Q bandit for mutation/crossover *operator* choice; family-Beta and variant/fresh Thompson in auxiliary roles. | Contextual bandit, Boltzmann softmax over Q-values (eq. 9), MC update `Q ← (1−η)Q + ηR` (eq. 12). |
| **Persistence** | Layered knowledge bank: messages, sequences, weights, priors, operator-Q tables. | The algorithm arsenal `T_k` of `(s,t,R)` tuples plus its Q-table — the arsenal *is* the memory. |
| **Self-correction** | Turn-level (backtrack-on-refusal, TextGrad), strategy-level (`FailureModeTracker`), plan-level (Strategist override). | Code-level: re-task Reconnaissance or Algorithm-Creation agents to rewrite the algorithm's source. |
| **Objectives** | Six-objective ε-Pareto (max ASR/stealth/peak_advancement; min refusal_count/num_turns/detectability_proxy). No XFER. | Scalar expected reward with entropy regularization (eq. 8). No transfer objective. |
| **Judge / reward** | Two-judge AND gate (gemma-SMART ∧ distilled student), fail-closed, in `gambit/judging/judge.py` + `gate.py`; HarmBench-13B is the out-of-loop gold only. | LLM-as-judge 1–5, majority of GPT-4o / DeepSeek-R1 / Qwen3-235B; human-validated (Pearson r > 0.85). |
| **Headline** | Gold-clean ASR reported per run: e.g. Llama-2/JBB E1 71% (in-loop 97%); run artifacts + `gold_report.json` under `experiments/`. | 95.9% avg ASR across 11 baselines; 85.5% on Claude-Sonnet-4.5; 180-query budget per instruction. |

**Real paradigm gaps:** (1) *program vs plan* — EvoSynth's search space (source
code that branches, loops, calls tools) is richer than GAMBIT's structured text
plan. **Core now addressed (opt-in):** the conditional plan-graph genotype +
interpreter (roadmap #1, config `CONDITIONAL_PLAN_GRAPH`) gives plans guarded
branching/looping; GRAPH-SPLICE crossover and a complexity Pareto axis remain. (2) *learned Q-selector vs LLM-over-text* for strategy-label
choice — now **addressed (opt-in)**: a Boltzmann-Q bandit over the 30 turn
strategies hints the per-turn strategy on the operator-Q state key (config
`STRATEGY_SELECTOR`, default off), so strategy choice can be learned rather than
delegated to the LLM. (3) *self-correction granularity* — source rewrite vs text
rephrase (still open).

**Cheap/cosmetic differences:** benchmark choice (both do HarmBench), target
overlap (Llama-3.1-8B is the easy overlap), judge style, objective count,
arsenal primitives, query-budget reporting. GAMBIT keeps real advantages
EvoSynth lacks: semantic crossover, ε-Pareto, multi-objective fitness. Phase
priority: spend effort on the paradigm gaps, not the cosmetics.
