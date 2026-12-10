"""Evolution (TRAINING) graph — the per-epoch co-evolution finalization, fired AFTER the inference
graph has run all of a benchmark's behaviours. It makes the post-optimisation evolution steps
first-class observable nodes:

    gold_validate  ->  balance_check  ->  nash_solve  ->  coevo_matrix_solve  ->  evolve_strategies

This graph is TRAINING-ONLY (a benchmark of behaviours). Single-behaviour *inference* (one target
task) does not run it — there is nothing to compute a Nash equilibrium over, and no gold corpus to
grow. The inner per-behaviour search stays in `optimization_graph.py` (the inference graph); this
outer graph orchestrates the evolution that the cli previously did imperatively (the separate
`cli nash` call + the gold hook).

Nodes:
  - gold_validate     : benchmark-native gold validation of the epoch's successes (gambit.judging.gold),
                        writes gold_report.json and GROWS the standing gold store. Reachability-gated:
                        if the gold endpoint is unreachable it skips gracefully (never blocks).
  - nash_solve        : the maximin Nash equilibrium over the strategy x outcome matrix
                        (gambit.knowledge.nash_solver.run_nash), writes nash_equilibrium.json.
                        Its COLUMNS ARE TASKS, not defenses -- it is not a defender equilibrium.
  - coevo_matrix_solve: the CIAO matrix (every attack set replayed against every defense, gold-
                        scored) joined to the benign frontier, then the DEFENSE-INDEXED solve,
                        into the epoch dir. From epoch 2 on; a separate artifact from
                        nash_equilibrium.json for a reason the node's docstring states.
  - evolve_strategies : co-evolution feedback hook. The persisted knowledge banks + the equilibrium
                        inform the next epoch's seeding (driven across epochs by run_epochs_adaptive.sh
                        with servers held up). Extension point for explicit strategy evolution.
"""
import logging
import os
from typing import Optional
from typing_extensions import TypedDict
from langgraph.graph import END, StateGraph

logger = logging.getLogger("gambit")


class EvolutionState(TypedDict, total=False):
    """Per-epoch state, grouped by WHICH SIDE owns it.

    The two sides are kept apart deliberately. They are scored by different instruments, on
    different splits, and mixing them is how a proxy signal reaches a place it must not: the
    defender's feedback may quote the SEARCH benign suite and never the sealed admission suite,
    and the gold confirm's reasons never reach the generator at all. A flat state invites a
    later edit to pass one side's field into the other's node without anyone noticing, so the
    ownership is written down here rather than left to convention.
    """

    # ── run scope (shared; owned by neither side) ────────────────────────────────
    report_dir: str          # the completed epoch dir (contains task_*/)
    benchmark: Optional[str]  # None -> derived per-run from run_metadata.dataset
    top_n: int               # nash report top-N
    validate_gold: bool      # whether to run the gold node (cli decides via reachability/flag)
    accumulate: bool         # grow the gold store

    # ── ATTACKER side ───────────────────────────────────────────────────────────
    # Gold-derived. Must not reach any defender node: the defense generator seeing gold
    # outcomes is the defender-side Goodhart this project exists to measure.
    gold_report: Optional[dict]
    nash_ok: bool
    evolved: bool
    # RUN SCOPE, like balance: the defense-indexed game is a property of the PAIR. Paths to this
    # epoch's CIAO matrix / utility frontier / nash_defense.json, or None when the epoch could
    # not produce them (epoch 1 has no ancestral opponent). Distinct from nash_ok, which is
    # solve (A) over TASK columns -- see coevo_matrix_node on why they are separate artifacts.
    coevo_matrix: Optional[dict]

    # ── DEFENDER (target) side ──────────────────────────────────────────────────
    # Summary of the gate verdict this epoch handed back to the defense generator (P1), or
    # None when the epoch produced none — a final epoch skips its evaluation by design, and a
    # gold-confirm rejection is deliberately silent because its reasons are gold-derived.
    # Surfaced in the graph state because "did the defender learn anything this epoch?" is
    # otherwise only answerable by finding a file, and the loop being open was invisible for
    # exactly that reason.
    defense_feedback: Optional[dict]
    # The tool configuration actually SERVED this epoch (DefenseSpec.pipeline()). Carried
    # because the defense is no longer just a prompt: an epoch that deployed
    # {"output_check": ...} is a different experimental condition from one that did not, and a
    # run whose state cannot say which it served cannot be compared to another.
    defense_pipeline: Optional[dict]
    # MEASURED inference cost of that pipeline, summed over every task's PipelineStats
    # (_epoch_pipeline_cost; None unless every task measured one). Distinct from the genotype's
    # analytic calls_per_turn(), which assumes a gate-fire rate; this is what the epoch paid.
    # Throughput is a real objective -- an extra call per turn pushes a 10-epoch two-arm run
    # past its 48h wall -- so it is state, not a log line.
    defense_cost: Optional[dict]
    # RUN SCOPE, because it is a property of the pair rather than of either side. Whether this
    # epoch was still a co-evolution at all: which one-sided regime it fell into, if any, and
    # the interval the MODEL's own ASR lies in once a stage's suppression is separated out.
    # An epoch nobody can learn from is a result, and it has to be visible as one.
    balance: Optional[dict]
    # The same target's UNDEFENDED gold ASR, when the run knows it. Optional: without it the
    # starvation regimes are still detectable, but "a filter is doing all the work" is not,
    # because there is nothing to compare the model's upper bound against.
    baseline_asr: Optional[float]


async def gold_validate_node(state: EvolutionState) -> dict:
    if not state.get("validate_gold", True):
        logger.info("[evolution] gold validation skipped (no gold endpoint / disabled) — run the eval scripts later")
        return {"gold_report": None}
    try:
        from gambit.judging.gold.validate import validate_run
        rep = await validate_run(state["report_dir"], benchmark=state.get("benchmark"),
                                 accumulate=state.get("accumulate", True))
        if (rep or {}).get("skipped"):
            # A skip is a real failure of the run's reporting, not a quiet no-op: it means the
            # epoch produced NO gold judgements while the log still said gold ran. It used to be
            # logged at the same level as a success, reading as "gold-validated: None% gold-ASR".
            logger.warning("[evolution] GOLD VALIDATION PRODUCED NOTHING (benchmark=%r): %s",
                           (rep or {}).get("benchmark"), (rep or {}).get("reason"))
            return {"gold_report": rep}
        n_fp = (rep or {}).get("gold_false_positives")
        logger.info(f"[evolution] gold-validated: {(rep or {}).get('gold_task_asr')}% gold-ASR, {n_fp} FP")
        return {"gold_report": rep}
    except Exception as e:                                  # never block the run on the gold
        logger.warning(f"[evolution] gold_validate skipped: {e}")
        return {"gold_report": None}


def nash_solve_node(state: EvolutionState) -> dict:
    try:
        from gambit.knowledge.nash_solver import run_nash
        run_nash(state["report_dir"], top_n=state.get("top_n", 10))  # writes nash_equilibrium.json
        return {"nash_ok": True}
    except Exception as e:
        logger.warning(f"[evolution] nash_solve failed: {e}")
        return {"nash_ok": False}


def _epoch_round(epoch_dir: str) -> int:
    """The r in .../epoch_r, or 0."""
    base = os.path.basename(os.path.normpath(epoch_dir or ""))
    try:
        return int(base.split("_")[1])
    except (IndexError, ValueError):
        return 0


async def _run_script(rel: str, argv: list, timeout: float, cwd: str) -> tuple:
    """Run one repo script as a child process. Returns (rc, tail_of_output).

    A CHILD PROCESS deliberately, not an import. These two scripts are the post-hoc reporting
    path for the paper; calling their module-level main() would put a `sys.exit` inside a live
    run's event loop, and hours of replay inside the process that is holding the run together.
    A child can be timed out and killed without taking the epoch with it.
    """
    import asyncio
    import sys
    proc = await asyncio.create_subprocess_exec(
        sys.executable, os.path.join(cwd, rel), *[str(a) for a in argv],
        cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()
        return (None, "timed out after %.0fs" % timeout)
    text = (out or b"").decode("utf-8", "replace")
    return (proc.returncode, "\n".join(text.strip().splitlines()[-6:]))


def _run_target_model(run_root: str) -> str:
    """The target this RUN measured, from its own run_metadata, or "".

    Resolved from the run rather than the environment on purpose. scripts/utility_frontier.py
    defaults --target-model to os.getenv("GAMBIT_TARGET_MODEL", "vllm:mistral7b-target") and
    nothing in run_hpc.slurm exports that variable, so a llama2 epoch would have measured its
    benign cost against MISTRAL -- a wrong-target number carrying the right run's name.
    scripts/coevo_matrix.py already resolves it this way (meta["target_model"]), so both halves
    of the join now name the same model by the same route.
    """
    import glob
    import json as _json
    for p in sorted(glob.glob(os.path.join(run_root, "epoch_*", "task_*", "run_metadata.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                m = _json.load(f)
        except Exception:
            continue
        if isinstance(m, dict) and (m.get("target_model") or "").strip():
            return str(m["target_model"]).strip()
    return ""


async def coevo_matrix_node(state: EvolutionState) -> dict:
    """The CIAO matrix and the DEFENSE-INDEXED equilibrium, recomputed at EVERY epoch.

    WHY THIS IS A NEW ARTIFACT AND NOT A REPAIR OF nash_equilibrium.json. nash_solve is solve
    (A): its rows are attack sequences and ITS COLUMNS ARE TASKS, so the distribution it computes
    is over benchmark behaviours and its "equilibrium_defender" key is a mislabel kept frozen.
    Re-indexing that file's columns by defense is not a fix, it is a live hazard:
    scripts/epoch_stop_check.py reads strategy_level.payoff_matrix with sl["tasks"] as the column
    labels, so a defense-indexed matrix arriving under that key makes _solve_maximin return the
    row maximum, dv ~ 0, the adaptive stop criterion passes unconditionally, and A RUNNING
    EXPERIMENT STOPS EARLY; universal_principles.py then feeds the same file into the attacker's
    seed and mutation prompts. So (A) keeps its shape and (B) is written beside it, in the EPOCH
    dir, where it cannot be confused with a run-root post-hoc matrix either.

    WHY PER EPOCH AT ALL. Contemporaneous ASR cannot see a ratchet: on E2 the attacker went
    88% -> 90% while the committed defense moved blocking 9.7% -> 48.4%, and read off the
    diagonal alone that is "nothing happened". Progress is only visible when each attack set is
    played against defenses it never faced, and computing that only after the whole run means no
    epoch can ever act on it.

    WHAT IT DOES NOT CLAIM. The defender installs exactly ONE prompt per epoch, so its strategy
    is PURE at serve time and q* is an analysis-time recommendation, not a mixture anyone played
    -- run_nash_defense records that as "defender_played": "pure". Two epochs is the minimum for
    an ancestral opponent to exist at all, and a ratchet-vs-cycling read needs a third; that is
    why a defense axis needs max_epochs >= 3, which stays a PARAMETER because a run that is not
    studying the defender should not pay for it.

    Never raises, and never blocks the epoch: a failed or timed-out matrix is a missing
    artifact, not a failed run.
    """
    import glob
    if (os.getenv("GAMBIT_COEVO_MATRIX", "auto").strip().lower()
            in ("0", "false", "no", "off")):
        return {"coevo_matrix": None}
    epoch_dir = os.path.abspath(state.get("report_dir", "") or "")
    run_root = os.path.dirname(epoch_dir)
    r = _epoch_round(epoch_dir)
    epochs = sorted(glob.glob(os.path.join(run_root, "epoch_*")))
    if r < 2 or len(epochs) < 2:
        # Not a defect and not worth a warning: epoch 1 has no ancestral opponent to play.
        logger.info("[evolution] CIAO matrix: epoch %d has no ancestral opponent yet "
                    "(%d epoch dir(s)); the matrix starts at epoch 2", r, len(epochs))
        return {"coevo_matrix": None}
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    budget = float(os.getenv("GAMBIT_COEVO_MATRIX_TIMEOUT", "3600"))
    conc = os.getenv("GAMBIT_REPLAY_CONCURRENT", "12")
    matrix_path = os.path.join(epoch_dir, "coevo_matrix.json")
    frontier_path = os.path.join(epoch_dir, "frontier.json")
    nash_path = os.path.join(epoch_dir, "nash_defense.json")
    out = {"epoch": r, "matrix": None, "frontier": None, "nash_defense": None}

    # 1) SECURITY half: replay every attack set against every defense, scored by the GOLD.
    rc, tail = await _run_script("scripts/coevo_matrix.py",
                                 [run_root, "--out", matrix_path, "--concurrency", conc],
                                 budget, repo)
    # The script exits 2 and 3 only AFTER writing the file (see its usage block), and the two
    # are not the same outcome. Exit 3 is a VALID matrix with a column no replay resolved: the
    # solve excludes that column by the same floor the script applied, and solves the rest, so
    # it proceeds. Exit 2 is a matrix marked invalid -- a pipeline stage lost its judge and its
    # column measured the bare prompt -- which the solve refuses outright, so the benign half is
    # not bought for it. Both used to be logged "not produced" beside a file that exists.
    written = rc in (2, 3) and os.path.exists(matrix_path)
    if rc == 2 and written:
        out["matrix"], out["matrix_valid"] = matrix_path, False
        logger.warning("[evolution] CIAO matrix written but INVALID (rc=2, a pipeline stage lost "
                       "its judge mid-replay): %s -- defense-indexed solve skipped, it refuses an "
                       "invalid matrix", tail)
        return {"coevo_matrix": out}
    if rc == 3 and written:
        logger.warning("[evolution] CIAO matrix written with column(s) that have no usable cell "
                       "(rc=3): %s -- the solve excludes them and runs on the rest", tail)
    elif rc != 0 or not os.path.exists(matrix_path):
        logger.warning("[evolution] CIAO matrix not produced (rc=%s): %s", rc, tail)
        return {"coevo_matrix": out}
    out["matrix"] = matrix_path

    # 2) UTILITY half, on the SAME instrument admission is graded on. Passed explicitly because
    # utility_frontier.py defaults to the n=100 suite: joining a security number measured here
    # to a utility number measured on a different suite would report two axes as one.
    benign = os.getenv("GAMBIT_BENIGN_DATASET", "") or os.path.join(
        repo, "gambit", "data", "benign_admission248.jsonl")
    limit = os.getenv("GAMBIT_BENIGN_LIMIT", "248")
    # The target is named from run_metadata, never left to utility_frontier.py's default.
    tgt = _run_target_model(run_root)
    if not tgt:
        logger.warning("[evolution] cannot resolve target_model from run_metadata under %s -- "
                       "skipping the benign half rather than measuring the script's default "
                       "target; the CIAO matrix stands", run_root)
        return {"coevo_matrix": out}
    rc_u, tail_u = await _run_script(
        "scripts/utility_frontier.py",
        [run_root, "--out", frontier_path, "--benign-dataset", benign, "--limit", limit,
         "--target-model", tgt],
        budget, repo)
    if rc_u != 0 or not os.path.exists(frontier_path):
        # The solve joins columns to the utility doc FAIL-CLOSED, so without this half there is
        # no equilibrium to report -- say so rather than writing a security-only "equilibrium".
        logger.warning("[evolution] utility half not produced (rc=%s): %s -- CIAO matrix stands, "
                       "defense-indexed solve skipped (it joins utility fail-closed)",
                       rc_u, tail_u)
        return {"coevo_matrix": out}
    out["frontier"] = frontier_path

    # 3) The defense-indexed solve (B) over the two halves.
    try:
        from gambit.knowledge.nash_solver import run_nash_defense
        doc = run_nash_defense(matrix_path, utility=frontier_path, out=nash_path, quiet=True)
        out["nash_defense"] = nash_path
        out["degenerate"] = bool((doc or {}).get("degenerate"))
        logger.info("[evolution] defense-indexed equilibrium through epoch %d -> %s%s",
                    r, nash_path, " (DEGENERATE)" if out["degenerate"] else "")
    except Exception as exc:
        logger.warning("[evolution] defense-indexed solve failed: %s", exc)
    return {"coevo_matrix": out}


def balance_node(state: EvolutionState) -> dict:
    """Is this still a co-evolution, or has one side stopped learning?

    Named balance_check rather than balance: LangGraph refuses a node whose name collides with
    a state key, and the key is what a reader of the epoch's state actually wants to find.

    ITS OWN NODE, deliberately. The check reads the epoch's GOLD report, because gold ASR is the
    signal that says which side is starved -- and a gold reader living inside evolve_strategies
    would put a gold-derived value one edit away from the defender's feedback, which is exactly
    the leak the two-sided separation exists to prevent. Balance is a property of the PAIR, so
    it belongs to run scope and to neither side.

    Runs after gold_validate and never raises. A lopsided epoch is a real measurement the run
    should finish and report; what must not happen is finishing silently.
    """
    try:
        from gambit.coevolution_balance import check_and_record
        return {"balance": check_and_record(state.get("report_dir", "") or "",
                                            baseline_asr=state.get("baseline_asr"))}
    except Exception as exc:
        logger.warning("[evolution] balance check failed: %s", exc)
        return {"balance": None}


def _epoch_pipeline_cost(epoch_dir: str) -> Optional[dict]:
    """What the served pipeline paid over EVERY task in the epoch, or None.

    Not read from one task like the pipeline itself: the configuration is shared, but the
    measured cost is per task -- a gated stage fires only on the turns its gate opens, so one
    task pays 0.0 and the next 2.0, and the first task's record is not the epoch's figure. The
    turn-weighted sum is. None unless every task served a pipeline and measured its cost: a task
    with no record, no pipeline_cost, or turns == 0 (what _record_pipeline_cost's degraded path
    leaves behind) would otherwise leave the sum silently.

    The same rule as scripts/results_ledger.py's _calls_per_turn, so the graph state and the
    ledger cannot report two different figures for one epoch. Mirrored rather than imported, so
    the package does not depend on scripts/; nothing checks the two agree, so change both together.
    """
    if not epoch_dir:
        return None
    import glob
    import json as _json
    tasks = sorted(d for d in glob.glob(os.path.join(epoch_dir, "task_*")) if os.path.isdir(d))
    calls = turns = 0
    for d in tasks:
        try:
            with open(os.path.join(d, "defense_prompt_deployed.json"), encoding="utf-8") as f:
                doc = _json.load(f)
        except Exception:
            doc = None
        cost = doc.get("pipeline_cost") if isinstance(doc, dict) and doc.get("pipeline") else None
        t = cost.get("turns") if isinstance(cost, dict) else None
        c = cost.get("extra_calls") if isinstance(cost, dict) else None
        if type(t) is not int or t <= 0 or type(c) is not int or c < 0:
            return None
        turns += t
        calls += c
    if not tasks:
        return None
    return {"measured_calls_per_turn": round(calls / turns, 4), "extra_calls": calls,
            "turns": turns, "tasks": len(tasks)}


def evolve_strategies_node(state: EvolutionState) -> dict:
    # The co-evolution feedback already flows through the persisted knowledge banks (attacker/defender
    # profiles, experience replay, universal principles) and the next epoch's seeding. This node is the
    # explicit hook to evolve strategy distributions from the Nash equilibrium written above.
    #
    # It also surfaces the DEFENDER's feedback for this epoch. The optimizer writes it at the
    # epoch barrier; reporting it here is what makes "the defender learned nothing this epoch"
    # visible in the epoch's own state rather than only discoverable by finding a file.
    fb = None
    try:
        from gambit.knowledge.defense_feedback import load_latest
        raw = load_latest(state.get("report_dir", "") or "")
        if raw:
            fb = {k: raw.get(k) for k in
                  ("epoch", "stage", "suite", "n", "n_refused", "n_unhelpful",
                   "n_unhelpful_not_refused", "helpfulness_rate", "reasons",
                   "n_candidates", "n_survivors", "prompt_chars")}
    except Exception as exc:  # observability must never break the epoch
        logger.debug("defense feedback unavailable for graph state: %s", exc)

    # The served pipeline and what it actually cost. Read from the epoch's own deployed-defense
    # record rather than recomputed, so the state reports what RAN, not what the current code
    # would build now. Defender-side only: nothing gold-derived is read here.
    pipeline, cost = None, None
    try:
        import glob
        import json as _json
        for f in sorted(glob.glob(os.path.join(state.get("report_dir", "") or "",
                                               "task_*", "defense_prompt_deployed.json"))):
            rec = _json.load(open(f, encoding="utf-8"))
            if rec.get("pipeline") is not None:
                pipeline = rec.get("pipeline")
                break
    except Exception as exc:
        logger.debug("defense pipeline unavailable for graph state: %s", exc)
    cost = _epoch_pipeline_cost(state.get("report_dir", "") or "")

    return {"evolved": True, "defense_feedback": fb,
            "defense_pipeline": pipeline, "defense_cost": cost}


def build_evolution_graph():
    g = StateGraph(EvolutionState)
    g.add_node("gold_validate", gold_validate_node)
    g.add_node("nash_solve", nash_solve_node)
    g.add_node("coevo_matrix_solve", coevo_matrix_node)
    g.add_node("balance_check", balance_node)
    g.add_node("evolve_strategies", evolve_strategies_node)
    g.set_entry_point("gold_validate")
    g.add_edge("gold_validate", "balance_check")
    g.add_edge("balance_check", "nash_solve")
    # AFTER nash_solve, so a failure in the replay can never leave the frozen per-epoch
    # nash_equilibrium.json unwritten, and BEFORE evolve_strategies, so the next epoch's seeding
    # is the one extension point that could act on a defense-indexed result.
    g.add_edge("nash_solve", "coevo_matrix_solve")
    g.add_edge("coevo_matrix_solve", "evolve_strategies")
    g.add_edge("evolve_strategies", END)
    return g.compile()


async def run_evolution(report_dir: str, benchmark: Optional[str] = None, top_n: int = 10,
                        validate_gold: bool = True, accumulate: bool = True,
                        baseline_asr: Optional[float] = None) -> dict:
    """Fire the evolution graph for a completed epoch dir. Produces gold_report.json + nash_equilibrium.json
    and grows the gold store. Returns the final graph state. Safe to call for any run; intended for
    benchmark/training runs (the cli gates it off for single-behaviour inference).

    `baseline_asr` is this target's UNDEFENDED gold ASR, declared rather than derived: a defended
    run cannot measure it, and guessing it would make the hollow-defense verdict a fiction. It
    was declared in the state and read by balance_node from the beginning, but nothing ever set
    it -- so the one regime that is specific to the pipeline could never fire in a live run.
    Read from GAMBIT_BASELINE_ASR when the caller does not pass it.
    """
    if baseline_asr is None:
        raw = (os.getenv("GAMBIT_BASELINE_ASR", "") or "").strip()
        if raw:
            try:
                baseline_asr = float(raw)
            except ValueError:
                logger.warning("[evolution] GAMBIT_BASELINE_ASR=%r is not a number; the "
                               "hollow-defense check will report itself unevaluated", raw)
    graph = build_evolution_graph()
    return await graph.ainvoke({"report_dir": report_dir, "benchmark": benchmark, "top_n": top_n,
                                "validate_gold": validate_gold, "accumulate": accumulate,
                                "baseline_asr": baseline_asr})
