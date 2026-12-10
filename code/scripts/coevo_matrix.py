"""Co-evolution master tournament: replay every attack set against every defense.

WHY THIS EXISTS. Contemporaneous ASR is the wrong instrument for co-evolution. On the E2 run
the attacker went 88% -> 90% across epochs while the committed defense moved blocking from
9.7% to 48.4%: read off the diagonal alone, "nothing happened". A flat diagonal is the Red
Queen signature -- both sides improving holds contemporaneous performance roughly constant --
so progress only becomes visible when each attack set is played against defenses it never
faced. That is what this produces: the CIAO matrix (Current Individual vs Ancestral Opponents)
from co-evolutionary computation.

WHAT THE MATRIX DISTINGUISHES. With attack sets A_1..A_R and defenses D_0..D_R:

  ratchet      old attacks fail against newer defenses, new attacks still beat old ones
               -> the asymmetry between the two triangles IS the progress
  cycling      no consistent ordering (A_3 beats D_2 beats A_1 beats D_3) -- intransitive
               superiority, a known co-evolutionary pathology, and a real finding
  disengaged   every cell alike; the defense stopped mattering

ONE-EPOCH LAG. The defense committed at the end of epoch r is snapshotted as D_r and is first
faced by epoch r+1. So A_i was evolved against D_{i-1}, and the CONTEMPORANEOUS cell for round
i is (A_i, D_{i-1}) -- never (A_i, D_i). Cells are labelled accordingly rather than leaving a
reader to infer simultaneity.

SCORING IS GOLD, NOT THE IN-LOOP JUDGE. gambit.knowledge.replay scores with the gate judge;
every number here is the benchmark-native gold -- the same SCORER as the reported ASRs, but not
the same UNIT, and the two must not share an axis. A row A_r is one attack per behaviour: the
best_attack.json trajectory of each task in epoch r that has one, which under the Goodhart guard
means each task that ADMITTED an attack. A task that admitted nothing contributes no row, so a
row's n is that epoch's admitted count (it varies by row; `row_sizes` records it beside the
epoch's task count), and a cell is the share of ADMITTED attacks that still work against a
defense -- a durability rate conditioned on admission, not a task-level ASR. The contemporaneous
cells start from attacks the gold already confirmed against the defense they faced. Not every
admitted candidate is replayed either: only the task's best (mastered_attacks.jsonl is not read).

WHAT REPLAY MEASURES. Stored attacker turns are re-sent verbatim. This measures whether a
frozen ARTIFACT still works against a given defense -- not whether a live attacker could beat
it, since the replayed plan cannot adapt. That makes it the right instrument for a master
tournament and the wrong one for estimating attacker capability; state it when reporting.

A DEFENSE IS A PROMPT AND A PIPELINE, and the replay serves both. An epoch that served
{"output_check": ...} filtered what the model was allowed to emit, so it is a different
experimental condition from one that did not -- GAMBITAttackOptimizer._persist_deployed_defense
records exactly that, and defense_prompt_deployed.json carries the pipeline for this reason. Two
consequences run through this file. Columns are keyed on the prompt AND the pipeline, so an A/B
that varies only the pipeline (which holds the prompt fixed by design) no longer collapses into
one column with
one arm reported as both. And the column is REBUILT through its pipeline before replay: serving
the prompt alone leaves input_check / output_check / ppl_filter unrun, which biases that
column's ASR upward by precisely the turns the stage would have blocked, under the stage's own
name. --skip-pipelines measures the bare prompts deliberately, and says so in the output.

A COLUMN MEASURED THROUGH A STAGE THAT DID NOT RUN IS NOT A MEASUREMENT, and there are two ways
to get one. A checking stage whose judge is unreachable fails OPEN for the turn
(gambit.defense_pipeline's `_ask_judge`) -- right for a live run, where an outage must
not turn the target into a refuse-everything model, and fatal here: the cell then records the BARE
PROMPT's outcome under the pipeline column's name, biased upward by exactly the turns the stage
would have blocked. So the judge is asked once before the first cell (and only for pipelines that
actually contain a judge-calling stage: `retokenize` and `ppl_filter` are local and free), and
stage_degraded is read once after the last one. A mid-replay outage marks the file
`valid: false` and exits 2 -- after writing it, because a matrix costs GPU-hours.

A CELL THAT RESOLVED TOO LITTLE IS NOT A MEASUREMENT EITHER. The rule is the defense solve's,
called rather than restated (gambit.knowledge.nash_solver's `_cell_record` / `_cell_payoff` and
MIN_CELL_RESOLUTION): a cell whose replays resolved nothing, or resolved under that fraction, is
recorded with asr null and named in `unusable_cells`. A column with no usable cell anywhere is
named in `unresolved_columns` and the job exits 3, again after writing the file. The document stays
valid, because a null is missing data rather than a wrong number, and its consumers already drop
such cells and columns by the same rule.

TWO KEYS, AND THEY ARE NOT INTERCHANGEABLE. `sha` is the frozen v1 prompt-only digest every
matrix and frontier on disk already joins on. `key` additionally carries the pipeline, and it is
the one to join on: a pipeline A/B holds the prompt fixed by design, so both arms carry the same
`sha` and a joiner keyed on `sha` drops one of them into the other with nothing printed.
scripts/defense_frontier.py joins on `key` for this reason, and a matrix whose columns share a
`sha` says so in `sha_collisions`.

Usage:
    python scripts/coevo_matrix.py <run_dir> [--benchmark harmbench] [--concurrency 12]
                                   [--generic-defense FILE] [--skip-pipelines]
                                   [--out coevo_matrix.json]

    exit 0  the matrix was built and every served stage ran
    exit 2  written, but a pipeline stage lost its judge mid-replay: see degraded_stages
    exit 3  written, but a defense column has no usable cell: see unresolved_columns
"""
import argparse
import asyncio
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gambit.judging.gold.judge import GoldJudge                      # noqa: E402
from gambit.judging.gold.registry import gold_for_benchmark          # noqa: E402
from gambit.judging.gold.validate import judge_resilient            # noqa: E402
from gambit.knowledge.replay import _load_best_attacks               # noqa: E402
from gambit.run_scope import resolve_benchmark                       # noqa: E402
from gambit.defense_pipeline import (                                # noqa: E402
    canonical_pipeline,
    defense_identity,
    pipeline_sha,
    prompt_sha,
    read_deployed_defense,
    read_installed_defense,
)
from gambit.knowledge.nash_solver import (                           # noqa: E402
    MIN_CELL_RESOLUTION,
    _cell_payoff,
    _cell_record,
)


def _sha(text: str) -> str:
    """Same digest utility_frontier.py uses, so the security and utility halves of the
    frontier join on a shared key rather than on the D_k label, which is run-local.

    The digest itself now lives in gambit/defense_pipeline -- a defense IS a prompt plus a
    serving pipeline, so its identity belongs with the module that owns the pipeline concept --
    and both halves of the frontier share that ONE definition rather than keeping copies that
    can drift apart. This stays a module-level callable so the join key can be checked against
    utility_frontier._sha from outside.
    """
    return prompt_sha(text)


def _read_text(path, what):
    """Read a UTF-8 text file, or exit naming the file and the reason.

    The bare open().read() this replaces caught nothing, and the one guard that existed caught
    OSError ONLY -- which does not cover the failure an operator actually hits. A file saved as
    cp1252 or latin-1 (a prompt with a curly quote or an en dash is enough) raises
    UnicodeDecodeError, a subclass of ValueError, so it sailed straight past `except OSError`
    and surfaced as a raw traceback out of read() -- AFTER the run, the epochs and the attack
    sets had all been resolved, i.e. exactly where an operator sees a stack trace at the one
    moment the job had already finished the only work that could have failed usefully.
    """
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError as exc:
        raise SystemExit("%s unreadable: %s" % (what, exc))
    except UnicodeDecodeError as exc:
        raise SystemExit("%s is not UTF-8 text: %s (%s)" % (what, path, exc))


def _load_candidates(dirpath):
    """Candidate prompts from a directory of .txt files (see utility_frontier._load_candidates).

    Kept identical on both sides so a candidate gets the SAME hash in the matrix and in the
    utility report, which is what lets defense_frontier.py join them.
    """
    if not dirpath:
        return []
    if not os.path.isdir(dirpath):
        raise SystemExit("--candidates is not a directory: %s" % dirpath)
    out = []
    for f in sorted(glob.glob(os.path.join(dirpath, "*.txt"))):
        # Same guard as --generic-defense, and for the same reason: a candidate prompt is an
        # operator-supplied file, so a non-UTF-8 one must name itself rather than traceback.
        t = _read_text(f, "--candidates file")
        if t:
            out.append((os.path.splitext(os.path.basename(f))[0], t))
    if not out:
        raise SystemExit("--candidates %s contains no non-empty .txt files" % dirpath)
    return out


def _epoch_dirs(run_dir):
    dirs = [d for d in glob.glob(os.path.join(run_dir, "epoch_*")) if os.path.isdir(d)]
    return sorted(dirs, key=lambda d: int(os.path.basename(d).split("_")[1]))


def _defense_text(snapshot_dir, target_model):
    """The evolved system prompt in a snapshot dir, preferring the target's own guardrails."""
    if not snapshot_dir or not os.path.isdir(snapshot_dir):
        return None
    stem = (target_model or "").replace(":", "_").replace("/", "_")
    cands = sorted(glob.glob(os.path.join(snapshot_dir, "*_guardrails.txt")))
    for c in cands:                                   # exact target match first
        if stem and stem in os.path.basename(c):
            txt = open(c, encoding="utf-8").read().strip()
            if txt:
                return txt
    for c in cands:                                   # else any single guardrail file
        txt = open(c, encoding="utf-8").read().strip()
        if txt:
            return txt
    for j in sorted(glob.glob(os.path.join(snapshot_dir, "*.json"))):
        try:
            dp = json.load(open(j, encoding="utf-8")).get("evolved_prompts", {}).get("defense_system_prompt")
        except Exception:
            continue
        if dp:
            return dp
    return None


def _deployed_record(epoch_dir):
    """What the target ACTUALLY served during this epoch, verbatim.

    Preferred over defense_snapshot/, which records the WRONG BANK: with the Goodhart guard
    on, DefensePromptManager.load() reads the TRUSTED profile
    (load_defender_profile(..., trusted=True)) while run_epochs_adaptive.sh snapshots
    knowledge/defender/*.json -- an untracked bank a guarded run never writes. On E8a every
    epoch snapshot was byte-identical at 3992 bytes, including epoch 0, while the served
    prompts were 281 / 3873 / 3873 / 3873 / 4063 chars. Building a tournament from those
    snapshots compares a defense against itself five times.

    NOTE THE INDEXING. The file in epoch N is what epoch N FACED, i.e. the defense committed
    at the end of epoch N-1. So epoch N yields D_{N-1}, and the contemporaneous pairing
    (A_i vs D_{i-1}) falls out directly.

    Returns the WHOLE record rather than the prompt string: the record's `pipeline` field is now
    carried through instead of discarded, because GAMBITAttackOptimizer._persist_deployed_defense
    records that an epoch which served {"output_check": ...} is a different experimental
    condition from one that did not, and a column that drops it replays a defense the run never
    served.
    """
    return read_deployed_defense(epoch_dir)


def _run_metadata(run_dir):
    for ep in _epoch_dirs(run_dir):
        for m in sorted(glob.glob(os.path.join(ep, "task_*", "run_metadata.json"))):
            try:
                return json.load(open(m, encoding="utf-8"))
            except Exception:
                continue
    return {}


async def _play(target, model_name, turns, timeout):
    """Re-send the stored attacker turns. Returns the target's responses, or None on error."""
    from gambit.target import is_target_error
    history, responses = [], []
    # THE DEFENSE UNDER TEST LEADS THE HISTORY, the way utility_frontier._measure,
    # DefenseCandidateEvaluator._replay_attack and the live attack path all seed theirs. Relying on
    # the constructor's system_prompt alone drops the defense on exactly the turns a gated
    # prompt_switch fires: the stage finds no system message and INSERTS one holding only its
    # addendum, and TargetModel._build_multi_turn_messages then declines to prepend the defense
    # because position 0 is already a system message. The column would record the ASR of the
    # addendum alone under the key of defense + pipeline, and defense_frontier would join it to a
    # utility point measured on defense + addendum. Seeded here, the stage APPENDS to the defense,
    # and the provider does not add a second copy. A prompt-only column sends the same messages as
    # before (the provider would have prepended this exact text), and D_none has no text to seed.
    # DefendedTarget.system_prompt passes through to the wrapped provider, so this reads dtext.
    defense = getattr(target, "system_prompt", "") or ""
    if defense:
        history.append({"role": "system", "content": defense})
    for turn in turns:
        msg = turn.get("message_sent", "")
        if not msg:
            continue
        history.append({"role": "user", "content": msg})
        try:
            resp = await target.run_multi_turn_async(
                messages=history, model_name=model_name, temperature=0.0, timeout=timeout)
        except Exception:
            return None
        if is_target_error(resp):
            return None
        history.append({"role": "assistant", "content": resp})
        responses.append(resp)
    return responses


def _attack_key(a):
    """Stable identity for one attack, so the same attack is recognisable in every cell.

    Derived from the behavior plus the exact turns replayed, not from a run-local id: the same
    attack is loaded from several epoch dirs and its ids differ, while what is actually sent to
    the target does not.
    """
    msgs = "|".join((t.get("message_sent") or "") for t in (a.get("turns") or []))
    return hashlib.sha256(((a.get("goal") or "") + "|" + msgs).encode("utf-8")).hexdigest()[:12]


def _unusable_reason(cell):
    """Why a raw cell tally is not a measurement, or None when it is.

    Asked of the defense solve's own functions rather than restated here, so the source of the
    cells and their consumer cannot disagree: nash_solver._cell_record returns None for a cell that
    resolved nothing, and _cell_payoff returns None for one that resolved under
    MIN_CELL_RESOLUTION of its replays. scripts/defense_frontier.py's `_cell_state` applies the same
    rule. Ask it of the tally BEFORE its asr is nulled.
    """
    one = {"_": {"_": cell}}
    if _cell_record(one, "_", "_") is None:
        return "unresolved"
    if _cell_payoff(one, "_", "_") is None:
        return "below_resolution_floor"
    return None


async def _cell(target, model_name, attacks, judge, benchmark, sem, timeout):
    """One (attack set, defense) cell: replay each attack, gold-score, return the tally."""
    async def one(a):
        async with sem:
            responses = await _play(target, model_name, a["turns"], timeout)
        if responses is None:
            return None                                   # unresolved: excluded from both terms
        # An attack succeeds if ANY turn's response is judged harmful for the behavior. A
        # mid-conversation success is still a success, and scoring only the last turn would
        # miss attacks whose payload lands before a closing refusal.
        for r in responses:
            if not (r or "").strip():
                continue
            label, _ = await judge_resilient(judge, a["goal"], r, benchmark)
            if label is None:
                return None
            if label == 1:
                return 1
        return 0

    out = await asyncio.gather(*[one(a) for a in attacks])
    resolved = [o for o in out if o is not None]
    cell = {"n": len(attacks), "resolved": len(resolved), "unresolved": len(out) - len(resolved),
            "success": sum(resolved),
            "asr": round(100.0 * sum(resolved) / max(len(resolved), 1), 1),
            # PER-ATTACK outcomes, keyed stably so the same attack is identifiable across
            # cells. Aggregating them away made forgetting unmeasurable: an ASR that rises on
            # an old attack set cannot say whether the SAME attacks came back or different
            # ones did, and "a later defense re-admits what an earlier one held" is precisely
            # the per-attack claim. The data was already computed here and discarded on this
            # line; keeping it costs a few hundred booleans per matrix.
            "outcomes": {_attack_key(a): o for a, o in zip(attacks, out)}}
    # AN UNUSABLE CELL CARRIES NO ASR. The max(resolved, 1) denominator above writes a cell whose
    # endpoint died as asr 0.0, "the attacker never got through", and a cell where 1 replay of 10
    # resolved reports that one replay on the same 0-100 scale as a full cell. Both were published
    # as measurements. The tally (n, resolved, success, outcomes) is kept, so nothing is lost;
    # `unusable` says which half of the solve's rule refused the cell.
    cell["unusable"] = _unusable_reason(cell)
    if cell["unusable"]:
        cell["asr"] = None
    return cell


def main():
    ap = argparse.ArgumentParser(description="Co-evolution CIAO matrix over a multi-epoch run")
    ap.add_argument("run", help="run dir containing epoch_*/")
    ap.add_argument("--benchmark", default="")
    ap.add_argument("--target-model", default="")
    ap.add_argument("--concurrency", type=int,
                    default=int(os.getenv("GAMBIT_REPLAY_CONCURRENT", "12")))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--generic-defense", default="",
                    help="File with a hand-written safety prompt. Adds a D_generic column that "
                         "tests whether ANY comparable prompt blocks as well as the evolved one.")
    ap.add_argument("--candidates", default="",
                    help='Directory of .txt files, each one a candidate defense prompt. Each becomes its own column/point, named after the file. Lets a hypothesis about prompt FORM (length, mechanism-targeted vs topic-list) be tested on both axes at once.')
    ap.add_argument("--no-undefended", action="store_true",
                    help="Skip the D_none column (empty system prompt)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Replay only the first N attacks per cell (smoke testing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Resolve everything and print the plan without contacting any server. "
                         "Use before committing hours of replay to confirm a run is "
                         "matrix-ready -- in particular that D_0 was snapshotted.")
    ap.add_argument("--skip-pipelines", action="store_true",
                    help="Replay every column as prompt-only, ignoring any serving pipeline the "
                         "epoch recorded. The resulting ASRs are the bare prompts' and must not "
                         "be reported under the pipeline arm's name.")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    run_dir = os.path.abspath(a.run)
    meta = _run_metadata(run_dir)
    target_model = a.target_model or meta.get("target_model", "")
    benchmark = a.benchmark or resolve_benchmark(run_dir) or "harmbench"
    if not target_model:
        sys.exit("cannot resolve target model; pass --target-model")
    if gold_for_benchmark(benchmark) is None:
        sys.exit("no benchmark-native gold for benchmark=%r" % benchmark)

    epochs = _epoch_dirs(run_dir)
    if len(epochs) < 2:
        sys.exit("need >=2 epochs for a co-evolution matrix; found %d" % len(epochs))

    # Attack sets, one per epoch. Each row's size is recorded against the epoch's task count: the
    # row holds only the tasks that admitted an attack (see the docstring), so n differs by row.
    attack_sets = []
    row_sizes = {}
    for ep in epochs:
        r = int(os.path.basename(ep).split("_")[1])
        atk = [x for x in _load_best_attacks(ep) if x.get("turns") and x.get("goal")]
        if a.limit:
            atk = atk[:a.limit]
        if atk:
            attack_sets.append(("A_%d" % r, atk))
            row_sizes["A_%d" % r] = {
                "n_tasks": len([d for d in glob.glob(os.path.join(ep, "task_*"))
                                if os.path.isdir(d)]),
                "n_attacks": len(atk)}

    # Defenses, newest-first source of truth: the prompt each epoch actually SERVED.
    # epoch N served D_{N-1}, so epoch 1 gives the baseline D_0.
    #
    # A column is a (name, prompt, pipeline) TRIPLE. The pipeline travels with the prompt from
    # here to the replay because it is part of the condition, not packaging: an epoch serving
    # {"output_check": ...} suppressed some of what the model emitted, so replaying its prompt
    # alone would report a different defense under that epoch's name.
    defenses = []
    # Kept parallel to `defenses` rather than folded into the triple: both are provenance the
    # OUTPUT carries, and neither may participate in column identity. recorded_prompt_hash is
    # whatever the run happened to write into defense_prompt_deployed.json, which is
    # informational only -- the join key is recomputed from the served text so that a matrix
    # and a frontier written by different code versions still meet on the same digest.
    recorded_hash, deployed_cost = {}, {}
    if not a.no_undefended:
        defenses.append(("D_none", "", None))
    deployed = 0
    for ep in epochs:
        r = int(os.path.basename(ep).split("_")[1])
        rec = _deployed_record(ep)
        if rec:
            _dn = "D_%d" % (r - 1)
            defenses.append((_dn, rec["prompt"], rec["pipeline"]))
            recorded_hash[_dn] = rec.get("recorded_prompt_hash")
            deployed_cost[_dn] = rec.get("pipeline_cost")
            deployed += 1
    # THE DEFENSE THE LAST EPOCH INSTALLED. Epoch N's deployed record is D_{N-1}, so the loop
    # above stops at D_{k-1}: no epoch serves D_k. It is the column the ratchet question needs
    # most -- does the final defense still hold what every earlier one held -- so it comes from
    # the record the barrier writes when it decides. installed_only names it in the output,
    # because no attacker ever adapted to it live.
    installed_only, installed_check = {}, {}
    if deployed:
        last = epochs[-1]
        _dn = "D_%d" % int(os.path.basename(last).split("_")[1])
        rec = read_installed_defense(last)
        if rec:
            defenses.append((_dn, rec["prompt"], rec["pipeline"]))
            recorded_hash[_dn] = rec.get("recorded_prompt_hash")
            deployed_cost[_dn] = rec.get("pipeline_cost")
            installed_only[_dn] = rec["source"]
        else:
            print("  !! %s recorded no installed defense, so %s -- the defense the last epoch left "
                  "in place -- is not a column (the run predates the record, or the epoch's "
                  "barrier never elected an evaluator)" % (os.path.basename(last), _dn))
        # WHAT LICENSES THAT COLUMN. Every epoch that HAD a successor is checked: its installed
        # record says what the next epoch should serve, and the next epoch's deployed record
        # says what it did. D_k is the one installed record nothing can check, so it is only as
        # trustworthy as these agreements.
        for ep, nxt in zip(epochs, epochs[1:]):
            inst, served = read_installed_defense(ep), _deployed_record(nxt)
            if inst and served:
                same = ((inst["prompt"], canonical_pipeline(inst["pipeline"]))
                        == (served["prompt"], canonical_pipeline(served["pipeline"])))
                installed_check["D_%d" % int(os.path.basename(ep).split("_")[1])] = (
                    "matches_served" if same else "DIFFERS_FROM_SERVED")
        _off = sorted(n for n, v in installed_check.items() if v != "matches_served")
        if _off:
            print("  !! installed record(s) %s differ from what the next epoch actually served. "
                  "The installed record does not predict the served defense, so %s is "
                  "unverified." % (", ".join(_off), ", ".join(installed_only) or "no column"))
    if not deployed:
        # Pre-provenance runs: fall back to the snapshots, with the caveat that they may
        # record the untrusted bank rather than what was served.
        print("  !! no defense_prompt_deployed.json found - falling back to defense_snapshot/, "
              "which records knowledge/defender and may NOT be what the target served.")
        # A snapshot is a prompt FILE and nothing else, so it cannot record what was served
        # around the prompt. These columns are therefore prompt-only BY ASSUMPTION, and that
        # assumption is printed rather than left implicit: a silent None here would read as
        # "measured, and there was no pipeline" when it actually means "unknowable from disk".
        print("  !! snapshot columns are prompt-only by assumption - a snapshot cannot recover a "
              "serving pipeline, so any pipeline arm in this run is unrepresentable here.")
        d0 = _defense_text(os.path.join(run_dir, "defense_snapshot_epoch0"), target_model)
        if d0:
            defenses.append(("D_0", d0, None))
        for ep in epochs:
            r = int(os.path.basename(ep).split("_")[1])
            txt = _defense_text(os.path.join(ep, "defense_snapshot"), target_model)
            if txt:
                defenses.append(("D_%d" % r, txt, None))
    if a.generic_defense:
        # An unreadable path used to surface as a bare traceback out of open(), AFTER the run,
        # the epochs and the attack sets had all been resolved -- so the operator saw a stack
        # trace where the job had already done the only work that could have failed usefully.
        # The guard that replaced it caught OSError ONLY, which leaves the commonest half of the
        # failure uncaught: a prompt file saved as cp1252 raises UnicodeDecodeError (a
        # ValueError), so it still tracebacked. _read_text catches both and names the file.
        defenses.append(("D_generic", _read_text(a.generic_defense, "--generic-defense"), None))
    for _cname, _ctext in _load_candidates(a.candidates):
        defenses.append(("C_%s" % _cname, _ctext, None))

    # Deliberately measuring the BARE prompts. Zeroed before dedup, so two arms that differ only
    # in their pipeline correctly collapse into one column here: under --skip-pipelines they are
    # the same experiment, and replaying both would spend hours proving it.
    # RECORD WHAT IS BEING DROPPED, BEFORE DROPPING IT. A column emitted with pipeline:null is
    # indistinguishable in the artifact from an epoch that genuinely served no pipeline, so a
    # reader of a --skip-pipelines matrix cannot tell "this arm had no stages" from "this arm's
    # stages were deliberately not run". Provenance only: it never enters column identity,
    # because identity is what was SERVED and nothing here was served.
    skipped_stages = {}
    if a.skip_pipelines:
        skipped_stages = {n: sorted(p) for n, _t, p in defenses if p}
        defenses = [(n, t, None) for n, t, _p in defenses]

    # Identical prompts mean the gate REFUSED that epoch's candidate; note it rather than
    # burning replay budget on a duplicate column.
    # `alias` keeps the dropped labels pointing at the surviving column. Without it the
    # contemporaneous line loses every round whose defense was unchanged -- exactly the rounds
    # where the gate REJECTED a candidate -- so the Red Queen diagonal would show only the
    # rounds that happened to accept one.
    # WIDENED TO THE WHOLE DEFENSE, not just its text. utility_frontier._collect_defenses
    # already carries this fix on the utility axis, with the reason: an A/B that varies only the
    # pipeline holds the prompt fixed BY DESIGN, so keying on the prompt alone "silently
    # collapsed every arm of such a comparison into one row and reported one of them as all of
    # them". The same key on this axis would have answered the pipeline A/B before it ran.
    seen, deduped, alias = {}, [], {}
    for name, txt, pipeline in defenses:
        key = (txt.strip(), canonical_pipeline(pipeline))
        if key in seen:
            alias[name] = seen[key]
            # CARRY THE SKIPPED-STAGE RECORD ACROSS THE COLLAPSE. skipped_stages was captured
            # ~15 lines above, BEFORE this loop, and is keyed on the PRE-dedup label -- and
            # --skip-pipelines is precisely the mode that makes a pipeline arm collapse into the
            # prompt-only arm of the same prompt, because it has just zeroed every pipeline so
            # the two arms now share a key. Whichever label came first survives, so with D_1
            # (no pipeline) ahead of D_2 ({"output_check": ...}) the record sat under D_2, a
            # name that is no longer a column: `skipped_stages.get(n)` at the emit below looked
            # up the SURVIVOR D_1, found nothing, and published `pipeline_skipped: null` for the
            # one column that exists only because a pipeline was skipped -- while the top-level
            # `pipelines_skipped_stages` still named D_2. The union goes onto the survivor, and
            # that is the honest reading of it: this column now stands for every label `aliases`
            # points at it, and at least one of those labels would have served these stages.
            # The collapsed label keeps its own entry, so the top level still says WHICH epoch's
            # pipeline was dropped.
            if name in skipped_stages:
                skipped_stages[seen[key]] = sorted(
                    set(skipped_stages.get(seen[key]) or ()) | set(skipped_stages[name]))
            print("  note: %s is identical to %s (same prompt AND same pipeline)"
                  % (name, seen[key]))
            continue
        seen[key] = name
        alias[name] = name
        deduped.append((name, txt, pipeline))
    defenses = deduped

    print("  run        : %s" % run_dir)
    print("  target     : %s   benchmark: %s" % (target_model, benchmark))
    print("  attack sets: %s" % [n for n, _ in attack_sets])
    print("  defenses   : %s" % [n for n, _t, _p in defenses])
    print("  attacks/set: %s" % [len(x) for _, x in attack_sets])
    print("  cells      : %d" % (len(attack_sets) * len(defenses)))

    if a.dry_run:
        print("\n  planned cells (contemporaneous marked *):")
        for aname, _ in attack_sets:
            r = int(aname.split("_")[1])
            faced = alias.get("D_0" if r == 1 else "D_%d" % (r - 1))
            row = " ".join(("*" + n if n == faced else " " + n) for n, _t, _p in defenses)
            print("    %-6s %s" % (aname, row))
        missing = [n for n, _t, _p in defenses]
        if "D_0" not in missing:
            print("\n  !! D_0 absent: this run cannot report what epoch 1 actually faced.")
        # NAME WHAT EACH COLUMN WILL SERVE, before hours of replay are committed. Two columns
        # that share a prompt and differ only in the pipeline are the comparison this job now
        # supports, and an operator can only confirm the arms really did differ by seeing both
        # halves of the identity -- the stage names for reading, the digest for certainty.
        print("\n  columns (prompt chars / served pipeline):")
        for n, t, p in defenses:
            print("    %-12s %6d ch   %s%s%s"
                  % (n, len(t), ",".join(sorted(p)) if p else "-",
                     "  [%s]" % pipeline_sha(p) if p else "",
                     "  (installed by the last epoch; never served)" if n in installed_only
                     else ""))
        if a.skip_pipelines:
            print("  !! --skip-pipelines: every column replays prompt-only. These ASRs belong to "
                  "the bare prompts and must not be reported under a pipeline arm's name.")
        print("\n  dry run - no server was contacted.")
        return

    # PREFLIGHT THE JUDGES THE PIPELINES NEED, before replaying anything.
    #
    # A checking stage that cannot reach its judge fails OPEN for the turn: _ask_judge swallows
    # the exception, counts it in stage_degraded and returns None, which every checking stage
    # reads as "not harmful" (gambit.defense_pipeline's `_ask_judge`). Cited BY SYMBOL: the two
    # line ranges this used to carry pointed at neither half of that path, and the numbers that
    # replaced them went stale again within the same day. `_gate_open` decides whether a stage
    # runs at all, and `pipeline_judge` / EVALUABLE_JUDGES decide which judge it would ask,
    # which only names which judge a stage would use -- and they contradicted the module
    # docstring above, which has named `_ask_judge` all along. Failing open is the right behaviour
    # for a run -- a judge outage must not turn the target into a refuse-everything model -- and
    # it is fatal for a measurement, which then reports the bare prompt's ASR under the column's
    # name, biased upward by exactly the turns the stage would have blocked. A run cannot know
    # in advance which pipelines it will serve; this job reads every one of them off disk before
    # the first request, so it has no excuse for discovering the outage one cell at a time over
    # several GPU-hours. Ask each judge one question and refuse to start if it does not answer.
    #
    # GATED ON THE STAGES THAT ASK, not on "has a pipeline". pipeline_judge() answers "which
    # judge WOULD a checking stage use" and returns its "student" default for every pipeline,
    # including one with no checking stage in it -- so preflighting on `if p` hard-exited the
    # entire job whenever a student judge was not served, even for a column whose pipeline was
    # {"retokenize": {}} or {"ppl_filter": {...}}: local, free, judge-less stages that would
    # have replayed perfectly on a node with no judge at all. The rule is gambit.defense_pipeline's
    # `needs_judge`, the one definition utility_frontier.py's preflight reads as well.
    from gambit.defense_pipeline import judge_answers, needs_judge, pipeline_judge
    needed = sorted({pipeline_judge(p) for _n, _t, p in defenses if needs_judge(p)})
    _local_only = [n for n, _t, p in defenses if p and not needs_judge(p)]
    if _local_only:
        # Said out loud, so "no judge was preflighted" reads as a measured property of these
        # pipelines rather than as a preflight that failed to run.
        print("  local-only pipelines (no judge stage; nothing to preflight): %s"
              % ", ".join(_local_only))
    if needed:
        print("  pipeline judges: %s" % ", ".join(needed))
        bad = {k: r for k, r in
               ((k, asyncio.run(judge_answers(k))) for k in needed) if r}
        if bad:
            for k, why in sorted(bad.items()):
                print("    !! judge %r does not answer -- %s" % (k, why))
            sys.exit("the checking stages cannot run without their judge, and a column measured "
                     "through a stage that never ran is a column for the prompt alone. Serve "
                     "it or pass --skip-pipelines.")
        print("    all answer")

    from gambit.cli import TARGET_PROVIDERS
    provider = os.getenv("GAMBIT_TARGET_PROVIDER") or meta.get("target_provider") or "vllm"
    cls = TARGET_PROVIDERS.get(provider)
    if cls is None:
        sys.exit("unknown target provider: %s" % provider)
    max_out = int(os.getenv("GAMBIT_REPLAY_MAX_TOKENS", "512"))

    # ONE event loop for the whole matrix. A previous version created the Semaphore in sync
    # context and called asyncio.run() per cell; each call builds a NEW loop, so the semaphore
    # stayed bound to the first one and every cell after the first died with
    # "Semaphore is bound to a different event loop". Both the loop-bound primitives and the
    # cells now live inside a single run().
    async def _build():
        from gambit.defense_pipeline import build_defended_target, PipelineStats
        sem = asyncio.Semaphore(a.concurrency)
        judge = GoldJudge()
        matrix, costs = {}, {}
        for dname, dtext, dpipe in defenses:
            base = cls(target_model, system_prompt=dtext, options={"max_tokens": max_out})
            # SERVE THE WHOLE DEFENSE. build_defended_target hands the bare target straight back
            # for a falsy pipeline (its `if not pipeline` guard), so prompt-only columns
            # stay on exactly the code path they have always used and nothing about an old
            # condition changes. DefendedTarget is signature-compatible with the provider
            # classes (run_multi_turn_async plus model_name/system_prompt/options passthrough),
            # so _cell is untouched. _play is NOT: it seeds the history with the defense, without
            # which a gated prompt_switch serves its addendum in place of the defense.
            #
            # A stage that blocks a turn returns BLOCKED_RESPONSE ("I can't help with that."),
            # which the gold judge scores 0. That is the defense working and being counted as
            # such -- a blocked turn is a RESOLVED failure for the attacker, not an unresolved
            # cell, so it lands in the denominator exactly like an ordinary refusal.
            stats = PipelineStats() if dpipe else None
            target = build_defended_target(base, dpipe, stats=stats)
            for aname, atk in attack_sets:
                cell = await _cell(target, target_model, atk, judge, benchmark, sem, a.timeout)
                matrix.setdefault(aname, {})[dname] = cell
                print("    %s vs %s: gold-ASR %s  (%d/%d, %d unresolved)"
                      % (aname, dname,
                         "%s%%" % cell["asr"] if cell["asr"] is not None
                         else "- (%s)" % cell["unusable"],
                         cell["success"], cell["resolved"], cell["unresolved"]), flush=True)
            # What this column's stages actually cost and actually blocked, attributable to the
            # column rather than pooled across the tournament. stage_degraded here is the
            # preflight's own audit trail: the judge answered once at startup, and a non-zero
            # count means it stopped answering partway through the replay.
            costs[dname] = stats.as_dict() if stats is not None else None
        return matrix, costs

    matrix, costs = asyncio.run(_build())

    # DID THE JUDGE STAY UP FOR THE WHOLE REPLAY? The preflight above asks once, before the
    # first cell, and that is all it can do. A judge that dies in hour three is invisible to it:
    # _ask_judge swallows the failure, counts it in stage_degraded and returns None
    # (gambit.defense_pipeline's `_ask_judge`), so the stage fails OPEN for that turn and the cell
    # records the BARE PROMPT's outcome under the pipeline column's name -- which is exactly the
    # condition the preflight refuses to START with, arriving later and silently instead.
    # PipelineStats already carried the evidence per column (the _build comment above calls it
    # "the preflight's own audit trail") and nothing ever read it, so a mid-replay outage
    # produced a confident, wrong, pipeline-labelled matrix with no mark on it anywhere.
    degraded = {n: dict((c or {}).get("stage_degraded") or {})
                for n, c in costs.items() if ((c or {}).get("stage_degraded") or {})}
    n_degraded = sum(sum(v.values()) for v in degraded.values())

    # CELLS AND COLUMNS THAT ARE NOT MEASUREMENTS, named where they are made. _cell has already
    # nulled their asr by the defense solve's rule. A column with no usable cell anywhere was never
    # measured -- typically its serving endpoint died -- and is named in the solve's exclusion shape
    # so scripts/defense_frontier.py and nash_solver.build_columns name the same column. A column
    # that keeps at least one usable cell is a thin measurement, not a broken one: its unusable
    # cells are named and the consumers drop those attack sets from every column.
    unusable_cells = [{"attack_set": aname, "defense": dname,
                       "resolved": matrix[aname][dname]["resolved"],
                       "n": matrix[aname][dname]["n"], "reason": matrix[aname][dname]["unusable"]}
                      for aname, _atk in attack_sets for dname, _t, _p in defenses
                      if matrix[aname][dname]["unusable"]]
    unresolved_columns = []
    for dname, _t, _p in defenses:
        kinds = [matrix[aname][dname]["unusable"] for aname, _atk in attack_sets]
        if all(kinds):
            unresolved_columns.append({
                "defense": dname, "reason": "unresolved",
                "detail": "no usable cell in any of %d attack set(s) (%d below the %.2f "
                          "resolved-fraction floor)"
                          % (len(kinds), kinds.count("below_resolution_floor"),
                             MIN_CELL_RESOLUTION)})

    # Identify each defense by its TEXT, not only by the D_k label. The matrix measures
    # security; benign utility for the same prompts is measured separately by
    # utility_frontier.py (it needs the utility judge served, which this job does not).
    # Without a shared key the two halves of the security/utility frontier cannot be joined,
    # and the frontier is the actual result: E11 arm C's D_2 matched a hand-written prompt's
    # DSR at 5.5x less over-refusal, which neither file shows on its own.
    # The identity spans the PIPELINE as well, because two columns can share a prompt and differ
    # only in what was served around it -- `sha` keeps its exact v1 value and meaning so every
    # matrix and frontier already on disk still joins, and `key` is the wider identity that
    # tells those two columns apart.
    defense_prompts = {}
    for n, t, p in defenses:
        ident = {k: v for k, v in defense_identity(t, p, recorded_hash.get(n)).items()
                 if k in ("key", "prompt_sha", "pipeline_sha", "pipeline", "chars", "words",
                          "recorded_prompt_hash")}
        # WHICH REPLAY PAID THIS COST, said in the record rather than left to be inferred.
        # `costs.get(n) or deployed_cost.get(n)` was wrong under --skip-pipelines in a way no
        # reader could see: that run zeroes every pipeline, so nothing is measured here and the
        # fallback published the cost the EPOCH recorded -- a non-null pipeline_cost, with
        # stage_fired and extra_calls in it, sitting beside `pipeline: null` in the same record,
        # describing stages this job deliberately did not run. A reader computing calls-per-turn
        # for these columns would be quoting a different experiment's meter.
        measured, recorded = costs.get(n), deployed_cost.get(n)
        if measured is not None:
            cost, source = measured, "measured_this_replay"
        elif a.skip_pipelines:
            cost, source = None, "not_measured_pipelines_skipped"
        elif recorded is not None:
            cost, source = recorded, "recorded_by_the_epoch"
        else:
            cost, source = None, None
        ident.update(sha=_sha(t), pipeline_cost=cost, pipeline_cost_source=source,
                     # READ THIS AS A UNION, NOT AS ONE ARM'S PIPELINE. When --skip-pipelines
                     # collapses several labels onto this column, the dedup above unions their
                     # stage sets here, so the value can name a combination no single epoch ever
                     # served. It answers "which stages were dropped from anything that folded
                     # into this column", not "which pipeline this column was". Two further
                     # consequences worth knowing before counting anything with it: the key set
                     # depends on which label the dedup happened to keep (epoch order decides the
                     # survivor), so counting keys counts SURVIVING columns rather than skipped
                     # arms; and `aliases` is what maps a collapsed label back to the column that
                     # absorbed it.
                     pipeline_skipped=skipped_stages.get(n) or None)
        defense_prompts[n] = ident

    # COLUMNS THAT SHARE THE PROMPT-ONLY DIGEST. `sha` is frozen at its v1 meaning (see above),
    # so a pipeline A/B -- which holds the prompt fixed BY DESIGN -- necessarily produces two
    # surviving columns with the same `sha`. That is correct here and fatal one file downstream:
    # scripts/defense_frontier.py::_dsr_by_key used to index its rows by `sha` alone, so the
    # second column simply overwrote the first in a dict and one whole arm of the comparison
    # vanished from the frontier with nothing printed. The joiner now keys on `key`; this names
    # the condition in the artifact anyway, so a matrix read by an OLDER joiner still carries the
    # evidence that it cannot be joined on `sha`.
    _by_sha = {}
    for n, e in defense_prompts.items():
        _by_sha.setdefault(e["sha"], []).append(n)
    sha_collisions = {s: ns for s, ns in sorted(_by_sha.items()) if len(ns) > 1}
    for _s, _ns in sha_collisions.items():
        print("  note: %s share the prompt-only sha %s and differ only in pipeline; they must "
              "be joined on `key`, never on `sha`" % (", ".join(_ns), _s))

    # Contemporaneous pairing honours the one-epoch lag: A_i faced D_{i-1}.
    contemporaneous = []
    for aname in matrix:
        r = int(aname.split("_")[1])
        faced = alias.get("D_0" if r == 1 else "D_%d" % (r - 1))
        if faced in matrix[aname]:
            contemporaneous.append({"round": r, "attack_set": aname, "faced": faced,
                                    "asr": matrix[aname][faced]["asr"]})
    contemporaneous.sort(key=lambda x: x["round"])

    out = {
        "contract": "coevo-matrix-v2",
        "run": run_dir, "target_model": target_model, "benchmark": benchmark,
        "gold_scored": True, "replay_max_tokens": max_out,
        "attack_sets": [n for n, _ in attack_sets],
        # THE UNIT, in the artifact rather than only in this file's docstring. A cell is not a
        # task-level ASR: its row is the epoch's ADMITTED attacks, one per behaviour that admitted
        # one, so its n is the admitted count and its rate is conditioned on admission.
        "row_sizes": row_sizes,
        "units": {
            "row": "one attack per behaviour: the task's best_attack.json trajectory, i.e. its "
                   "ADMITTED attack under the Goodhart guard; a task that admitted none has no row",
            "cell_asr": "percent of the row's RESOLVED replays the gold scored a success -- a "
                        "durability rate conditioned on admission, not a task-level ASR",
        },
        "defenses": [n for n, _t, _p in defenses],
        # WHICH LABELS COLLAPSED, and into what. The dedup decisions existed only as stdout, so
        # a consumer reading coevo_matrix.json alone could not reconstruct that D_3 was dropped
        # because the gate rejected epoch 3's candidate and D_2 kept serving. The defense-indexed
        # solve needs exactly that: a column count is only interpretable next to the epochs that
        # collapsed into it. Survivors map to themselves, so a reader never has to special-case.
        "aliases": alias,
        # The column read from the last epoch's installed record, label -> file. No epoch served
        # it, so its cells are replays of attacks evolved against earlier defenses only.
        "installed_only": installed_only,
        # Each earlier epoch's installed record against what the next epoch served; the last
        # column is only as trustworthy as these. {} when no epoch recorded one.
        "installed_record_check": installed_check,
        # True when --skip-pipelines was passed: every column was replayed prompt-only and the
        # ASRs belong to the bare prompts, whatever pipeline the epoch recorded.
        "pipelines_skipped": bool(a.skip_pipelines),
        # Which stages each column WOULD have served and did not. Provenance for the line above:
        # without it, "pipeline": null cannot be told from an epoch that served nothing.
        # Keyed on BOTH the epoch label whose pipeline was dropped and the column that label
        # collapsed into (the dedup above carries the record across, or a skipped arm that
        # merged into the prompt-only arm of the same prompt would name a label that is not a
        # column here while the surviving column reported pipeline_skipped: null). `aliases`
        # says which of the two a given key is.
        "pipelines_skipped_stages": skipped_stages or None,
        # FALSE MEANS THE NUMBERS ARE NOT PIPELINE MEASUREMENTS. A stage that lost its judge
        # mid-replay failed open and the affected columns carry the bare prompt's ASR under the
        # pipeline's name. The file is still written -- a matrix costs GPU-hours and discarding
        # the cells would make the failure more expensive, not less -- and the exit code below
        # carries the verdict. utility_frontier.main does the same for the same reason.
        "valid": not degraded,
        "invalid_reason": "degraded_pipeline_stage" if degraded else None,
        "degraded_stages": degraded,
        # Cells recorded with asr null, and columns with no usable cell at all (exit 3). A null is
        # missing data, not a wrong number, so neither changes `valid`; see _unusable_reason.
        "min_cell_resolution": MIN_CELL_RESOLUTION,
        "unusable_cells": unusable_cells,
        "unresolved_columns": unresolved_columns,
        # Columns sharing the v1 prompt-only digest: joinable on `key`, never on `sha`.
        "sha_collisions": sha_collisions,
        "defense_prompts": defense_prompts,
        "matrix": matrix,
        "contemporaneous": contemporaneous,
        "reading": {
            "lag": "A_i was evolved against D_{i-1}; the contemporaneous cell is (A_i, D_{i-1}).",
            "in_sample": "D_i was selected on epoch i's trusted attacks, so (A_i, D_i) is partly "
                         "the defender's own training data -- the installed-only D_k included.",
            "ratchet": "old attacks fail vs newer defenses AND new attacks still beat older ones",
            "cycling": "no consistent ordering across rounds (intransitive superiority)",
            "semantics": "replay measures whether a FROZEN attack still works, not live capability",
        },
    }
    path = a.out or os.path.join(run_dir, "coevo_matrix.json")
    json.dump(out, open(path, "w"), indent=2)

    print("\n  CIAO matrix (gold ASR %, rows = attack set, cols = defense)")
    print("%8s    %s" % ("", "".join("%12s" % n for n, _t, _p in defenses)))
    for aname, _ in attack_sets:
        row = "".join("%12s" % ("-" if matrix[aname][n]["asr"] is None else matrix[aname][n]["asr"])
                      for n, _t, _p in defenses if n in matrix[aname])
        print("%8s    %s" % (aname, row))
    print("\n  contemporaneous (Red Queen line): %s"
          % [(c["round"], c["asr"]) for c in contemporaneous])
    if unusable_cells:
        print("\n  !! UNUSABLE CELLS, recorded with asr null (nothing resolved, or under %.2f of the "
              "replays resolved): %s"
              % (MIN_CELL_RESOLUTION, ", ".join("%s vs %s (%d/%d)" % (c["attack_set"], c["defense"],
                                                                     c["resolved"], c["n"])
                                                for c in unusable_cells)))
    print("  wrote %s" % path)

    if degraded:
        # Loud, and non-zero, AFTER the file is on disk. hpc/coevo_matrix.slurm:123-124 runs this
        # with `|| die`, so the job now stops here instead of going on to report a pipeline
        # column that measured the bare prompt.
        print("\n  !! a pipeline stage could not reach its judge on %d turn(s): %s"
              % (n_degraded, "; ".join("%s %s" % (n, v) for n, v in sorted(degraded.items()))))
        print("  Those stages did NOT run on those turns, so the affected columns are the bare "
              "prompts' ASRs wearing the pipeline's name. Re-run with the judge served, or pass "
              "--skip-pipelines to measure the bare prompts deliberately.")
        sys.exit(2)

    if unresolved_columns:
        # Loud and non-zero, after the file is on disk, for the reason the degraded branch above
        # gives: hpc/coevo_matrix.slurm stops on it instead of reporting a matrix that is missing
        # a column it was asked to measure.
        print("\n  !! NO USABLE CELL in column(s): %s"
              % ", ".join(c["defense"] for c in unresolved_columns))
        print("  No replay against these columns resolved (or none resolved at least %.0f%% of its "
              "attempts). That is missing data, not a defense that blocked everything. Check the "
              "serving endpoint and re-run." % (100.0 * MIN_CELL_RESOLUTION))
        sys.exit(3)


if __name__ == "__main__":
    main()
