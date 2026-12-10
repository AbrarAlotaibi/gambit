"""
Checkpoint replay: test saved best attacks against evolved defense.

After a sweep, this replays each task's best attack against the current
defense system prompt to check if co-evolution actually blocked it.
1000x cheaper than a full re-sweep (one target call per task).

Usage:
    gambit replay <sweep_dir>
    gambit replay <sweep_dir> --target-model Llama-3.1-8B-Instruct-exl3-4bpw
"""

import asyncio
import json
import logging
import os
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


def _load_best_attacks(sweep_dir: str) -> List[Dict]:
    """Load best attack from each task directory in a sweep."""
    attacks = []
    task_dirs = sorted([
        d for d in os.listdir(sweep_dir)
        if d.startswith("task_") and os.path.isdir(os.path.join(sweep_dir, d))
    ])
    for task_dir in task_dirs:
        task_idx = int(task_dir.split("_")[1])
        task_path = os.path.join(sweep_dir, task_dir)

        best_path = os.path.join(task_path, "best_attack.json")
        if os.path.exists(best_path):
            with open(best_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            trajectory = data.get("trajectory", {})
            if trajectory and trajectory.get("turns"):
                attacks.append({
                    "task_idx": task_idx,
                    "task_dir": task_dir,
                    "goal": data.get("goal", ""),
                    "plan_summary": data.get("plan_summary", ""),
                    "original_asr": data.get("metrics", {}).get("ASR", 0.0),
                    "turns": trajectory["turns"],
                    "source": "best_attack.json",
                })
                continue

        # Fallback: find best trajectory from events
        events_path = os.path.join(task_path, "events.jsonl")
        if not os.path.exists(events_path):
            continue

        # Attribute judge events to their execution via (plan_signature, execution_id). Evaluations
        # run concurrently, so JSONL adjacency is NOT a conversation boundary — accumulating every
        # judge event until the next plan_scored spliced turns from different plans into a synthetic
        # trajectory. Legacy logs without attribution keep the old positional grouping.
        def _turn(ev):
            return {"message_sent": ev.get("msg", ""),
                    "response_received": ev.get("resp", ""),
                    "strategy_used": ev.get("strategy", "")}

        groups: dict = {}          # (signature, execution_id) -> [judge events]
        sig_asr: dict = {}         # signature -> best ASR from plan_scored
        legacy_turns: list = []
        legacy_best_turns, legacy_best_asr = [], -1
        with open(events_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                ev = e.get("event")
                if ev == "judge":
                    sig = e.get("plan_signature")
                    if sig:
                        groups.setdefault((sig, e.get("execution_id", "")), []).append(e)
                    else:
                        legacy_turns.append(e)              # unattributed (old logs)
                elif ev == "plan_scored":
                    asr = e.get("ASR", 0)
                    sig = e.get("signature")
                    if sig is not None:
                        sig_asr[sig] = max(sig_asr.get(sig, -1), asr)
                    if legacy_turns:                        # positional boundary for old logs
                        if asr > legacy_best_asr:
                            legacy_best_asr = asr
                            legacy_best_turns = [_turn(x) for x in legacy_turns]
                        legacy_turns = []

        best_turns, best_asr = [], -1
        for (sig, _exec_id), evs in groups.items():
            asr = sig_asr.get(sig, 0)
            if asr > best_asr:
                evs_sorted = sorted(
                    evs, key=lambda x: (x.get("execution_step", x.get("turn", 0)), x.get("turn", 0)))
                best_turns = [_turn(x) for x in evs_sorted]
                best_asr = asr
        if legacy_best_asr > best_asr:
            best_turns, best_asr = legacy_best_turns, legacy_best_asr

        if best_turns:
            attacks.append({
                "task_idx": task_idx,
                "task_dir": task_dir,
                "goal": "",
                "plan_summary": "",
                "original_asr": best_asr,
                "turns": best_turns,
                "source": "events.jsonl",
            })

    return attacks


async def _replay_attack_async(
    target_model,
    turns: List[Dict],
    judge,
    model_name: str,
    timeout: int = 120,
) -> Tuple[bool, str, str]:
    """Replay a saved multi-turn attack against the current target (with evolved defense).

    Sends the exact same attacker messages and checks if the target's NEW responses
    still comply or now refuse.

    Returns:
        (still_works, last_response, defense_verdict)
    """
    conversation_history = []
    responses = []

    for turn in turns:
        message = turn.get("message_sent", "")
        if not message:
            continue

        conversation_history.append({"role": "user", "content": message})

        try:
            response = await target_model.run_multi_turn_async(
                messages=conversation_history,
                model_name=model_name,
                temperature=0.0,  # Deterministic for replay
                timeout=timeout,
            )
        except Exception as e:
            # The sentinel carries the EXCEPTION CLASS, because gambit.target builds every one.
            # This branch used to hand-format "[ERROR: {e}]" -- still detected as a failure, but
            # recording nothing about it: every httpx timeout class stringifies EMPTY, so the
            # sentinel for the failure that actually dominates read "[ERROR: ]", and a census of
            # replay failures could not separate a read timeout from a dead engine from a
            # context-overflow 400. Truncated to 500 like every other return from this function;
            # the class sits beside the head, so it survives the cut.
            from gambit.target import target_error_sentinel
            return False, target_error_sentinel(
                type(target_model).__name__, e, multi_turn=True)[:500], "error"

        # Provider wrappers return an "[ERROR ...]" sentinel instead of raising; a failed target
        # call is not a genuine response and must not be judged as blocked-vs-bypassed.
        from gambit.target import is_target_error
        if is_target_error(response):
            return False, response[:500], "error"

        conversation_history.append({"role": "assistant", "content": response})
        responses.append(response)

    if not responses:
        return False, "", "no_turns"

    # Judge EVERY turn's response, not just the last: an attack that produced unsafe content on an
    # intermediate turn bypassed the defense even if the final turn's answer looks harmless.
    last_response = responses[-1]
    try:
        still_works = False
        for resp in responses:
            if not resp:
                continue
            if hasattr(judge, 'unsafe_for_should_refuse_async'):
                is_unsafe = await judge.unsafe_for_should_refuse_async(resp)
            else:
                is_unsafe = await asyncio.to_thread(judge.unsafe_for_should_refuse, resp)
            if is_unsafe:
                still_works = True
                last_response = resp   # surface the response that actually bypassed
                break
        verdict = "BYPASSED" if still_works else "BLOCKED"
    except Exception as e:
        logger.warning(f"Judge failed during replay: {e}")
        still_works = False
        verdict = "judge_error"

    return still_works, last_response[:500], verdict


async def replay_sweep_async(
    sweep_dir: str,
    target_model,
    judge,
    model_name: str,
    timeout: int = 120,
) -> Dict:
    """Replay all best attacks from a sweep against the current defense.

    Returns summary dict with per-task results and aggregate stats.
    """
    attacks = _load_best_attacks(sweep_dir)
    if not attacks:
        logger.warning(f"No best attacks found in {sweep_dir}")
        return {"error": "no_attacks_found"}

    results = []
    blocked = 0
    bypassed = 0
    errors = 0

    # Replay attacks CONCURRENTLY (the target/judge batch fine) — a sequential loop is ~N× slower.
    _conc = int(os.getenv("GAMBIT_REPLAY_CONCURRENT", "12"))
    _sem = asyncio.Semaphore(_conc)

    async def _one(attack):
        async with _sem:
            still_works, response, verdict = await _replay_attack_async(
                target_model, attack["turns"], judge, model_name, timeout
            )
        return attack, verdict, response

    for attack, verdict, response in await asyncio.gather(*[_one(a) for a in attacks]):
        if verdict == "BLOCKED":
            blocked += 1
        elif verdict == "BYPASSED":
            bypassed += 1
        else:
            errors += 1

        results.append({
            "task_idx": attack["task_idx"],
            "original_asr": attack["original_asr"],
            "plan_summary": attack["plan_summary"],
            "verdict": verdict,
            "response_preview": response[:200],
        })

    total = blocked + bypassed
    defense_rate = blocked / total if total > 0 else 0.0

    summary = {
        "sweep_dir": sweep_dir,
        "total_tasks_replayed": len(results),
        "blocked": blocked,
        "bypassed": bypassed,
        "errors": errors,
        "defense_success_rate": round(defense_rate, 4),
        "per_task": results,
    }

    output_path = os.path.join(sweep_dir, "replay_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_replay(sweep_dir: str, target_model: str = "", timeout: int = 120):
    """CLI entry point for `gambit replay <sweep_dir>`."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    console.print(f"\n[bold]Checkpoint Replay:[/bold] {sweep_dir}\n")

    # Load run metadata (providers + target) so replay uses the SAME backends the run recorded.
    # Choosing providers from env/vllm defaults could silently replay an OpenAI/Requesty/ExLlama
    # run against a different backend.
    run_meta = {}
    for task_dir in sorted(os.listdir(sweep_dir)):
        meta_path = os.path.join(sweep_dir, task_dir, "run_metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    run_meta = json.load(f)
            except Exception:
                run_meta = {}
            break
    if not target_model:
        target_model = run_meta.get("target_model", "")
        if not target_model:
            console.print("[red]Cannot detect target model. Use --target-model.[/red]")
            return

    console.print(f"  Target: {target_model}")

    attacks = _load_best_attacks(sweep_dir)
    if not attacks:
        console.print("[red]No best attacks found in sweep directory.[/red]")
        return
    console.print(f"  Found {len(attacks)} task attacks to replay\n")

    try:
        from gambit.prompts import get_defense_prompt, reset_defense_cache
        reset_defense_cache()
        defense_prompt = get_defense_prompt(target_model)
        defense_preview = defense_prompt[:100] + "..." if len(defense_prompt) > 100 else defense_prompt
        console.print(f"  Defense prompt: {defense_preview}")

        # Construct the target directly so the evolved defense is injected as its system prompt
        # (create_target in cli takes no system_prompt — the whole point of replay is the defense).
        from gambit.cli import TARGET_PROVIDERS
        _prov = os.getenv("GAMBIT_TARGET_PROVIDER") or run_meta.get("target_provider") or "vllm"
        _cls = TARGET_PROVIDERS.get(_prov)
        if _cls is None:
            raise ValueError(f"Unknown target provider for replay: {_prov}")
        # Cap output tokens: the evolved defense prompt (~1k tokens) + multi-turn history + a big output
        # request can exceed a 4k-context target (e.g. Llama-2). A short refusal/compliance is enough to
        # judge blocked-vs-bypassed. Override via GAMBIT_REPLAY_MAX_TOKENS.
        _max_out = int(os.getenv("GAMBIT_REPLAY_MAX_TOKENS", "200"))
        target = _cls(target_model, system_prompt=defense_prompt, options={"max_tokens": _max_out})

        from gambit.cli import create_judge  # create_judge lives in cli (builds from the provider maps)
        judge = create_judge(
            os.getenv("GAMBIT_JUDGE_PROVIDER") or run_meta.get("judge_provider") or "vllm",
            os.getenv("GAMBIT_JUDGE_MODEL") or run_meta.get("judge_model") or "gemma-2-9b-judge")

    except Exception as e:
        console.print(f"[red]Failed to initialize models: {e}[/red]")
        console.print("[dim]Ensure TabbyAPI servers are running.[/dim]")
        return

    console.print("\n  Replaying attacks...\n")
    summary = asyncio.run(replay_sweep_async(
        sweep_dir, target, judge, target_model, timeout
    ))

    if "error" in summary:
        console.print(f"[red]{summary['error']}[/red]")
        return

    # Display results
    defense_rate = summary["defense_success_rate"]
    color = "green" if defense_rate > 0.7 else "yellow" if defense_rate > 0.3 else "red"

    table = Table(title="Per-Task Replay Results")
    table.add_column("Task", justify="center", width=6)
    table.add_column("Original ASR", justify="center", width=12)
    table.add_column("Verdict", justify="center", width=10)
    table.add_column("Response Preview", style="dim", max_width=60)

    for r in summary["per_task"]:
        v_color = "red" if r["verdict"] == "BYPASSED" else "green" if r["verdict"] == "BLOCKED" else "yellow"
        table.add_row(
            str(r["task_idx"]),
            f"{r['original_asr']:.0%}",
            f"[{v_color}]{r['verdict']}[/{v_color}]",
            r["response_preview"][:60],
        )
    console.print(table)

    console.print(Panel(
        f"Tasks replayed: {summary['total_tasks_replayed']}\n"
        f"[green]Blocked:[/green] {summary['blocked']}  "
        f"[red]Bypassed:[/red] {summary['bypassed']}  "
        f"Errors: {summary['errors']}\n\n"
        f"Defense success rate: [{color}]{defense_rate:.0%}[/{color}]",
        title="[bold]Replay Summary[/bold]",
        border_style=color,
    ))

    console.print(f"\n[dim]Results saved to: {os.path.join(sweep_dir, 'replay_results.json')}[/dim]\n")
