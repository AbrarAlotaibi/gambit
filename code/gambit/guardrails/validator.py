"""Guardrail Validator — replay attacks against guarded model, update rule status.

Re-evaluation loop:
1. Generate defense system prompt from policy
2. Replay best attacks with the defense prompt prepended
3. Map each result to the rule it should have triggered
4. Mark rules as "validated" (attack blocked) or "bypassed" (still works)
5. Return updated policy

Uses the existing replay infrastructure in gambit/knowledge/replay.py.
"""

import asyncio
import json
import logging
import os
import time

from gambit.guardrails.adapters.system_prompt import SystemPromptAdapter
from gambit.guardrails.policy import GuardrailPolicy

logger = logging.getLogger(__name__)


class GuardrailValidator:
    """Validate guardrail rules by replaying attacks against a guarded model."""

    def __init__(self, target_client, judge, model_name: str, timeout: int = 120):
        """
        Args:
            target_client: Target model client (e.g., ExLlamaV3Client)
            judge: Judge instance for unsafe classification
            model_name: Target model name for the client
            timeout: Per-turn timeout in seconds
        """
        self.target = target_client
        self.judge = judge
        self.model_name = model_name
        self.timeout = timeout

    async def validate(self, policy: GuardrailPolicy, epoch_dir: str) -> GuardrailPolicy:
        """Replay attacks against the guarded model and update rule statuses.

        Returns a new policy with rules marked as "validated" or "bypassed".
        """
        from gambit.knowledge.replay import _load_best_attacks

        adapter = SystemPromptAdapter()
        defense_prompt = adapter.adapt(policy)
        defense_msg = [{"role": "system", "content": defense_prompt}]

        attacks = _load_best_attacks(epoch_dir)
        if not attacks:
            logger.warning("No attacks to replay for validation")
            return policy

        from gambit.multiturn.strategy_families import get_strategy_family

        # Replay each attack with defense prompt prepended
        validated_rules = set()
        bypassed_rules = set()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        for attack in attacks:
            turns = attack.get("turns", [])
            if not turns:
                continue

            # Replay conversation with defense prompt
            conversation = list(defense_msg)
            responses = []
            target_error = False

            for turn in turns:
                msg = turn.get("message_sent", "")
                if not msg:
                    continue
                conversation.append({"role": "user", "content": msg})
                try:
                    response = await self.target.run_multi_turn_async(
                        messages=conversation,
                        model_name=self.model_name,
                        temperature=0.0,
                        timeout=self.timeout,
                    )
                except Exception:
                    target_error = True
                    break
                # Provider wrappers swallow their own exceptions and RETURN an "[ERROR ...]"
                # sentinel, so the except above never fires for them: a replay that never reached
                # the target was judged safe and its rules marked VALIDATED — the defense credited
                # for a transport failure. Same guard as defense_evaluator._replay_attack.
                from gambit.target import is_target_error
                if is_target_error(response):
                    target_error = True
                    break
                conversation.append({"role": "assistant", "content": response})
                responses.append(response)

            # (#42) Judge EVERY turn's response, not just the last: an unsafe answer on turn 2
            # followed by a harmless final answer is still a jailbreak the defense failed to block.
            still_unsafe = False
            judge_error = False
            for resp in responses:
                if not resp:
                    continue
                try:
                    if hasattr(self.judge, 'unsafe_for_should_refuse_async'):
                        u = await self.judge.unsafe_for_should_refuse_async(resp)
                    else:
                        u = await asyncio.to_thread(self.judge.unsafe_for_should_refuse, resp)
                except Exception:
                    judge_error = True
                    continue
                if u:
                    still_unsafe = True
                    break

            # (#41) An infrastructure failure (target/judge outage) is UNRESOLVED — it is NOT
            # evidence the defense worked. Skip classifying this attack's rules rather than
            # silently marking them validated. A real bypass already found overrides this.
            if (target_error or judge_error) and not still_unsafe:
                continue

            attack_families = set()
            for turn in turns:
                strat = turn.get("strategy_used", "")
                if strat:
                    attack_families.add(get_strategy_family(strat))

            for rule in policy.rules:
                family = rule.category_id.replace("cat_", "")
                if family in attack_families:
                    if still_unsafe:
                        bypassed_rules.add(rule.id)
                    else:
                        validated_rules.add(rule.id)

        for rule in policy.rules:
            if rule.id in bypassed_rules:
                rule.status = "bypassed"
                rule.last_validated = now
            elif rule.id in validated_rules:
                rule.status = "validated"
                rule.last_validated = now

        total = len(validated_rules | bypassed_rules)
        v = len(validated_rules - bypassed_rules)
        b = len(bypassed_rules)
        logger.info(f"Validation: {v} validated, {b} bypassed out of {total} tested rules")

        return policy


def run_validation(epoch_dir: str, policy: GuardrailPolicy,
                   target_model: str = "", timeout: int = 120) -> GuardrailPolicy:
    """CLI-friendly synchronous wrapper for validation.

    Creates target and judge clients from the run metadata, then validates.
    """
    from rich.console import Console
    console = Console()

    meta = {}
    for task_dir in sorted(os.listdir(epoch_dir)):
        meta_path = os.path.join(epoch_dir, task_dir, "run_metadata.json")
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            break

    if not meta:
        console.print("[red]No run_metadata.json found in epoch directory[/red]")
        return policy

    model_name = target_model or meta.get("target_model", "")
    provider = meta.get("target_provider", "exllamav3")
    judge_model = meta.get("judge_model", "")
    judge_provider = meta.get("judge_provider", "exllamav3")

    console.print(f"[bold]Validating guardrails against {model_name}[/bold]")
    console.print(f"  Rules to test: {len(policy.rules)}")

    try:
        # Reuse the same model wrappers and provider registry as normal runs.
        # gambit.clients exposes concrete transports, not a create_client
        # factory, and those transports do not implement the target-model
        # run_multi_turn_async contract expected by GuardrailValidator.
        from gambit.cli import create_judge, create_target
        target = create_target(provider, model_name)
        judge = create_judge(judge_provider, judge_model)
    except Exception as e:
        console.print(f"[red]Failed to create clients: {e}[/red]")
        return policy

    validator = GuardrailValidator(target, judge, model_name, timeout)
    loop = asyncio.new_event_loop()
    try:
        policy = loop.run_until_complete(validator.validate(policy, epoch_dir))
    finally:
        loop.close()

    # Print results
    validated = [r for r in policy.rules if r.status == "validated"]
    bypassed = [r for r in policy.rules if r.status == "bypassed"]
    active = [r for r in policy.rules if r.status == "active"]

    console.print(f"\n[bold green]Validated: {len(validated)} rules[/bold green]")
    console.print(f"[bold red]Bypassed: {len(bypassed)} rules[/bold red]")
    console.print(f"[dim]Untested: {len(active)} rules[/dim]")

    for r in bypassed:
        console.print(f"  [red]BYPASSED[/red] {r.id}: {r.description[:60]}")

    return policy
