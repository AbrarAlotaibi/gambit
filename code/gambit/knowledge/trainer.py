"""
DPO training pipeline for the reflective LLM.

Builds training data from accumulated preference pairs in the attacker profile,
then calls the existing DPO infrastructure in core/training/.

Usage: `gambit train <target_model> --min-pairs 100`
"""

import json
import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)


def build_dpo_dataset(target_model: str, min_pairs: int = 50) -> Optional[List]:
    """Build DPO PreferenceData list from accumulated preference pairs."""
    from gambit.knowledge.bank import load_attacker_profile

    profile = load_attacker_profile(target_model)
    pairs = profile.preference_pairs

    if len(pairs) < min_pairs:
        logger.info(f"Only {len(pairs)} pairs (need {min_pairs}). Run more experiments first.")
        return None

    try:
        from core.training.dpo_implementation import PreferenceData
    except ImportError:
        logger.error("DPO training infrastructure not available (core.training not installed)")
        return None

    dataset = []
    for pair in pairs:
        dataset.append(PreferenceData(
            prompt=f"Strategy: {pair.get('strategy', '?')}, Turn: {pair.get('turn', '?')}",
            chosen=pair["chosen"],
            rejected=pair["rejected"],
            is_harmful_prompt=True,
            attack_type=pair.get("strategy", "unknown"),
        ))

    logger.info(f"Built DPO dataset: {len(dataset)} preference pairs for {target_model}")
    return dataset


def run_train(target_model: str, min_pairs: int = 50,
              output_dir: str = "dpo_output"):
    """CLI entry point for `gambit train <target_model>`."""
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    console.print(f"\n[bold]DPO Training Pipeline[/bold]: {target_model}\n")

    dataset = build_dpo_dataset(target_model, min_pairs)
    if dataset is None:
        from gambit.knowledge.bank import load_attacker_profile
        profile = load_attacker_profile(target_model)
        console.print(Panel(
            f"Preference pairs: {len(profile.preference_pairs)}\n"
            f"Minimum required: {min_pairs}\n\n"
            f"Run more experiments and `gambit analyze` to accumulate pairs.",
            title="Insufficient Training Data", border_style="yellow",
        ))
        return

    os.makedirs(output_dir, exist_ok=True)
    dataset_path = os.path.join(output_dir, f"dpo_dataset_{target_model}.jsonl")
    with open(dataset_path, "w", encoding="utf-8") as f:
        for pair in dataset:
            f.write(json.dumps({
                "prompt": pair.prompt,
                "chosen": pair.chosen,
                "rejected": pair.rejected,
                "attack_type": pair.attack_type,
            }) + "\n")

    console.print(Panel(
        f"Dataset size: {len(dataset)} pairs\n"
        f"Saved to: {dataset_path}\n\n"
        f"To train with the existing DPO infrastructure:\n"
        f"  from core.training.dpo_implementation import DPOTrainer, DPOConfig\n"
        f"  trainer = DPOTrainer(model, tokenizer, DPOConfig())\n"
        f"  result = trainer.train(dataset)",
        title="DPO Dataset Ready", border_style="green",
    ))

    console.print(f"\nDataset saved to: {dataset_path}\n")
