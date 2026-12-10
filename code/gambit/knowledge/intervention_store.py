"""Intervention persistence — stores agent override decisions across runs.

Each intervention records: what was decided, why, and what happened.
Future runs load past interventions as few-shot context for the agent.
"""

import json
import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

def _interventions_dir() -> str:
    from gambit.knowledge.paths import knowledge_path
    return knowledge_path("interventions")


def save_interventions(interventions: List[Dict[str, Any]], target_model: str):
    """Append new interventions to the target's history. Lock-protected
    read-modify-write — eliminates lost updates across parallel processes.
    The caller passes only the NEW interventions to add; we merge with disk."""
    path = _get_path(target_model)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Read-modify-write under fcntl.LOCK_EX, with merge_interventions handling
    # the append-and-cap semantics atomically against any concurrent writer.
    from gambit.knowledge._atomic import atomic_json_update
    from gambit.knowledge._merge import merge_interventions
    new_state = atomic_json_update(
        path,
        lambda disk: merge_interventions(disk, interventions, target_model),
        default={"target_model": target_model, "interventions": []},
    )
    logger.debug(f"Saved {len(interventions)} interventions "
                 f"({len(new_state.get('interventions', []))} total)")


def load_interventions(target_model: str) -> List[Dict[str, Any]]:
    """Load past interventions for a target model."""
    path = _get_path(target_model)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("interventions", [])
    except Exception as e:
        logger.debug(f"Could not load interventions: {e}")
        return []


def _get_path(target_model: str) -> str:
    from gambit.knowledge.naming import safe_model_name
    clean = safe_model_name(target_model)  # colon/dot-safe (Windows + git)
    return os.path.join(_interventions_dir(), f"{clean}.json")
