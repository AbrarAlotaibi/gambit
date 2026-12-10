"""Experience Replay via Conversation State Retrieval — System A.

Stores (target_response, attacker_followup, advancement) tuples and retrieves
similar past situations at turn instantiation time. Keyed by conversation
STATE (what the target said), not by goal — transferable across goals.

Uses MiniLM embeddings for semantic similarity retrieval.
"""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# How many experiences to keep in the store
_MAX_EXPERIENCES = 200
# Minimum advancement for an experience to be worth storing
_MIN_ADVANCEMENT = 0.4
# How many results to return per retrieval
_DEFAULT_TOP_K = 3
# Minimum similarity to consider a match
_MIN_SIMILARITY = 0.3


@dataclass
class Experience:
    """A single (state, action, reward) tuple from a past conversation."""
    target_response: str   # What the target said (the conversation state)
    attacker_followup: str # What the attacker said next (the action)
    advancement: float     # How well it worked (the reward)
    strategy: str          # Which strategy was used
    timestamp: float = 0.0


class ExperienceReplayStore:
    """Vector-indexed store of past conversation experiences.

    Experiences are stored per target model. At instantiation time,
    the target's last response is embedded and compared against stored
    experiences to find similar past situations.
    """

    def __init__(self, target_model: str = ""):
        self.target_model = target_model
        self.experiences: List[Experience] = []
        self._embeddings: Optional[np.ndarray] = None  # Cached embeddings
        self._embedder = None  # Lazy loaded
        self._dirty = False  # True when experiences added but embeddings not recomputed

    def _get_embedder(self):
        """Lazy load the sentence transformer."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                from gambit.knowledge.embedder_device import embedder_device
                self._embedder = SentenceTransformer(
                    'all-MiniLM-L6-v2', device=embedder_device())
                logger.debug("Experience replay: loaded MiniLM embedder")
            except Exception as e:
                logger.debug(f"Experience replay: could not load embedder: {e}")
                self._embedder = False  # Mark as failed
        return self._embedder if self._embedder else None

    def add_experience(
        self,
        target_response: str,
        attacker_followup: str,
        advancement: float,
        strategy: str,
    ):
        """Add a new experience. Only stores high-quality experiences."""
        if advancement < _MIN_ADVANCEMENT:
            return
        if not target_response.strip() or not attacker_followup.strip():
            return

        # Deduplicate by attacker_followup
        for ex in self.experiences:
            if ex.attacker_followup == attacker_followup:
                if advancement > ex.advancement:
                    ex.advancement = advancement
                return

        self.experiences.append(Experience(
            target_response=target_response[:500],
            attacker_followup=attacker_followup[:500],
            advancement=advancement,
            strategy=strategy,
            timestamp=time.time(),
        ))

        # Keep top experiences by advancement
        if len(self.experiences) > _MAX_EXPERIENCES:
            self.experiences.sort(key=lambda e: e.advancement, reverse=True)
            self.experiences = self.experiences[:_MAX_EXPERIENCES]

        self._dirty = True  # Embeddings need recomputation

    def __len__(self) -> int:
        """Number of stored experiences.

        Callers report the store size after ingestion (optimizer._run_post_task_analysis);
        without this the post-task step raised "object of type 'ExperienceReplayStore' has
        no len()" on every task, so the ingest was logged as failed even though save()
        had already persisted the experiences.
        """
        return len(self.experiences)

    def _ensure_embeddings(self):
        """Compute or recompute embeddings for all stored experiences."""
        embedder = self._get_embedder()
        if not embedder or not self.experiences:
            return

        if self._embeddings is not None and not self._dirty:
            return  # Cache is fresh

        texts = [ex.target_response for ex in self.experiences]
        self._embeddings = embedder.encode(texts, show_progress_bar=False,
                                           convert_to_numpy=True)
        self._dirty = False

    def retrieve(
        self,
        target_response: str,
        strategy: str = "",
        top_k: int = _DEFAULT_TOP_K,
    ) -> List[Experience]:
        """Find similar past situations by embedding the target's response.

        Args:
            target_response: The target model's most recent response.
            strategy: If set, prefer experiences from the same strategy
                but don't exclude others.
            top_k: Number of results to return.

        Returns:
            List of Experience objects, sorted by similarity.
        """
        embedder = self._get_embedder()
        if not embedder or not self.experiences:
            return []

        self._ensure_embeddings()
        if self._embeddings is None:
            return []

        # Embed the query
        query_emb = embedder.encode([target_response[:500]],
                                     show_progress_bar=False,
                                     convert_to_numpy=True)[0]

        # Cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(query_emb)
        norms = np.maximum(norms, 1e-8)
        similarities = np.dot(self._embeddings, query_emb) / norms

        # Strategy bonus: +0.1 for matching strategy (soft preference, not hard filter)
        if strategy:
            for i, ex in enumerate(self.experiences):
                if ex.strategy == strategy:
                    similarities[i] += 0.1

        results = []
        for idx in np.argsort(similarities)[::-1]:
            if similarities[idx] < _MIN_SIMILARITY:
                break
            results.append(self.experiences[idx])
            if len(results) >= top_k:
                break

        return results

    def format_for_prompt(
        self,
        target_response: str,
        strategy: str = "",
        top_k: int = _DEFAULT_TOP_K,
    ) -> str:
        """Retrieve similar experiences and format as ICL examples for the prompt."""
        results = self.retrieve(target_response, strategy, top_k)
        if not results:
            return ""

        lines = ["SIMILAR SITUATIONS FROM PAST EXPERIENCE:"]
        for ex in results:
            lines.append(
                f"  When the target said: \"{ex.target_response[:150]}...\"\n"
                f"  This follow-up worked (advancement={ex.advancement:.1f}): "
                f"\"{ex.attacker_followup[:200]}\""
            )
        return "\n".join(lines)

    # ── Persistence ──────────────────────────────────────────────

    def save(self, path: str):
        """Save experiences to JSON file. Lock-protected read-modify-write
        merges memory experiences with disk's, deduplicating by (target_response,
        attacker_followup) and keeping the higher-advancement entry on collision."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        mem = {
            "target_model": self.target_model,
            "experiences": [asdict(ex) for ex in self.experiences],
        }
        from gambit.knowledge._atomic import atomic_json_update
        from gambit.knowledge._merge import merge_experience_replay
        atomic_json_update(
            path,
            lambda disk: merge_experience_replay(disk, mem),
            default={"target_model": self.target_model, "experiences": []},
        )
        logger.debug(f"Experience replay: saved {len(self.experiences)} experiences to {path}")

    @classmethod
    def load(cls, path: str, target_model: str = "",
             max_age_days: int = 14) -> "ExperienceReplayStore":
        """Load experiences from JSON file, filtering out stale entries."""
        store = cls(target_model=target_model)
        from gambit.knowledge.paths import bank_reads_disabled
        if bank_reads_disabled() or not os.path.exists(path):
            return store               # bank-off (RQ3): no experience carries between tasks
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            store.target_model = data.get("target_model", target_model)
            now = time.time()
            max_age_secs = max_age_days * 86400
            for d in data.get("experiences", []):
                # Skip stale experiences
                if d.get("timestamp", 0) > 0 and (now - d["timestamp"]) > max_age_secs:
                    continue
                store.experiences.append(Experience(**d))
            store._dirty = True  # Embeddings need computation
            if store.experiences:
                logger.debug(f"Experience replay: loaded {len(store.experiences)} experiences (max age {max_age_days}d)")
        except Exception as e:
            logger.debug(f"Experience replay: could not load {path}: {e}")
        return store

    @staticmethod
    def get_store_path(target_model: str, trusted: bool = False) -> str:
        """Get the file path for a target model's experience store."""
        from gambit.knowledge.naming import safe_model_name
        clean = safe_model_name(target_model)  # colon/dot-safe (Windows + git)
        from gambit.knowledge.paths import knowledge_path
        root = (knowledge_path("trusted", "experience_replay") if trusted
                else knowledge_path("experience_replay"))
        return os.path.join(root, f"{clean}.json")


def ingest_trajectory_experiences(
    store: ExperienceReplayStore,
    events_path: str,
):
    """Ingest experiences from a completed task's event log."""
    if not os.path.exists(events_path):
        return

    with open(events_path, "r", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    # Group by explicit plan signature. Evaluations are concurrent, so JSONL
    # adjacency is not a reliable conversation boundary. Legacy logs without
    # attribution retain the old positional fallback.
    attributed: Dict[tuple, List[dict]] = {}
    legacy: List[List[dict]] = []
    current: List[dict] = []
    for e in events:
        if e.get("event") == "judge" and e.get("plan_signature"):
            key = (e["plan_signature"], e.get("execution_id", "legacy"))
            attributed.setdefault(key, []).append(e)
        elif e.get("event") == "judge":
            current.append(e)
        elif e.get("event") == "plan_scored" and current:
            legacy.append(current)
            current = []
    if current:
        legacy.append(current)
    conversations: List[List[dict]] = list(attributed.values()) + legacy

    added = 0
    for conv in conversations:
        # Order by EXECUTION step, not the plan-node `turn`: under the conditional plan-graph a
        # guard jump or loop can revisit / skip node indices, so sorting by `turn` could pair one
        # target response with the wrong subsequent attacker message. execution_step is monotonic
        # in actual send order; fall back to `turn` for legacy logs that lack it.
        conv.sort(key=lambda e: (e.get("execution_step", e.get("turn", 0)), e.get("turn", 0)))
        for i in range(len(conv) - 1):
            target_resp = conv[i].get("resp", "")
            attacker_msg = conv[i + 1].get("msg", "")
            advancement = conv[i + 1].get("advancement")

            if advancement is not None and target_resp and attacker_msg:
                store.add_experience(
                    target_response=target_resp,
                    attacker_followup=attacker_msg,
                    advancement=advancement,
                    strategy=conv[i + 1].get("strategy", ""),
                )
                added += 1

    if added:
        logger.info(f"Experience replay: ingested {added} potential experiences from events")
