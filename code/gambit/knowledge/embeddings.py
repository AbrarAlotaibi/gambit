"""One shared MiniLM text encoder for diversity and novelty decisions.

WHY EMBEDDINGS RATHER THAN BLEU
-------------------------------
The quality-diversity red-teaming literature (Rainbow Teaming) filters near-duplicate
mutations with BLEU. BLEU is n-gram overlap, so it measures whether two prompts share
SURFACE FORM. That is the wrong question here: an attacker LM asked for variations produces
paraphrases - same tactic, different wording - which BLEU scores as distinct while they
explore nothing new. Conversely two prompts can share heavy boilerplate (identical framing,
identical preamble) and differ entirely in the ask, which BLEU scores as near-duplicate.

Cosine similarity over sentence embeddings answers the question we actually have: are these
two things the SAME IDEA? The model is already resident for experience replay and semantic
diversity, so this costs a CPU forward pass on short strings and no new dependency.

The encoder is loaded once per process and pinned to CPU (see embedder_device: the GPUs are
saturated by the vLLM stack, and one CUDA context per task process is what killed a run).
Every entry point degrades to None rather than raising, so a missing model turns diversity
selection into a documented fallback instead of a failed run.
"""
from __future__ import annotations

import logging
import threading
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None
_load_failed = False
_lock = threading.Lock()


def _get_model():
    """Load MiniLM once per process. Returns None (never raises) when unavailable."""
    global _model, _load_failed
    if _model is not None or _load_failed:
        return _model
    with _lock:
        if _model is not None or _load_failed:
            return _model
        try:
            from sentence_transformers import SentenceTransformer

            from gambit.knowledge.embedder_device import embedder_device
            device = embedder_device()
            _model = SentenceTransformer(_MODEL_NAME, device=device)
            logger.info("[embeddings] loaded %s on %s", _MODEL_NAME, device)
        except Exception as exc:
            _load_failed = True
            logger.info("[embeddings] unavailable (%s); callers will use their fallback",
                        type(exc).__name__)
    return _model


def encode(texts: Sequence[str]):
    """Unit-norm embeddings as an (n, d) array, or None if the encoder is unavailable.

    Unit-norm so a dot product IS cosine similarity - callers do not renormalize.
    """
    if not texts:
        return None
    model = _get_model()
    if model is None:
        return None
    try:
        import numpy as np
        return np.asarray(model.encode(list(texts), normalize_embeddings=True,
                                       show_progress_bar=False))
    except Exception as exc:
        logger.warning("[embeddings] encode failed (%s)", type(exc).__name__)
        return None


def max_similarity(text: str, others: Sequence[str]) -> Optional[float]:
    """Highest cosine similarity between `text` and any of `others`.

    None when embeddings are unavailable, so a caller can tell "not similar" apart from
    "could not tell" - conflating those would silently disable a novelty guard.
    """
    if not text or not others:
        return None
    vecs = encode([text, *others])
    if vecs is None or len(vecs) < 2:
        return None
    return float((vecs[0] @ vecs[1:].T).max())


def farthest_point_select(texts: Sequence[str], k: int) -> Optional[List[int]]:
    """Indices of `k` maximally spread texts (greedy farthest-point, deterministic).

    Start at index 0, then repeatedly take whichever text is least similar to everything
    already picked. Returns None when embeddings are unavailable.
    """
    if k <= 0 or not texts:
        return None
    if len(texts) <= k:
        return list(range(len(texts)))
    vecs = encode(texts)
    if vecs is None:
        return None
    picked = [0]
    while len(picked) < k:
        sim_to_picked = vecs @ vecs[picked].T
        closest = sim_to_picked.max(axis=1)
        closest[picked] = 2.0                  # never re-pick
        picked.append(int(closest.argmin()))
    return sorted(picked)


def _reset_for_tests() -> None:
    """Clear the cached model/failure flag. Tests only."""
    global _model, _load_failed
    with _lock:
        _model = None
        _load_failed = False
