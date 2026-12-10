"""Pin WHICH judge produced a run's numbers.

THE HOLE THIS CLOSES. run_metadata records judge NAMES -- `judge-student-qwen7b`,
`gemma-2-9b-judge`. Those are vLLM `--served-model-name` labels, chosen by the launch script.
Re-merge the student LoRA and the served name is byte-identical while the weights are not, so
two runs can report the same judge and mean different judges. Nothing on disk distinguishes
them, which makes "was this drop the defense or the judge?" unanswerable after the fact -- the
attribution ambiguity that makes a moving evaluator unusable as an instrument.

Judge versions are meant to change between experiments. The requirement is not that they never
move, but that every run says exactly which version it used.

WHY NOT HASH THE WEIGHTS. A judge checkpoint is multiple GB; digesting it in full on every task
process would cost more than the judging. Instead each weight file contributes its name, size,
and a sample of its head and tail bytes. A re-merge writes different tensor content, so the
sampled bytes differ; a rename or a re-download of identical weights does not. This is a
CHANGE DETECTOR, not a cryptographic identity -- it answers "same checkpoint as last run?",
which is the question that matters here.

Never raises: provenance must not be able to break a run.
"""
import hashlib
import logging
import os

logger = logging.getLogger(__name__)

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt")
_SAMPLE_BYTES = 65536

# env var -> the role it plays in a run. Set by the launch script, which is the only place that
# knows the real checkpoint directories (the CLI sees URLs and served names, never paths).
JUDGE_PATH_ENV = {
    "GAMBIT_GATE_PRIMARY_PATH": "gate_primary",
    "GAMBIT_GATE_CONFIRMER_PATH": "gate_confirmer",
    "GAMBIT_GOLD_PATH": "gold",
    "GAMBIT_UTILITY_JUDGE_PATH": "utility_judge",
}


def digest_model_dir(path: str) -> str:
    """Content-sensitive digest of a served checkpoint, or "" if it cannot be read."""
    if not path or not os.path.isdir(path):
        return ""
    try:
        files = sorted(
            f for f in os.listdir(path)
            if f.lower().endswith(_WEIGHT_SUFFIXES) and os.path.isfile(os.path.join(path, f))
        )
        if not files:
            return ""
        h = hashlib.sha256()
        for name in files:
            full = os.path.join(path, name)
            size = os.path.getsize(full)
            h.update(name.encode("utf-8"))
            h.update(str(size).encode("utf-8"))
            with open(full, "rb") as f:
                h.update(f.read(_SAMPLE_BYTES))
                if size > _SAMPLE_BYTES * 2:
                    f.seek(-_SAMPLE_BYTES, os.SEEK_END)
                    h.update(f.read(_SAMPLE_BYTES))
        return h.hexdigest()[:16]
    except Exception as exc:
        logger.debug("judge digest failed for %s: %s", path, exc)
        return ""


def collect_judge_digests() -> dict:
    """Digest every judge checkpoint the launch script identified.

    Returns {role: {"path": ..., "sha256": ...}} for roles whose env var is set. A role with an
    unreadable path is reported with an empty digest rather than dropped, so the run records
    that the pin was ATTEMPTED and failed -- silence would look like the role did not exist.
    """
    out = {}
    for env, role in JUDGE_PATH_ENV.items():
        path = os.getenv(env, "").strip()
        if not path:
            continue
        out[role] = {"path": path, "sha256": digest_model_dir(path)}
    return out
