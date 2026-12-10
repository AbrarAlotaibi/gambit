"""Single source of truth for turning a provider:model spec into a filesystem-safe stem.

Model specs look like ``vllm:llama2-target`` or ``bedrock:openai.gpt-oss-20b-1:0``. The ``:``
(and ``.``) are illegal in Windows filenames and break ``git checkout`` on Windows, so every
knowledge bank that names a file after a model MUST route the name through this helper. It maps
any char outside ``[A-Za-z0-9_-]`` to ``_`` — e.g. ``vllm:llama2-target`` -> ``vllm_llama2-target``,
``bedrock:openai.gpt-oss-20b-1:0`` -> ``bedrock_openai_gpt-oss-20b-1_0`` (the convention the
defender/strategy_weights banks already used via bank._clean_model_name).
"""
import re

_UNSAFE = re.compile(r'[^A-Za-z0-9_-]')


def safe_model_name(name: str) -> str:
    """Filesystem/Windows/git-safe stem for a model spec (colon- and dot-free)."""
    return _UNSAFE.sub('_', name or '').strip('_')
