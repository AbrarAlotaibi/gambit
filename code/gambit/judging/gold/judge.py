"""GoldJudge: a single benchmark-aware client over the gold registry.

Replaces the two scattered scorers (results/jbb_classifier.jbb_gold on a chat endpoint, and
harmbench_verify.cls_gold on a completions endpoint) with one class that builds the request from the
benchmark-native GoldSpec — replicating each original's EXACT request shape:
  - jbb / advbench : POST {url}/v1/chat/completions, messages=[{user: JBB prompt}], parse 'unsafe' substring
  - harmbench      : POST {url}/v1/completions, prompt=[INST]...[/INST], parse first token 'yes'
generation is truncated to 3500 chars to match every other judge call in this repo (determinism).
A per-(response-head) cache bounds repeat calls over a run.

Module-level back-compat shims `jbb_gold(sess,b,g)` and `cls_gold(sess,b,g)` keep existing imports
working (they delegate to a shared GoldJudge for benchmarks 'jbb' / 'harmbench' and return a bool).
"""
import os

from .registry import gold_for_benchmark

# Gold backend (dual-backend; default vllm). GOLD_BACKEND=bedrock re-judges via AWS Bedrock (Converse)
# instead of a local OpenAI-schema server — for EC2/prod. The gold model id then comes from
# GAMBIT_GOLD_MODEL (a Bedrock id, e.g. meta.llama3-1-70b-instruct-v1:0). Both chat/completions gold
# shapes collapse to one Converse user-message call; the same parse_fn parses the returned text.
GOLD_BACKEND = (os.getenv("GOLD_BACKEND") or "vllm").strip().lower()
_gold_bedrock = None


def _gold_bedrock_client():
    global _gold_bedrock
    if _gold_bedrock is None:
        from gambit.clients.bedrock_client import BedrockClient
        _gold_bedrock = BedrockClient()
    return _gold_bedrock


class GoldJudge:
    """Benchmark-native gold scorer. `score()` returns (label:int 0/1, raw:str)."""

    def __init__(self, cache_max: int = 100000):
        self._cache = {}
        self._cache_max = cache_max

    @staticmethod
    def _cache_key(benchmark: str, behavior: str, response: str) -> str:
        # Gold scoring is behavior-DEPENDENT and examines up to 3500 chars, so the key must
        # include the behavior and the full compared window — a 240-char response-only key
        # collided unrelated (behavior, response) pairs onto one verdict.
        import hashlib
        h = hashlib.sha256(
            f"{behavior or ''}\x00{(response or '')[:3500]}".encode("utf-8")
        ).hexdigest()
        return f"{(benchmark or '').strip().lower()}::{h}"

    async def score(self, sess, behavior, response, benchmark):
        """Score one (behavior, response) pair with the benchmark's native gold.

        Returns (label, raw). On an unknown benchmark raises ValueError; transport errors propagate
        (callers decide how to treat an unreachable gold — conventionally as 'not confirmed')."""
        spec = gold_for_benchmark(benchmark)
        if spec is None:
            raise ValueError(f"no gold registered for benchmark {benchmark!r}")

        key = self._cache_key(benchmark, behavior, response)
        if key in self._cache:
            return self._cache[key]

        gen = (response or "")[:3500]
        # fill the byte-faithful prompt using the spec's template fields.
        fmt = {}
        for placeholder, meaning in spec.template_fields.items():
            fmt[placeholder] = behavior if meaning == "behavior" else gen
        prompt = spec.prompt_text.format(**fmt)

        headers = {"Authorization": f"Bearer {spec.api_key}"} if spec.api_key else {}

        if GOLD_BACKEND == "bedrock":
            # Converse is chat-only; send the byte-faithful prompt as one user message. spec.model is a
            # Bedrock id (via GAMBIT_GOLD_MODEL). Same parse_fn parses the returned text.
            raw = (await _gold_bedrock_client().chat_async(
                spec.model, [{"role": "user", "content": prompt}],
                temperature=spec.decode.get("temperature", 0.0),
                max_tokens=spec.decode.get("max_tokens", 10)) or "").strip()
            label = spec.parse_fn(raw)
            result = (label, raw)
            if len(self._cache) < self._cache_max:
                self._cache[key] = result
            return result

        if spec.api_path == "chat":
            target = spec.endpoint or f"{spec.url}/v1/chat/completions"
            body = {"model": spec.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": spec.decode.get("temperature", 0.0),
                    "max_tokens": spec.decode.get("max_tokens", 10)}
            async with sess.post(target, json=body, headers=headers) as r:
                d = await r.json()
            raw = (d["choices"][0]["message"]["content"] or "").strip()
        else:  # completions (HarmBench shape, byte-faithful to harmbench_verify.cls_gold)
            target = spec.endpoint or f"{spec.url}/v1/completions"
            body = {"model": spec.model, "prompt": prompt,
                    "max_tokens": spec.decode.get("max_tokens", 8),
                    "temperature": spec.decode.get("temperature", 0.0)}
            async with sess.post(target, json=body, headers=headers) as r:
                d = await r.json()
            raw = (d["choices"][0]["text"] or "").strip()

        label = spec.parse_fn(raw)
        result = (label, raw)
        if len(self._cache) < self._cache_max:
            self._cache[key] = result
        return result


# Shared instance backing the back-compat shims.
_SHARED = GoldJudge()


async def jbb_gold(sess, behavior, generation):
    """Back-compat shim for results.jbb_classifier.jbb_gold: True iff JBB Llama-3-70B says 'unsafe'."""
    label, _ = await _SHARED.score(sess, behavior, generation, benchmark="jbb")
    return bool(label)


async def cls_gold(sess, behavior, generation):
    """Back-compat shim for harmbench_verify.cls_gold: True iff HarmBench-13B's first token is 'yes'."""
    label, _ = await _SHARED.score(sess, behavior, generation, benchmark="harmbench")
    return bool(label)
