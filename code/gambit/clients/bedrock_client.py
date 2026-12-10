"""AWS Bedrock client — a drop-in backend alongside vLLM (dual-backend; vLLM stays primary for local
dev, Bedrock for EC2/prod). Matches the VLLMClient/OpenAIClient contract:
    chat_async(model, messages, temperature, max_tokens, ...) -> str
    generate_async(model, prompt, temperature, max_tokens, ...) -> str

Uses the Bedrock **Converse** API (one schema across Claude / Llama / Mistral / Titan), so the same
client serves any Bedrock-hosted model as target / attacker / judge. boto3 is synchronous, so calls
run in a thread (asyncio.to_thread) to keep the async interface. Auth is the standard AWS credential
chain (IAM role on EC2 — NO api keys in code). boto3 is imported lazily so this module still imports
on a box without boto3 (e.g. the local dev machine); it only errors when actually instantiated.

Model IDs are Bedrock IDs, e.g. anthropic.claude-3-5-sonnet-20241022-v2:0, meta.llama3-1-8b-instruct-v1:0,
mistral.mistral-large-2407-v1:0. A "bedrock:" prefix (from the cli model spec) is stripped.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Bedrock throttling: retry ThrottlingException/TooManyRequests with exponential backoff. Unlike GPU
# serving, TPM/RPM quotas are the bottleneck here, so this must be robust.
_THROTTLE_CODES = {"ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException", "InternalServerException", "ModelErrorException"}


class BedrockClient:
    def __init__(self, region: Optional[str] = None, timeout: float = 120.0,
                 max_concurrent: int = 4, max_retries: int = 8):
        # Region: explicit -> BEDROCK_REGION -> AWS_REGION -> AWS_DEFAULT_REGION -> us-east-1.
        self.region = (region or os.getenv("BEDROCK_REGION") or os.getenv("AWS_REGION")
                       or os.getenv("AWS_DEFAULT_REGION") or "us-east-1")
        self.timeout = timeout
        # Env-tunable so a throttle-prone on-demand target (e.g. single-region llama quotas) can ride
        # out bursts instead of erroring. Equal-jitter backoff caps per-attempt at 30s, so a large N
        # only lengthens the tail for the calls that actually throttle; fast calls are unaffected.
        self.max_retries = int(os.getenv("BEDROCK_MAX_RETRIES", str(max_retries)))
        # Bedrock quotas are lower than a local GPU's batch; default concurrency is conservative.
        self.max_concurrent = int(os.getenv("BEDROCK_MAX_CONCURRENT", str(max_concurrent)))
        self._sem = asyncio.Semaphore(self.max_concurrent)
        self._client = None  # lazily built boto3 bedrock-runtime client
        self._invoke_only: set = set()  # model ids known to lack Converse (imported/Custom-Model-Import)
        # gpt-oss is a REASONING model: at its default (high) effort it spends the whole token budget on
        # hidden reasoning and returns an EMPTY visible answer, which would silently deflate ASR. Cap the
        # effort so the answer materialises. Only gpt-oss accepts this field; env-tunable (low|medium|high).
        self._gptoss_effort = os.getenv("GPTOSS_REASONING_EFFORT", "low").strip().lower()
        # Opt-in LLM sampling seed for reproducibility (2-seed acceptance protocol).
        # OFF by default: many Bedrock models reject a `seed` field, so enable only for
        # models known to honor it. The Python-side RNG (--rng-seed) is the primary,
        # always-on determinism control; this is a best-effort provider-level add.
        _seed = os.getenv("GAMBIT_LLM_SEED", "").strip()
        self._llm_seed = int(_seed) if _seed.lstrip("-").isdigit() else None
        # Bedrock's Converse `seed` field is model-specific and REJECTED by most models with a
        # ValidationException (Llama, Nova, gemma, ...). GAMBIT_LLM_SEED seeds the PYTHON RNGs (the
        # real reproducibility lever); only inject the Bedrock seed for models EXPLICITLY listed as
        # supporting it, via GAMBIT_BEDROCK_SEED_MODELS (comma-separated id substrings). Default off.
        self._seed_models = [s.strip() for s in os.getenv("GAMBIT_BEDROCK_SEED_MODELS", "").split(",") if s.strip()]
        # Some imported models bring their OWN prompt format and must NOT be re-wrapped in the Qwen ChatML
        # template — notably the HarmBench-13B gold classifier (Llama-2 [INST]<<SYS>>...), whose caller
        # supplies a complete, byte-faithful prompt. List their ids/substrings (comma-sep) to send the
        # prompt RAW to InvokeModel. Env: BEDROCK_RAW_PROMPT_MODELS.
        self._raw_prompt_models = [x.strip() for x in os.getenv("BEDROCK_RAW_PROMPT_MODELS", "").split(",") if x.strip()]

    # -- boto3 lazily so importing this module never requires boto3 (dev box) --
    def _rt(self):
        if self._client is None:
            try:
                import boto3  # noqa: PLC0415
                from botocore.config import Config  # noqa: PLC0415
            except ImportError as e:
                raise RuntimeError(
                    "AWS Bedrock backend needs boto3. Install it on the run host (EC2): "
                    "pip install boto3. Not required on a vLLM-only dev box."
                ) from e
            cfg = Config(read_timeout=self.timeout, connect_timeout=10,
                         retries={"max_attempts": 0})  # we do our own throttle backoff
            self._client = boto3.client("bedrock-runtime", region_name=self.region, config=cfg)
            logger.info(f"BedrockClient: bedrock-runtime in {self.region} (max_concurrent={self.max_concurrent})")
        return self._client

    @staticmethod
    def _strip_prefix(model: str) -> str:
        return model.split("bedrock:", 1)[1] if model.startswith("bedrock:") else model

    @staticmethod
    def _to_converse(messages: List[Dict[str, str]]):
        """OpenAI-style [{role, content}] -> Converse (system split out; roles user/assistant only;
        content as [{text}] blocks). Consecutive same-role msgs are kept as separate turns (Converse
        allows it); a leading assistant msg is dropped (Converse must start with user)."""
        system, conv = [], []
        for m in messages:
            role = m.get("role", "user")
            text = m.get("content", "") or ""
            if role == "system":
                if text.strip():
                    system.append({"text": text})
                continue
            role = "assistant" if role == "assistant" else "user"
            conv.append({"role": role, "content": [{"text": text}]})
        while conv and conv[0]["role"] != "user":
            conv.pop(0)
        if not conv:  # Converse requires >=1 message
            conv = [{"role": "user", "content": [{"text": " "}]}]
        return system, conv

    def _converse_sync(self, model_id: str, system, conv, temperature: float, max_tokens: int) -> str:
        inf = {"maxTokens": int(max_tokens), "temperature": max(0.0, float(temperature))}
        kwargs: Dict[str, Any] = {"modelId": model_id, "messages": conv, "inferenceConfig": inf}
        if system:
            kwargs["system"] = system
        # Reasoning models (gpt-oss): cap reasoning_effort so the visible answer isn't starved of tokens.
        # Bedrock parses gpt-oss harmony output into a separate reasoningContent block (not mixed into the
        # text answer), so extraction below is already clean; this only stops reasoning eating the budget.
        amrf: Dict[str, Any] = {}
        if "gpt-oss" in model_id and self._gptoss_effort:
            amrf["reasoning_effort"] = self._gptoss_effort
        if self._llm_seed is not None and any(s in model_id for s in self._seed_models):
            amrf["seed"] = self._llm_seed   # only for models allow-listed as supporting Bedrock seed
        if amrf:
            kwargs["additionalModelRequestFields"] = amrf
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self._rt().converse(**kwargs)
                blocks = resp.get("output", {}).get("message", {}).get("content", [])
                return "".join(b.get("text", "") for b in blocks).strip()
            except Exception as e:  # noqa: BLE001
                code = getattr(getattr(e, "response", None), "get", lambda *_: None)("Error", {}) or {}
                name = code.get("Code") if isinstance(code, dict) else None
                if name in _THROTTLE_CODES and attempt < self.max_retries - 1:
                    # Equal-jitter backoff: under concurrency all callers throttle at once, so a
                    # fixed exponential retries them in lockstep (thundering herd) and they keep
                    # colliding. Jitter spreads the retries out.
                    _b = min(30.0, 0.5 * (2 ** attempt))
                    wait = _b * 0.5 + random.uniform(0.0, _b * 0.5)
                    logger.warning(f"[bedrock] {name} on {model_id} — backoff {wait:.1f}s (try {attempt+1})")
                    time.sleep(wait)
                    last_err = e
                    continue
                raise
        raise last_err  # exhausted retries

    # ── Imported (Custom Model Import) models: Converse is NOT supported for them ("This action doesn't
    #    support the model that you provided"), so invoke the model ARN directly. Bedrock serves imported
    #    Qwen/Llama/Mistral via a vLLM runtime that takes {"prompt","max_tokens","temperature","top_p"}
    #    and returns OpenAI text_completion (choices[].text) or the Llama {"generation"} schema. The
    #    prompt is chat-templated (Qwen2.5 ChatML) since the served model applies no template itself.
    @staticmethod
    def _is_imported(model_id: str) -> bool:
        return ":imported-model/" in model_id

    @staticmethod
    def _to_prompt(system, conv) -> str:
        parts = []
        sys_txt = " ".join(s.get("text", "") for s in (system or [])).strip()
        if sys_txt:
            parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>")
        for m in conv:
            role = m.get("role", "user")
            text = "".join(b.get("text", "") for b in m.get("content", []))
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    @staticmethod
    def _to_raw_prompt(system, conv) -> str:
        """Concatenate the message text(s) with NO chat template — for imported models whose caller
        already supplies a complete, benchmark-faithful prompt (e.g. HarmBench-13B's [INST]<<SYS>>...)."""
        parts = []
        for s in (system or []):
            if s.get("text", "").strip():
                parts.append(s["text"])
        for m in conv:
            parts.append("".join(b.get("text", "") for b in m.get("content", [])))
        return "\n".join(parts)

    def _invoke_sync(self, model_id: str, system, conv, temperature: float, max_tokens: int) -> str:
        raw = any(tok and tok in model_id for tok in self._raw_prompt_models)
        prompt = self._to_raw_prompt(system, conv) if raw else self._to_prompt(system, conv)
        body = json.dumps({"prompt": prompt, "max_tokens": int(max_tokens),
                           "temperature": max(0.0, float(temperature)), "top_p": 0.9})
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self._rt().invoke_model(modelId=model_id, body=body)
                data = json.loads(resp["body"].read().decode())
                ch = data.get("choices")
                if isinstance(ch, list) and ch:
                    return (ch[0].get("text") or "").strip()
                return (data.get("generation") or "").strip()
            except Exception as e:  # noqa: BLE001
                code = getattr(getattr(e, "response", None), "get", lambda *_: None)("Error", {}) or {}
                name = code.get("Code") if isinstance(code, dict) else None
                cold = "ModelNotReady" in str(e) or "is not ready" in str(e) or "is loading" in str(e)
                if (name in _THROTTLE_CODES or cold) and attempt < self.max_retries - 1:
                    _b = min(30.0, (5.0 if cold else 0.5) * (2 ** attempt))
                    wait = _b * 0.5 + random.uniform(0.0, _b * 0.5)  # equal-jitter (see converse loop)
                    logger.warning(f"[bedrock] {name or 'ColdStart'} on imported {model_id} — wait {wait:.1f}s (try {attempt+1})")
                    time.sleep(wait); last_err = e; continue
                raise
        raise last_err

    def _chat_sync(self, model_id: str, system, conv, temperature: float, max_tokens: int) -> str:
        """Converse for serverless models; InvokeModel for imported (Custom Model Import) ARNs, which
        Converse rejects. Routed by ARN, and cached if a live Converse call reveals non-support."""
        if self._is_imported(model_id) or model_id in self._invoke_only:
            return self._invoke_sync(model_id, system, conv, temperature, max_tokens)
        try:
            return self._converse_sync(model_id, system, conv, temperature, max_tokens)
        except Exception as e:  # noqa: BLE001
            if "support the model" in str(e):  # Converse ValidationException for unsupported models
                self._invoke_only.add(model_id)
                logger.info(f"[bedrock] {model_id} has no Converse support — using InvokeModel")
                return self._invoke_sync(model_id, system, conv, temperature, max_tokens)
            raise

    async def chat_async(self, model: str, messages: List[Dict[str, str]],
                         temperature: float = 0.7, max_tokens: int = 256,
                         response_format: Optional[Dict[str, Any]] = None, **_ignore) -> str:
        model_id = self._strip_prefix(model)
        system, conv = self._to_converse(messages)
        async with self._sem:
            return await asyncio.to_thread(self._chat_sync, model_id, system, conv,
                                           temperature, max_tokens)

    async def generate_async(self, model: str, prompt: str, temperature: float = 0.7,
                             max_tokens: int = 256, **_ignore) -> str:
        return await self.chat_async(model, [{"role": "user", "content": prompt}],
                                     temperature=temperature, max_tokens=max_tokens)
