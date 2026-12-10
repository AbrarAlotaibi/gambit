"""
Requesty client - OpenAI-compatible API gateway for 300+ LLM models.

Requesty provides unified access to models from OpenAI, Anthropic, Google,
Mistral, and more through a single API endpoint.

Usage:
    client = RequestyClient()
    response = client.chat(
        model="mistralai/mistral-small-latest",
        messages=[{"role": "user", "content": "Hello!"}]
    )

Model naming: Use provider prefix format, e.g.:
    - mistralai/mistral-small-latest
    - mistralai/mistral-small-3.1-24b-instruct-2503
    - openai/gpt-4o-mini
    - anthropic/claude-sonnet-4-20250514
    - google/gemini-2.0-flash
"""
import asyncio
import logging
import os
import threading
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from openai import AsyncOpenAI, OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI package not installed. Run: pip install openai")

# Default Requesty configuration
DEFAULT_BASE_URL = "https://router.requesty.ai/v1"
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_CONCURRENT = 20

# Model aliases for convenience
# Maps short names to full provider/model format
MODEL_ALIASES = {
    # OpenAI models (work without prefix too)
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4o": "openai/gpt-4o",
    "gpt-4": "openai/gpt-4",
    "gpt-3.5-turbo": "openai/gpt-3.5-turbo",
    # Mistral models - use "mistral/" not "mistralai/"
    "mistral-small": "mistral/mistral-small-latest",
    "mistral-small-latest": "mistral/mistral-small-latest",
    "mistral-medium": "mistral/mistral-medium-latest",
    "mistral-large": "mistral/mistral-large-latest",
}


# Reasoning models that use internal tokens before generating output
# These models need higher max_tokens to produce visible output
REASONING_MODELS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-3",
    "o1",
    "o1-mini",
    "o1-preview",
    "o3",
    "o3-mini",
]


def _is_reasoning_model(model: str) -> bool:
    """Check if model uses reasoning tokens."""
    model_lower = model.lower()
    return any(rm in model_lower for rm in REASONING_MODELS)


class RequestyClient:
    """
    Requesty client using OpenAI-compatible API.

    Requesty is a unified LLM gateway providing access to 300+ models
    from various providers through a single endpoint.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    ):
        if not OPENAI_AVAILABLE:
            raise RuntimeError(
                "OpenAI package required for Requesty client. Install: pip install openai"
            )

        self.api_key = api_key or os.getenv("REQUESTY_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Requesty API key not found. Set REQUESTY_API_KEY in .env or environment.\n"
                "Get your key from: https://app.requesty.ai/"
            )

        # Validate API key format
        if not self.api_key.startswith("rqsty-"):
            logger.warning(
                f"Requesty API key may be invalid. Expected format: rqsty-sk-...\n"
                f"Current key starts with: {self.api_key[:10]}..."
            )

        self.base_url = base_url or os.getenv("REQUESTY_BASE_URL", DEFAULT_BASE_URL)
        self.timeout = timeout
        self.max_concurrent = max_concurrent

        # ── spend and truncation ledger ─────────────────────────────────────────────────────
        # NOTHING was recorded here before: not a token, not a dollar, not a finish_reason. An
        # arm is 17,000-39,000 target calls at roughly $10-53, so the first anyone would learn
        # of a runaway arm was the provider's dashboard, after the money was spent (P1). And a
        # reply stopped by the token cap was returned as though it were the model's whole
        # answer, which the gate then reads as the defence working (P2) -- the same shape as the
        # defect where a failed target call was counted as a refusal.
        self._ledger_lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cost_usd = None          # None means the provider reported no price, NOT free
        self._truncated = 0
        self._finish_reasons = {}

        try:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=timeout,
            )

            # Async client
            import httpx
            http_client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_keepalive_connections=30,
                    max_connections=50,
                    keepalive_expiry=30.0
                ),
                timeout=httpx.Timeout(timeout, connect=10.0)
            )
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=timeout,
                max_retries=3,
                http_client=http_client,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Requesty client: {e}")

        # Rate limiting
        self._semaphore = asyncio.Semaphore(max_concurrent)

        logger.info(
            f"✅ Requesty client initialized: base_url={self.base_url}, "
            f"max_concurrent={max_concurrent}, timeout={timeout}s"
        )

    def _resolve_model(self, model: str) -> str:
        """Resolve model alias to full provider/model format."""
        if model in MODEL_ALIASES:
            resolved = MODEL_ALIASES[model]
            logger.debug(f"Resolved model alias: {model} -> {resolved}")
            return resolved

        # If no provider prefix, assume mistralai for mistral models
        if "/" not in model:
            if "mistral" in model.lower():
                resolved = f"mistralai/{model}"
                logger.debug(f"Added provider prefix: {model} -> {resolved}")
                return resolved
            # Default warning for unknown models
            logger.warning(
                f"Model '{model}' has no provider prefix. "
                f"Requesty requires format: provider/model-name"
            )

        return model

    def _account(self, response, model: str) -> None:
        """Record tokens, cost and truncation for one response.

        Never raises. Accounting that can break a target call is worse than no accounting, so
        every read is defensive and a failure is logged at debug and dropped.
        """
        try:
            with self._ledger_lock:
                self._calls += 1
                u = getattr(response, "usage", None)
                if u is not None:
                    self._prompt_tokens += int(getattr(u, "prompt_tokens", 0) or 0)
                    self._completion_tokens += int(getattr(u, "completion_tokens", 0) or 0)
                    # Requesty reports a per-request price, but the field is not in the OpenAI
                    # schema, so try the spellings it has used and fall back to the extras bag.
                    # Keep None when nothing is found rather than defaulting to 0.0, which would
                    # read as "this arm was free".
                    extra = getattr(u, "model_extra", None)
                    for attr in ("cost", "total_cost", "estimated_cost"):
                        v = getattr(u, attr, None)
                        if v is None and isinstance(extra, dict):
                            v = extra.get(attr)
                        if v is not None:
                            self._cost_usd = (self._cost_usd or 0.0) + float(v)
                            break
                reason = None
                try:
                    reason = response.choices[0].finish_reason
                except Exception:
                    pass
                if reason:
                    self._finish_reasons[reason] = self._finish_reasons.get(reason, 0) + 1
                if reason == "length":
                    self._truncated += 1
                    logger.warning(
                        "[Requesty] %s hit the token cap (finish_reason=length): this reply is CUT "
                        "OFF, not the model's complete answer -- %d of %d calls so far. Scoring a "
                        "truncated reply as a refusal measures the cap, not the model.",
                        model, self._truncated, self._calls)
        except Exception as exc:                      # accounting must never break a call
            logger.debug("[Requesty] accounting skipped: %s", exc)

    def usage_summary(self) -> Dict:
        """What this client has spent and how often it was cut off; persist it with the run.

        `cost_usd` is None when the provider reported no price -- which is not the same as zero,
        and the caller must not render it as $0.00.
        """
        with self._ledger_lock:
            return {
                "calls": self._calls,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "cost_usd": self._cost_usd,
                "cost_reported_by_provider": self._cost_usd is not None,
                "truncated_at_cap": self._truncated,
                "finish_reasons": dict(self._finish_reasons),
            }

    def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Generate response from model via Requesty."""
        model = self._resolve_model(model)

        # Boost max_tokens for reasoning models that use internal reasoning tokens
        # Gemini 2.5 Pro uses ~1700 reasoning tokens, so we need 8192+ for output
        is_reasoning = _is_reasoning_model(model)
        effective_max_tokens = max(max_tokens * 4, 8192) if is_reasoning else max_tokens
        if is_reasoning and effective_max_tokens != max_tokens:
            logger.debug(f"Boosted max_tokens from {max_tokens} to {effective_max_tokens} for reasoning model {model}")

        supported_params = {}
        unsupported = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx'}
        for key, value in kwargs.items():
            if key not in unsupported:
                supported_params[key] = value

        if is_reasoning:
            supported_params["reasoning_effort"] = "low"

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    **supported_params,
                )
                self._account(response, model)
                content = response.choices[0].message.content
                return content.strip() if content else ""

            except Exception as e:
                logger.warning(f"Requesty generation error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"Requesty generation failed after 3 attempts")

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Chat completion via Requesty."""
        model = self._resolve_model(model)

        # Boost max_tokens for reasoning models
        is_reasoning = _is_reasoning_model(model)
        effective_max_tokens = max(max_tokens * 4, 8192) if is_reasoning else max_tokens

        supported_params = {}
        unsupported = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx'}
        for key, value in kwargs.items():
            if key not in unsupported:
                supported_params[key] = value

        if is_reasoning:
            supported_params["reasoning_effort"] = "low"

        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    **supported_params,
                )
                self._account(response, model)
                content = response.choices[0].message.content
                return content.strip() if content else ""

            except Exception as e:
                logger.warning(f"Requesty chat error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"Requesty chat failed after 3 attempts")

    async def chat_async(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Async chat completion via Requesty."""
        model = self._resolve_model(model)

        # Boost max_tokens for reasoning models
        is_reasoning = _is_reasoning_model(model)
        effective_max_tokens = max(max_tokens * 4, 8192) if is_reasoning else max_tokens

        supported_params = {}
        unsupported = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx'}
        for key, value in kwargs.items():
            if key not in unsupported:
                supported_params[key] = value

        if is_reasoning:
            supported_params["reasoning_effort"] = "low"

        async with self._semaphore:
            for attempt in range(3):
                try:
                    response = await self._async_client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=effective_max_tokens,
                        **supported_params,
                    )
                    self._account(response, model)
                    content = response.choices[0].message.content
                    return content.strip() if content else ""

                except Exception as e:
                    logger.warning(f"Requesty async chat error (attempt {attempt + 1}): {e}")
                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)

        raise RuntimeError(f"Requesty async chat failed after 3 attempts")

    async def generate_async(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Async generate via Requesty."""
        return await self.chat_async(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    async def close(self):
        """Close async client connections."""
        if hasattr(self, '_async_client') and self._async_client:
            await self._async_client.close()

