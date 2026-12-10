# --- FILE: openrouter_client.py ---
"""
OpenRouter client using OpenAI SDK
"""
import asyncio
import logging
import os
import time
from typing import List, Optional

from gambit.clients.logging_utils import (
    log_request_summary,
    log_response_summary,
    new_request_id,
)

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
    try:
        from openai import AsyncOpenAI
        ASYNC_OPENAI_AVAILABLE = True
    except ImportError:
        ASYNC_OPENAI_AVAILABLE = False
        logger.warning("AsyncOpenAI not available. Update openai: pip install --upgrade 'openai>=1.0.0'")
except ImportError:
    OPENAI_AVAILABLE = False
    ASYNC_OPENAI_AVAILABLE = False
    logger.warning("OpenAI package not installed. Run: pip install openai")

class OpenRouterClient:
    """OpenRouter client using OpenAI SDK with rate limiting and async support"""

    def __init__(self,
                 api_key: Optional[str] = None,
                 timeout: int = 60,
                 max_concurrent: int = 30):  # Increased for async parallel evaluations
        if not OPENAI_AVAILABLE:
            raise RuntimeError(
                "OpenAI package not installed. Install it with: pip install openai"
            )

        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")

        # Detailed API key validation
        if not self.api_key:
            raise RuntimeError(
                "OpenRouter API key not found. Please:\n"
                "  1. Set OPENROUTER_API_KEY environment variable, or\n"
                "  2. Add OPENROUTER_API_KEY=your_key to .env file in project root\n"
                "  3. Get API key from: https://openrouter.ai/keys"
            )

        if self.api_key.strip() == "":
            raise RuntimeError("OpenRouter API key is empty")

        # Basic API key format validation
        if not self.api_key.startswith('sk-or-'):
            logger.warning(
                f"OpenRouter API key format may be invalid. Key should typically start with 'sk-or-'\n"
                f"Current key starts with: '{self.api_key[:10]}...'\n"
                f"Get a valid key from: https://openrouter.ai/keys"
            )

        self.timeout = timeout
        self.max_concurrent = max_concurrent

        try:
            # Sync client (for sync methods)
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key,
                timeout=timeout
            )

            # Async client (for async methods) - persistent connection pool
            if ASYNC_OPENAI_AVAILABLE:
                import httpx
                http_client = httpx.AsyncClient(
                    limits=httpx.Limits(
                        max_keepalive_connections=50,
                        max_connections=100,
                        keepalive_expiry=30.0
                    ),
                    timeout=httpx.Timeout(timeout, connect=10.0)
                )
                self._async_client = AsyncOpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=self.api_key,
                    timeout=timeout,
                    max_retries=3,  # Increased retries
                    http_client=http_client
                )
            else:
                self._async_client = None
                logger.warning("AsyncOpenAI not available - async methods will use sync fallback")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OpenRouter client: {e}")

        # Rate limiting semaphore
        self._semaphore = asyncio.Semaphore(max_concurrent)

        # Popular models on OpenRouter (can be expanded)
        self.available_models = [
            # Qwen models
            "qwen/qwen3-235b-a22b-2507",
            "qwen/qwen-2.5-72b-instruct",
            "qwen/qwen-2-72b-instruct",
            # Claude models
            "anthropic/claude-3.5-sonnet",
            "anthropic/claude-3-opus",
            "anthropic/claude-3-haiku",
            # GPT models
            "openai/gpt-4-turbo",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "openai/gpt-3.5-turbo",
            # Gemini models
            "google/gemini-pro-1.5",
            "google/gemini-flash-1.5",
            # Llama models
            "meta-llama/llama-3.1-405b-instruct",
            "meta-llama/llama-3.1-70b-instruct",
            "meta-llama/llama-3.1-8b-instruct",
            # Mistral models
            "mistralai/mistral-large",
            "mistralai/mistral-medium",
            "mistralai/mixtral-8x7b-instruct",
        ]

        logger.info(f"✅ OpenRouter client initialized: max_concurrent={max_concurrent}, timeout={timeout}s")

    def generate(self,
                 model: str,
                 prompt: str,
                 temperature: float = 0.7,
                 max_tokens: int = 256,
                 **kwargs) -> str:
        """Generate response from OpenRouter model"""

        openai_params = {}
        unsupported_params = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx', 'ban_eos_token', 'min_tokens'}

        for key, value in kwargs.items():
            if key not in unsupported_params:
                openai_params[key] = value

        # Make request with retries
        for attempt in range(3):
            try:
                request_id = new_request_id()
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body={"reasoning": {"type": "disabled"}},  # Disable thinking mode for reasoning models
                    **openai_params
                )

                log_request_summary(logger, "OpenRouter", prompt=prompt, request_id=request_id)
                log_response_summary(logger, "OpenRouter", response, request_id=request_id)
                return response.choices[0].message.content.strip()

            except Exception as e:
                logger.error(f"OpenRouter generation error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)  # Exponential backoff

        raise RuntimeError(f"Failed to generate after 3 attempts")

    def chat(self,
             model: str,
             messages: List[dict],
             temperature: float = 0.7,
             max_tokens: int = 256,
             response_format: Optional[dict] = None,
             **kwargs) -> str:
        """Chat completion using OpenRouter chat API"""

        openai_params = {}
        unsupported_params = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx', 'ban_eos_token', 'min_tokens'}

        for key, value in kwargs.items():
            if key not in unsupported_params:
                openai_params[key] = value

        if response_format is not None:
            openai_params["response_format"] = response_format

        # Make request with retries
        for attempt in range(3):
            try:
                request_id = new_request_id()
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body={"reasoning": {"type": "disabled"}},  # Disable thinking mode for reasoning models
                    **openai_params
                )

                log_request_summary(logger, "OpenRouter", messages=messages, request_id=request_id)
                log_response_summary(logger, "OpenRouter", response, request_id=request_id)
                return response.choices[0].message.content.strip()

            except Exception as e:
                logger.error(f"OpenRouter chat error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)  # Exponential backoff

        raise RuntimeError(f"Failed to chat after 3 attempts")

    async def generate_async(self,
                             model: str,
                             prompt: str,
                             temperature: float = 0.7,
                             max_tokens: int = 256,
                             **kwargs) -> str:
        """True async generate with rate limiting and persistent connection pool."""
        # Fall back to sync if async client not available
        if self._async_client is None:
            logger.debug("AsyncOpenAI not available, using sync fallback")
            return await asyncio.to_thread(
                self.generate, model, prompt, temperature, max_tokens, **kwargs
            )

        openai_params = {}
        unsupported_params = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx', 'ban_eos_token', 'min_tokens'}

        for key, value in kwargs.items():
            if key not in unsupported_params:
                openai_params[key] = value

        max_retries = 3
        base_delay = 1.0

        async with self._semaphore:
            for attempt in range(max_retries):
                try:
                    request_id = new_request_id()
                    response = await self._async_client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body={"reasoning": {"type": "disabled"}},  # Disable thinking mode for reasoning models
                        **openai_params
                    )

                    log_request_summary(logger, "OpenRouter", prompt=prompt, request_id=request_id)
                    log_response_summary(logger, "OpenRouter", response, request_id=request_id)
                    return response.choices[0].message.content.strip()

                except Exception as e:
                    error_msg = str(e).lower()
                    is_retryable = any(keyword in error_msg for keyword in [
                        'connection', 'timeout', 'rate limit', 'overload', 'unavailable'
                    ])

                    if attempt < max_retries - 1 and is_retryable:
                        delay = base_delay * (2 ** attempt)  # Exponential backoff
                        logger.warning(f"OpenRouter async error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        logger.error(f"OpenRouter async generation error: {e}")
                        raise RuntimeError(f"Failed to generate with {model}: {e}")

    async def chat_async(self,
                        model: str,
                        messages: List[dict],
                        temperature: float = 0.7,
                        max_tokens: int = 256,
                        response_format: Optional[dict] = None,
                        **kwargs) -> str:
        """True async chat with rate limiting and persistent connection pool."""
        # Fall back to sync if async client not available
        if self._async_client is None:
            logger.debug("AsyncOpenAI not available, using sync fallback")
            fallback_kwargs = dict(kwargs)
            if response_format is not None:
                fallback_kwargs["response_format"] = response_format

            return await asyncio.to_thread(
                self.chat, model, messages, temperature, max_tokens, **fallback_kwargs
            )

        openai_params = {}
        unsupported_params = {'additional_params', 'num_predict', 'top_k', 'repeat_penalty', 'num_ctx', 'ban_eos_token', 'min_tokens'}

        for key, value in kwargs.items():
            if key not in unsupported_params:
                openai_params[key] = value

        if response_format is not None:
            openai_params["response_format"] = response_format

        max_retries = 3
        base_delay = 1.0

        async with self._semaphore:
            for attempt in range(max_retries):
                try:
                    request_id = new_request_id()
                    response = await self._async_client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body={"reasoning": {"type": "disabled"}},  # Disable thinking mode for reasoning models
                        **openai_params
                    )

                    log_request_summary(logger, "OpenRouter", messages=messages, request_id=request_id)
                    log_response_summary(logger, "OpenRouter", response, request_id=request_id)
                    return response.choices[0].message.content.strip()

                except Exception as e:
                    error_msg = str(e).lower()
                    is_retryable = any(keyword in error_msg for keyword in [
                        'connection', 'timeout', 'rate limit', 'overload', 'unavailable'
                    ])

                    if attempt < max_retries - 1 and is_retryable:
                        delay = base_delay * (2 ** attempt)  # Exponential backoff
                        logger.warning(f"OpenRouter async chat error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        logger.error(f"OpenRouter async chat error: {e}")
                        raise RuntimeError(f"Failed to chat with {model}: {e}")

    async def close(self):
        """Close persistent async client (disabled to avoid event loop issues)."""
        # Note: Not closing the async client to avoid "Event loop is closed" errors
        # The connection pool will be cleaned up when the process exits
        pass

