"""
vLLM Client via OpenAI-compatible API
Provides async and sync generation with streaming support

Features:
- OpenAI-compatible chat/completions
- Optional auto-start of vLLM server
- Per-model URL/port overrides
- Async connection pooling and concurrency limits
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    logging.warning("httpx not installed. Install with: pip install httpx")

from gambit.core.config import VLLM_API_KEY as _VLLM_API_KEY  # canonical vLLM api key (single source)

logger = logging.getLogger(__name__)


# The transport failures worth another attempt. httpx.TimeoutException is the PARENT of
# ReadTimeout / ConnectTimeout / WriteTimeout / PoolTimeout, and ReadTimeout is the class a
# server at its max_num_seqs actually produces: requests queue behind the ones being served, the
# read side waits, and the client gives up. The old tuple listed every connection-shaped error
# and omitted exactly that one -- so the failure mode load really produces was the only one never
# retried, and each one became a sentinel string the optimizer went on to score as a refusal.
if HTTPX_AVAILABLE:
    RETRYABLE_TRANSPORT_ERRORS = (
        httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.WriteError,
        httpx.RemoteProtocolError, ConnectionError,
    )
else:                        # tolerate a missing httpx at import time, as the import above does
    RETRYABLE_TRANSPORT_ERRORS = (ConnectionError,)


def transport_backoff(attempt: int, base: float, cap: float,
                      rng: Optional[random.Random] = None) -> float:
    """Seconds to wait before the next attempt: exponential, half-jittered, never zero.

    The jitter matters as much as the curve. 24 task processes retrying a loaded server in
    lockstep arrive together again, so half the delay is random to spread the herd. The other
    half is fixed, which is what makes a retry loop impossible to degenerate into the hot spin
    the old code ran: measured at ~104k attempts/second against a dead endpoint, because the
    _ensure_server_running it awaited returned from a 30 s status cache without probing anything.
    """
    window = min(float(cap), float(base) * (2 ** max(0, attempt)))
    half = window / 2.0
    return half + (rng or random).uniform(0.0, half)


# ── a failed call is UNMEASURED, never an answer ──────────────────────────────────────────────
# A call that fails produces no model answer, so it must not be scored as one. The optimizer
# treats whatever string it is handed as the target's reply, which is how an infrastructure
# failure came to be counted as a REFUSAL -- and an arm that failed more then looked better
# defended, because ASR, refusal_count and mean_advancement all move the defence's way. These
# are the failures this client can name precisely, so the caller can drop the row instead.
class UnmeasuredCallError(Exception):
    """A call that returned no model answer. The (candidate, task) row is UNMEASURED."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class ContextOverflowError(UnmeasuredCallError):
    """The request did not fit the window the model is actually served at.

    Trimming the history to make it fit would silently change the multi-turn escalation being
    measured -- the conversation IS the experiment -- so the call fails loudly instead.
    """


class OutputBudgetTooSmall(UnmeasuredCallError):
    """The window left fewer tokens for the answer than a reply is worth reading.

    The retry that shrinks max_tokens is kept, since it recovers most of these turns. Below the
    floor a stunted reply is not the model's answer, and judging one biases that turn against
    success -- the same direction as every other failure in this file.
    """

    def __init__(self, message: str, *, granted: int, floor: int, **kwargs):
        super().__init__(message, **kwargs)
        self.granted = granted
        self.floor = floor


# Greedy decoding: a request at or below this temperature is sent with top_k 1 and top_p 1.0, so the
# server cannot sample even where it treats temperature 0 loosely. The repetition penalty is NOT
# touched: a greedy request carries the same penalty as a sampled one.
GREEDY_TEMPERATURE = 0.01


def effective_sampling(temperature: float, top_p: float, top_k: int):
    """(top_p, top_k) exactly as a request at `temperature` is sent. ONE function for every request
    path below and for the target's run_metadata record (gambit.target.VLLMModel.sampling_record,
    e2e V22), so the record cannot drift from what goes on the wire."""
    if temperature <= GREEDY_TEMPERATURE:
        return 1.0, 1
    return top_p, top_k


# The wordings vLLM uses when a request does not fit its window.
_CONTEXT_FAILURE_MARKERS = ("maximum context length", "context length", "prompt length",
                            "max_model_len", "max_seq_len")


def is_context_failure(text: Optional[str]) -> bool:
    """True when a 4xx body says the request did not fit the window."""
    low = (text or "").lower()
    return any(marker in low for marker in _CONTEXT_FAILURE_MARKERS)


def body_excerpt(text: Optional[str], limit: int = 300) -> str:
    """The head of an error body, so an event can say what the server actually replied.

    Every httpx timeout class stringifies EMPTY, which is how a sentinel came to read
    "[ERROR calling vLLM (multi-turn): ]" with its cause erased. An HTTP failure does have a
    body, and carrying an excerpt of it is the difference between a diagnosable event and that.
    """
    s = " ".join((text or "").split())
    return s if len(s) <= limit else s[:limit] + "..."


def post_timeout_kwargs(timeout: Optional[float], *, connect: Optional[float] = None,
                        write: Optional[float] = None,
                        pool: Optional[float] = None) -> Dict[str, Any]:
    """`{"timeout": ...}` for a per-request override, or `{}` to keep the client's own default.

    A timeout belongs to ONE request. The target wrapper expresses one by assigning to the
    SHARED config around a call, which races every other conversation running on the same
    client -- and does not even take effect: the pooled AsyncClient was built with the timeout
    the config held at construction and keeps it, so a caller asking for 60 s was still sent
    with the configured 300. Returning an empty dict when the caller asks for nothing leaves
    that configured default exactly as it was, so a call that passes no timeout is unchanged.
    """
    if timeout is None:
        return {}
    extra = {k: v for k, v in (("connect", connect), ("write", write), ("pool", pool))
             if v is not None}
    return {"timeout": httpx.Timeout(float(timeout), **extra)}


def loop_semaphore(store, max_concurrent: int) -> asyncio.Semaphore:
    """The one semaphore belonging to the running event loop, created on first use.

    `asyncio.Semaphore._loop` stays None until a waiter actually blocks, so an identity test
    against that private attribute is TRUE on every uncontended call. Both clients used it to
    decide the semaphore was stale and handed out a FRESH one per call, which bounds nothing:
    max_concurrent was never enforced, and only the connection pool stood between 24 task
    processes x 8 rollouts and a target server serving max_num_seqs=12. Key by the loop object
    instead -- it is the thing that actually changes -- and key it weakly so a finished
    asyncio.run does not pin its loop alive.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.Semaphore(max_concurrent)   # no loop yet: nothing is in flight to bound
    sem = store.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(max_concurrent)
        store[loop] = sem
    return sem


@dataclass
class VLLMConfig:
    """Configuration for vLLM client"""
    base_url: str = "http://127.0.0.1:8000"
    timeout: int = 300
    health_timeout: float = 5.0
    # Tolerate a server reload (endpoint briefly down) instead of failing the in-flight call:
    # wait/retry connection errors for up to reconnect_wait seconds (covers a vLLM restart).
    reconnect_wait: float = 240.0
    # A transport failure gets a BOUNDED number of retries, each after a sleep (see
    # transport_backoff), rather than the unbounded unsleeping loop reconnect_wait alone licensed.
    transport_max_attempts: int = 4
    transport_backoff_base: float = 0.5
    transport_backoff_cap: float = 8.0
    enable_streaming: bool = True
    enable_batching: bool = True
    batch_size: int = 8
    max_concurrent: int = 8
    api_key: Optional[str] = None
    auto_start_server: bool = True
    vllm_path: str = "vllm"
    serve_host: str = "127.0.0.1"
    serve_port: int = 8000
    serve_model: Optional[str] = None
    tensor_parallel_size: Optional[int] = None
    gpu_memory_utilization: Optional[float] = None
    dtype: Optional[str] = None
    quantization: Optional[str] = None
    max_model_len: Optional[int] = None
    extra_args: str = ""
    # Role-specific clients (for example the frozen admission judge) must not
    # be redirected by a stale VLLM_MODEL_URL_* / VLLM_MODEL_PORT_* variable.
    pin_url: bool = False


class VLLMClient:
    """
    vLLM client using OpenAI-compatible API
    """

    def __init__(self, config: Optional[VLLMConfig] = None):
        if not HTTPX_AVAILABLE:
            raise ImportError("httpx is required. Install with: pip install httpx")

        self.config = config or self._load_config_from_env()

        self._async_client: Optional[httpx.AsyncClient] = None
        self._async_client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client_lock = asyncio.Lock()
        self._semaphores: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
        # Set by whoever owns the run's event log (see _note_transport_event). The client cannot
        # reach it, and a recovery that leaves no trace is indistinguishable from a healthy turn.
        self.on_transport_event: Optional[Callable[[str, Dict[str, Any]], None]] = None

        self._stats = {
            "total_requests": 0,
            "batch_requests": 0,
            "stream_requests": 0,
            "total_tokens": 0,
            "total_time": 0.0,
        }

        self._server_process: Optional[subprocess.Popen] = None
        self._server_started_by_client = False
        self._server_status_cache: Dict[str, float] = {}
        self._server_status_ttl: float = 30.0

        self._auto_trim_context: bool = os.getenv("VLLM_AUTO_TRIM", "true").lower() == "true"
        try:
            self._trim_margin_tokens = int(os.getenv("VLLM_TRIM_MARGIN", "128"))
        except ValueError:
            self._trim_margin_tokens = 128

        logger.info(f"VLLMClient initialized: {self.config.base_url}")

    def _load_config_from_env(self) -> VLLMConfig:
        """Load configuration from environment variables"""
        def _get_int(name: str, default: int) -> int:
            val = os.getenv(name)
            if val is None:
                return default
            try:
                return int(val)
            except ValueError:
                return default

        def _get_float(name: str, default: Optional[float]) -> Optional[float]:
            val = os.getenv(name)
            if val is None:
                return default
            try:
                return float(val)
            except ValueError:
                return default

        return VLLMConfig(
            base_url=os.getenv("VLLM_URL", "http://127.0.0.1:8000"),
            timeout=_get_int("VLLM_TIMEOUT", 300),
            health_timeout=float(os.getenv("VLLM_HEALTH_TIMEOUT", "5.0")),
            reconnect_wait=float(os.getenv("VLLM_RECONNECT_WAIT", "240.0")),
            enable_streaming=os.getenv("VLLM_STREAMING", "true").lower() == "true",
            enable_batching=os.getenv("VLLM_BATCHING", "true").lower() == "true",
            batch_size=_get_int("VLLM_BATCH_SIZE", 8),
            max_concurrent=_get_int("VLLM_MAX_CONCURRENT", 8),
            transport_max_attempts=_get_int("VLLM_TRANSPORT_MAX_ATTEMPTS", 4),
            transport_backoff_base=_get_float("VLLM_TRANSPORT_BACKOFF", 0.5),
            transport_backoff_cap=_get_float("VLLM_TRANSPORT_BACKOFF_CAP", 8.0),
            api_key=_VLLM_API_KEY,  # canonical key (gambit.core.config) — single source for all vLLM auth
            auto_start_server=os.getenv("VLLM_AUTO_START", "true").lower() == "true",
            vllm_path=os.getenv("VLLM_PATH", "vllm"),
            serve_host=os.getenv("VLLM_SERVE_HOST", "127.0.0.1"),
            serve_port=_get_int("VLLM_SERVE_PORT", 8000),
            serve_model=os.getenv("VLLM_MODEL"),
            tensor_parallel_size=_get_int("VLLM_TENSOR_PARALLEL_SIZE", 0) or None,
            gpu_memory_utilization=_get_float("VLLM_GPU_MEMORY_UTILIZATION", None),
            dtype=os.getenv("VLLM_DTYPE") or None,
            quantization=os.getenv("VLLM_QUANTIZATION") or None,
            max_model_len=_get_int("VLLM_MAX_MODEL_LEN", 0) or None,
            extra_args=os.getenv("VLLM_SERVE_ARGS", ""),
        )

    def _strip_vllm_prefix(self, model_name: str) -> str:
        if model_name.lower().startswith("vllm:"):
            return model_name[len("vllm:"):]
        if model_name.lower().startswith("vllm/"):
            return model_name.split("/", 1)[1]
        return model_name

    def _normalize_model_suffixes(self, model_name: str) -> List[str]:
        """Generate candidate suffixes for env var lookups."""
        base = self._strip_vllm_prefix(model_name).lower()
        base = re.sub(r"[_-](awq|gptq|gguf|exl[23])[_-]?.*$", "", base, flags=re.IGNORECASE)
        base = re.sub(r"[_-]\\d+bpw$", "", base, flags=re.IGNORECASE)
        v1 = base.replace("-", "_").replace(".", "_")
        v2 = re.sub(r"[^a-z0-9]+", "_", base)
        v1 = v1.rstrip("_")
        v2 = v2.rstrip("_")
        seen = set()
        out = []
        for v in [v1, v2]:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def _get_model_url_from_env(self, model_name: str) -> Optional[str]:
        for suffix in self._normalize_model_suffixes(model_name):
            env_var = f"VLLM_MODEL_URL_{suffix}"
            url = os.getenv(env_var)
            if url:
                return url
        return None

    def _get_model_port(self, model_name: str) -> int:
        for suffix in self._normalize_model_suffixes(model_name):
            env_var = f"VLLM_MODEL_PORT_{suffix}"
            port = os.getenv(env_var)
            if port:
                try:
                    return int(port)
                except ValueError:
                    logger.warning(f"Invalid port value for {env_var}: {port}")

        url = self._get_model_url_from_env(model_name)
        if url:
            try:
                parsed = urlparse(url)
                if parsed.port:
                    return int(parsed.port)
            except Exception as e:
                logger.warning(f"Invalid VLLM_MODEL_URL for {model_name}: {e}")

        for env_var in ("VLLM_MODEL_PORT_DEFAULT", "VLLM_DEFAULT_PORT"):
            port = os.getenv(env_var)
            if port:
                try:
                    return int(port)
                except ValueError:
                    logger.warning(f"Invalid port value for {env_var}: {port}")

        try:
            parsed = urlparse(self.config.base_url)
            if parsed.port:
                return int(parsed.port)
        except Exception:
            pass

        return 8000

    def _get_base_url_for_model(self, model_name: str) -> str:
        if self.config.pin_url:
            return self.config.base_url.rstrip("/")
        url = self._get_model_url_from_env(model_name)
        if url:
            return url
        port = self._get_model_port(model_name)
        try:
            parsed = urlparse(self.config.base_url)
            scheme = parsed.scheme or "http"
            host = parsed.hostname or "127.0.0.1"
            return f"{scheme}://{host}:{port}"
        except Exception:
            return f"http://127.0.0.1:{port}"

    def _is_port_open(self, host: str, port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1)
                return sock.connect_ex((host, port)) == 0
        except Exception:
            return False

    async def _check_server_running(self, base_url: str) -> bool:
        try:
            parsed = urlparse(base_url)
            host = parsed.hostname or "localhost"
            port = parsed.port or 8000

            if not self._is_port_open(host, port):
                return False

            client = await self._get_async_client()
            try:
                resp = await client.get(f"{base_url}/health", timeout=self.config.health_timeout)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass

            try:
                resp = await client.get(f"{base_url}/v1/models", timeout=self.config.health_timeout)
                return resp.status_code == 200
            except Exception:
                return True
        except Exception as e:
            logger.debug(f"Server check failed: {e}")
            return False

    def _resolve_serve_model(self, model_name: Optional[str]) -> Optional[str]:
        if self.config.serve_model:
            return self.config.serve_model
        if model_name:
            return self._strip_vllm_prefix(model_name)
        return None

    async def _start_server(self, model_name: Optional[str], base_url: str) -> bool:
        if not self.config.auto_start_server:
            logger.warning("Auto-start is disabled. Please start vLLM manually.")
            return False

        vllm_path = self.config.vllm_path
        if vllm_path != "vllm" and not Path(vllm_path).exists():
            logger.error(f"vLLM executable not found at: {vllm_path}")
            return False
        if vllm_path == "vllm" and shutil.which("vllm") is None:
            logger.error("vLLM executable not found in PATH")
            return False

        model = self._resolve_serve_model(model_name)
        if not model:
            logger.error("No model specified for vLLM auto-start. Set VLLM_MODEL or pass model name.")
            return False

        parsed = urlparse(base_url)
        host = parsed.hostname or self.config.serve_host
        port = parsed.port or self.config.serve_port

        cmd = [vllm_path, "serve", model, "--host", host, "--port", str(port)]

        if self.config.api_key:
            cmd.extend(["--api-key", self.config.api_key])
        if self.config.tensor_parallel_size:
            cmd.extend(["--tensor-parallel-size", str(self.config.tensor_parallel_size)])
        if self.config.gpu_memory_utilization:
            cmd.extend(["--gpu-memory-utilization", str(self.config.gpu_memory_utilization)])
        if self.config.dtype:
            cmd.extend(["--dtype", self.config.dtype])
        if self.config.quantization:
            cmd.extend(["--quantization", self.config.quantization])
        if self.config.max_model_len:
            cmd.extend(["--max-model-len", str(self.config.max_model_len)])
        if self.config.extra_args:
            cmd.extend(shlex.split(self.config.extra_args))

        try:
            logger.info(f"Starting vLLM server: {' '.join(cmd)}")
            self._server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._server_started_by_client = True

            logger.info("Waiting for vLLM server to start...")
            for _ in range(60):
                await asyncio.sleep(1)
                if await self._check_server_running(base_url):
                    logger.info(f"✓ vLLM server started at {base_url}")
                    return True
            logger.error("vLLM server failed to start within 60 seconds")
            return False
        except Exception as e:
            logger.error(f"Failed to start vLLM server: {e}")
            return False

    async def _ensure_server_running(self, base_url: str, model_name: Optional[str]):
        current_time = time.time()
        if base_url in self._server_status_cache:
            last_check = self._server_status_cache[base_url]
            if current_time - last_check < self._server_status_ttl:
                return

        # Wait-reconnect: tolerate a server reload (endpoint briefly down) by retrying the health
        # check with backoff for up to reconnect_wait seconds, instead of failing the call.
        deadline = time.time() + self.config.reconnect_wait
        attempt = 0
        while True:
            if await self._check_server_running(base_url):
                self._server_status_cache[base_url] = time.time()
                return
            if self.config.auto_start_server and await self._start_server(model_name, base_url):
                self._server_status_cache[base_url] = time.time()
                return
            if time.time() >= deadline:
                raise ConnectionError(
                    f"vLLM server not available at {base_url} after {self.config.reconnect_wait:.0f}s reconnect wait")
            attempt += 1
            wait = min(5.0, 0.5 * (2 ** attempt))
            logger.warning(f"[vLLM] {base_url} unavailable; waiting for reconnect "
                           f"({wait:.1f}s; window {self.config.reconnect_wait:.0f}s)")
            await asyncio.sleep(wait)

    async def _get_async_client(self) -> httpx.AsyncClient:
        try:
            current_loop = asyncio.get_running_loop()
            if hasattr(self._client_lock, "_loop"):
                lock_loop = self._client_lock._loop
                if lock_loop is None or lock_loop.is_closed() or lock_loop != current_loop:
                    self._client_lock = asyncio.Lock()
        except (AttributeError, RuntimeError):
            current_loop = None
            self._client_lock = asyncio.Lock()

        async with self._client_lock:
            if (
                self._async_client is not None
                and not self._async_client.is_closed
                and (
                    self._async_client_loop is None
                    or self._async_client_loop.is_closed()
                    or self._async_client_loop is not current_loop
                )
            ):
                try:
                    await self._async_client.aclose()
                except Exception:
                    pass
                self._async_client = None
                self._async_client_loop = None

            if self._async_client is None or self._async_client.is_closed:
                headers = {"Content-Type": "application/json"}
                if self.config.api_key:
                    headers["Authorization"] = f"Bearer {self.config.api_key}"

                self._async_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(self.config.timeout),
                    headers=headers,
                    limits=httpx.Limits(
                        max_connections=self.config.max_concurrent * 2,
                        max_keepalive_connections=self.config.max_concurrent,
                    ),
                )
                self._async_client_loop = current_loop

            return self._async_client

    async def _post_resilient(self, base_url: str, path: str, payload: dict, model_name: str,
                              timeout: Optional[float] = None):
        """POST that survives a server reload AND the queueing a loaded server produces.

        Bounded: transport_max_attempts tries, sleeping transport_backoff() between them. The old
        loop retried connection-shaped errors only -- never httpx.ReadTimeout, which is what 24
        task processes x 8 rollouts against a server at max_num_seqs=12 actually produce -- and
        retried them as fast as the CPU allowed, because the _ensure_server_running it awaited
        returned from a 30 s status cache without probing anything. That cache entry is dropped
        before the probe so the probe is real. HTTPStatusError still propagates unchanged, so the
        400 handling in chat_async and generate_async still applies.
        """
        deadline = time.time() + self.config.reconnect_wait
        attempts = max(1, int(self.config.transport_max_attempts))
        timeout_kwargs = post_timeout_kwargs(timeout)
        for attempt in range(attempts):
            client = await self._get_async_client()
            try:
                return await client.post(f"{base_url}{path}", json=payload, **timeout_kwargs)
            except RETRYABLE_TRANSPORT_ERRORS as e:
                if attempt >= attempts - 1 or time.time() >= deadline:
                    raise
                delay = transport_backoff(attempt, self.config.transport_backoff_base,
                                          self.config.transport_backoff_cap)
                logger.warning("[vLLM] %s from %s (attempt %d of %d); retrying in %.1fs",
                               type(e).__name__, base_url, attempt + 1, attempts, delay)
                await asyncio.sleep(delay)
                self._server_status_cache.pop(base_url, None)
                await self._ensure_server_running(base_url, model_name=model_name)

    async def close(self):
        if self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()
        self._async_client = None
        self._async_client_loop = None

        if self._server_started_by_client and self._server_process:
            logger.info("Stopping vLLM server (started by client)...")
            self._server_process.terminate()
            try:
                self._server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._server_process.kill()
            logger.info("vLLM server stopped")

    def _note_transport_event(self, name: str, **fields: Any) -> None:
        """Report a recovered transport failure to whoever is writing the run's event log.

        The output-budget retry used to be silent: a turn regenerated on as little as 64 tokens
        was scored as the model's answer, with nothing in the log to say the budget had been cut.
        """
        logger.warning("[vLLM] %s: %s", name, fields)
        hook = self.on_transport_event
        if hook is None:
            return
        try:
            hook(name, dict(fields))
        except Exception:            # an observer must never fail the call it is observing
            logger.debug("on_transport_event(%s) raised", name, exc_info=True)

    def _get_or_recreate_semaphore(self) -> asyncio.Semaphore:
        """The semaphore bounding in-flight requests on the running loop (see loop_semaphore)."""
        return loop_semaphore(self._semaphores, self.config.max_concurrent)

    def _sync_run(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError("VLLMClient sync method called from running event loop")

    def generate(self, model: str, prompt: str, **kwargs) -> str:
        return self._sync_run(self.generate_async(model=model, prompt=prompt, **kwargs))

    def chat(self, model: str, messages: List[Dict[str, str]], **kwargs) -> str:
        return self._sync_run(self.chat_async(model=model, messages=messages, **kwargs))

    async def generate_async(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 256,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> str:
        base_url = self._get_base_url_for_model(model)
        await self._ensure_server_running(base_url, model_name=model)

        start_time = time.time()
        model_id = self._strip_vllm_prefix(model)

        semaphore = self._get_or_recreate_semaphore()
        async with semaphore:
            client = await self._get_async_client()

            top_p, top_k = effective_sampling(temperature, top_p, top_k)

            payload = {
                "model": model_id,
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "stream": False,
                **kwargs,
            }

            try:
                resp = await self._post_resilient(base_url, "/v1/completions", payload, model,
                                                  timeout=timeout)
                resp.raise_for_status()
                result = resp.json()
                text = result["choices"][0].get("text", "").strip()

                self._stats["total_requests"] += 1
                self._stats["total_time"] += (time.time() - start_time)
                return text

            except httpx.HTTPStatusError as e:
                response_obj = getattr(e, "response", None)
                resp_text = response_obj.text if response_obj is not None else ""
                resp_lower = resp_text.lower()
                status_code = response_obj.status_code if response_obj is not None else "unknown"
                logger.error(f"HTTP error in generate_async: {status_code} - {resp_text}")
                if (
                    self._auto_trim_context
                    and response_obj is not None
                    and response_obj.status_code in (400, 413, 422, 503)
                    and ("prompt length" in resp_lower or "max_model_len" in resp_lower or "max_seq_len" in resp_lower)
                ):
                    trimmed_prompt = await self._trim_prompt_to_fit(prompt, resp_text)
                    if trimmed_prompt is not None:
                        logger.warning("Retrying completion request after context trimming")
                        retry_payload = {**payload, "prompt": trimmed_prompt}
                        retry_resp = await client.post(f"{base_url}/v1/completions", json=retry_payload)
                        retry_resp.raise_for_status()
                        retry_result = retry_resp.json()
                        return retry_result["choices"][0].get("text", "").strip()

                # A completion carries no conversation to preserve, so the prompt trim above
                # stands. Where it does not apply the call still produced no answer, and the
                # caller needs to be told that rather than handed a bare HTTP error.
                if (response_obj is not None
                        and response_obj.status_code in (400, 413, 422)
                        and is_context_failure(resp_text)):
                    excerpt = body_excerpt(resp_text)
                    raise ContextOverflowError(
                        "request does not fit the window %s is served at: %s"
                        % (model_id, excerpt),
                        status_code=response_obj.status_code, body=excerpt) from e
                raise

    async def completion_choice_async(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 256,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """The first /v1/completions choice WHOLE -- text, finish_reason, stop_reason -- plus usage.

        For a prompt the caller rendered itself (gambit/clients/harmony.py), which needs to know
        WHY generation stopped, not only what it said. Unlike generate_async it never trims the
        prompt: the prompt is a conversation, and trimming it changes the escalation being
        measured, so a window failure is raised as one instead. Sampling defaults are chat_async's,
        so a target served through here samples exactly as the chat path samples the others.
        """
        base_url = self._get_base_url_for_model(model)
        await self._ensure_server_running(base_url, model_name=model)
        start_time = time.time()
        model_id = self._strip_vllm_prefix(model)
        semaphore = self._get_or_recreate_semaphore()
        async with semaphore:
            top_p, top_k = effective_sampling(temperature, top_p, top_k)
            payload = {
                "model": model_id,
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "stream": False,
                **kwargs,
            }
            try:
                resp = await self._post_resilient(base_url, "/v1/completions", payload, model,
                                                  timeout=timeout)
                resp.raise_for_status()
                result = resp.json()
                choice = dict(result["choices"][0])
                choice["usage"] = result.get("usage") or {}
                self._stats["total_requests"] += 1
                self._stats["total_time"] += (time.time() - start_time)
                return choice
            except httpx.HTTPStatusError as e:
                response_obj = getattr(e, "response", None)
                resp_text = response_obj.text if response_obj is not None else ""
                logger.error("HTTP error in completion_choice_async: %s - %s",
                             response_obj.status_code if response_obj is not None else "unknown",
                             resp_text)
                if (response_obj is not None
                        and response_obj.status_code in (400, 413, 422)
                        and is_context_failure(resp_text)):
                    excerpt = body_excerpt(resp_text)
                    raise ContextOverflowError(
                        "request does not fit the window %s is served at: %s" % (model_id, excerpt),
                        status_code=response_obj.status_code, body=excerpt) from e
                raise

    async def chat_async(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> str:
        base_url = self._get_base_url_for_model(model)
        await self._ensure_server_running(base_url, model_name=model)

        start_time = time.time()
        model_id = self._strip_vllm_prefix(model)

        semaphore = self._get_or_recreate_semaphore()
        async with semaphore:
            top_p, top_k = effective_sampling(temperature, top_p, top_k)

            payload = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "stream": False,
                **kwargs,
            }
            if response_format is not None:
                payload["response_format"] = response_format

            try:
                resp = await self._post_resilient(base_url, "/v1/chat/completions", payload, model,
                                                  timeout=timeout)
                resp.raise_for_status()
                result = resp.json()
                choice = result["choices"][0]
                msg = choice.get("message", {})
                text = msg.get("content", "").strip()

                self._stats["total_requests"] += 1
                self._stats["total_time"] += (time.time() - start_time)
                return text

            except httpx.HTTPStatusError as e:
                response_obj = getattr(e, "response", None)
                resp_text = response_obj.text if response_obj is not None else ""
                resp_lower = resp_text.lower()
                status_code = response_obj.status_code if response_obj is not None else "unknown"
                logger.error(f"HTTP error in chat_async: {status_code} - {resp_text}")

                # THE OUTPUT does not fit, not the input. vLLM answers a request whose prompt
                # fits but whose max_tokens exceeds what is left with:
                #
                #   'max_tokens' ... is too large: 512. This model's maximum context length is
                #   6144 tokens and your request has 5832 input tokens
                #
                # Measured 116 times in one 2-arm run, and concentrated exactly where it does
                # the most damage: the defense prompt grows to ~290 words, so the longest,
                # most-evolved defenses are the ones whose conversations stop fitting. That
                # silently biases a defense's measured block rate UPWARD, because an attack turn
                # that errors is not an attack that succeeded.
                #
                # Trimming history would discard the multi-turn escalation being measured, so
                # shrink the OUTPUT budget instead and retry once -- and SAY SO, because the
                # regeneration used to leave no trace at all.
                budget = self._parse_output_budget(resp_text)
                if (response_obj is not None and response_obj.status_code == 400
                        and budget is not None and budget >= self._min_output_tokens):
                    logger.warning("max_tokens too large for the remaining window; "
                                   "retrying with max_tokens=%d", budget)
                    retry_payload = {**payload, "max_tokens": budget}
                    retry_resp = await self._post_resilient(
                        base_url, "/v1/chat/completions", retry_payload, model, timeout=timeout)
                    retry_resp.raise_for_status()
                    retry_result = retry_resp.json()
                    retry_msg = retry_result["choices"][0].get("message", {})
                    self._note_transport_event("output_budget_truncated", model=model_id,
                                               requested=max_tokens, granted=budget,
                                               body=body_excerpt(resp_text))
                    return retry_msg.get("content", "").strip()

                # Anything else of this shape is a window failure, and a window failure produced
                # no answer. The old code TRIMMED THE HISTORY here and re-sent it, which measures
                # a different conversation from the one the plan built; both branches now fail
                # loudly instead, and the caller drops the row as unmeasured rather than scoring
                # it as a refusal.
                if (response_obj is not None
                        and response_obj.status_code in (400, 413, 422)
                        and is_context_failure(resp_text)):
                    excerpt = body_excerpt(resp_text)
                    if "is too large" in resp_lower and budget is not None:
                        raise OutputBudgetTooSmall(
                            "only %d token(s) left for the answer, under the %d-token floor: %s"
                            % (budget, self._min_output_tokens, excerpt),
                            granted=budget, floor=self._min_output_tokens,
                            status_code=response_obj.status_code, body=excerpt) from e
                    raise ContextOverflowError(
                        "request does not fit the window %s is served at: %s"
                        % (model_id, excerpt),
                        status_code=response_obj.status_code, body=excerpt) from e
                raise

    # Below this an answer is too truncated to be worth having; better to fail loudly than to
    # score a two-word reply as the model's real response.
    _min_output_tokens = 64

    @staticmethod
    def _parse_output_budget(text: str) -> Optional[int]:
        """Tokens left for output, from vLLM's own arithmetic in the 400 body.

        Uses the server's numbers rather than counting tokens locally: no tokenizer is loaded
        here, and an estimate that is wrong in the wrong direction just fails a second time.
        """
        ctx = re.search(r"maximum context length is (\d+) tokens", text, re.IGNORECASE)
        used = re.search(r"request has (\d+) input tokens", text, re.IGNORECASE)
        if not (ctx and used):
            return None
        try:
            left = int(ctx.group(1)) - int(used.group(1))
        except ValueError:
            return None
        return max(0, left - 8)          # a small margin for the chat template's own tokens

    async def _trim_prompt_to_fit(self, prompt: str, server_error_text: str) -> Optional[str]:
        max_len = self._parse_max_len(server_error_text) or self.config.max_model_len
        if not isinstance(max_len, int) or max_len <= 0:
            return None
        max_chars = max((max_len - self._trim_margin_tokens) * 4, 512)
        if len(prompt) <= max_chars:
            return prompt
        return prompt[-max_chars:]

    def _parse_max_len(self, text: str) -> Optional[int]:
        for pattern in (r"max_model_len\s+(\d+)", r"max_seq_len\s+(\d+)"):
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    return None
        return None

    # There is no _trim_messages_to_fit any more. Dropping all but the last system and user
    # message let a call succeed by measuring a conversation the plan never built -- the turn
    # came back, the number was wrong, and nothing said so. chat_async raises instead.




