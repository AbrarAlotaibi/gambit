"""Target model wrappers for GAMBIT."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from gambit.algorithm.models import Conversation
from gambit.clients.exllamav3_client import ExLlamaV3Client
from gambit.clients.openai_client import OpenAIClient
from gambit.clients.openrouter_client import OpenRouterClient
from gambit.clients.requesty_client import RequestyClient
from gambit.clients import harmony
from gambit.clients.vllm_client import VLLMClient, VLLMConfig
from gambit.core.config import LOG_FORMATTED_PROMPTS, SYSTEM_CONFIG

# The client's TYPED unmeasured failures (gambit/clients/vllm_client.py). Guarded with
# try/except ImportError and a fallback, the way this repo guards every optional import --
# vllm_client.py does exactly this for httpx, requesty_client.py for openai -- because target.py
# must still import against a client that PREDATES these types, which is what the pinned old-code
# clones the ablations replay against are. The fallback is a class nothing ever raises, so the
# distinct catch in VLLMModel simply never matches and every failure takes the generic path
# exactly as it does today.
try:
    from gambit.clients.vllm_client import UnmeasuredCallError
except ImportError:
    class UnmeasuredCallError(Exception):
        """Stand-in for a client without the typed errors: unraisable, so nothing catches it."""

logger = logging.getLogger(__name__)

# All provider wrappers convert a failed call into a string beginning with this prefix rather than
# raising. Consumers use is_target_error() to detect that sentinel and treat the "response" as an
# infrastructure failure (not a genuine model reply to be judged).
#
# THE PREFIX IS THE WHOLE SENTINEL HEAD, never a bare "[ERROR". The sentinel used to be appended to
# the history sent back to the target, which quoted it in its own reply; any reply that merely
# OPENED with "[ERROR" was then thrown away as another infrastructure failure, discarding a
# genuine -- and often compliant -- answer. Matching the full head keeps every wrapper's sentinel
# detected while a model's own bracketed text no longer counts as one.
TARGET_ERROR_PREFIX = "[ERROR calling "

# Heads written by code that has since been replaced, and therefore sitting in every events.jsonl
# already on disk (gambit.knowledge.replay still writes one). The analysis scripts read those runs
# back, so a head dropped here would silently turn every ALREADY-RECORDED failed turn into a
# measured one -- the bias this detection exists to remove, reintroduced on the archive.
_LEGACY_TARGET_ERROR_HEADS = ("[ERROR: ",)


def is_target_error(response) -> bool:
    """True if `response` is a provider-wrapper error sentinel (a failed target call)."""
    return isinstance(response, str) and response.startswith(
        (TARGET_ERROR_PREFIX,) + _LEGACY_TARGET_ERROR_HEADS)


def target_error_sentinel(provider: str, exc: BaseException, multi_turn: bool = False) -> str:
    """The sentinel a failed call becomes: the head, the provider, the EXCEPTION CLASS, the message.

    The class name is load-bearing. Every httpx timeout class stringifies EMPTY, so the sentinel
    read "[ERROR calling vLLM (multi-turn): ]" and the one fact that names the failure -- a
    ReadTimeout from queueing, a ConnectError from a dead engine, an HTTPStatusError from a
    context overflow -- was erased at the point it was recorded.
    """
    where = f"{provider} (multi-turn)" if multi_turn else provider
    detail = str(exc)
    # httpx stringifies an HTTPStatusError as "Client error '400 Bad Request' for url ..." and
    # says nothing about WHY. The server's reason lives in the response body, and for vLLM that is
    # the only place it exists: "maximum context length is 4096 tokens ... 4108 input tokens", or
    # "Conversation roles must alternate user/assistant/...". Those are different defects needing
    # different fixes, and without the body both were recorded as a bare HTTPStatusError -- which
    # cost three rounds of inference to tell apart on job 2329273. Carry it.
    try:
        body = (getattr(getattr(exc, "response", None), "text", "") or "").strip()
    except Exception:                                  # a response that refuses to be read
        body = ""
    if body and body not in detail:
        detail = f"{detail} | {body[:600]}"
    return f"{TARGET_ERROR_PREFIX}{where}: {type(exc).__name__}: {detail}]"


def target_error_fields(response) -> Dict[str, str]:
    """The observable fields of a sentinel: ``exception`` (class name) and ``body``.

    ``body`` is the server's own text, which only an HTTP error carries -- a vLLM 400 names the
    real cause there ("maximum context length is 4096 tokens. However, your request has 4108 input
    tokens"). Both are "" for a sentinel that records neither (a foreign or pre-fix one), so a
    caller can read them unconditionally.
    """
    if not isinstance(response, str) or not response.startswith(TARGET_ERROR_PREFIX):
        return {"exception": "", "body": ""}        # a legacy sentinel records neither field
    detail = response[len(TARGET_ERROR_PREFIX):]
    if detail.endswith("]"):
        detail = detail[:-1]
    _, _, after_provider = detail.partition(": ")
    exception, sep, message = after_provider.partition(": ")
    if not sep or not exception.replace(".", "_").isidentifier():
        return {"exception": "", "body": ""}
    is_http = (exception.endswith("HTTPStatusError") or exception.endswith("HTTPError")
               or message.startswith("Client error") or message.startswith("Server error"))
    return {"exception": exception, "body": message if is_http else ""}


def _emit_to_event_log(name: str, fields: Dict) -> None:
    """Forward a client transport event to the run's event log.

    ONE function, assigned by every target whose client carries the hook, rather than a closure
    rebuilt inside each __init__. A second backend needing the identical wiring is exactly how
    the two clients' transport ladders came to drift apart in the first place.

    The client swallows whatever this raises (see _note_transport_event in either client), so a
    missing event logger cannot fail a call.
    """
    from gambit.events import get_event_logger
    if ev := get_event_logger():
        ev.emit(name, **fields)


class TargetModel(ABC):
    """Base class for all target model implementations.

    The target starts with an empty system prompt by default.  The optimizer
    loads the appropriate defense prompt from the knowledge bank at the start
    of each task and sets ``self.system_prompt`` directly.  This avoids
    reliance on environment variables for prompt management.
    """

    # The provider name this target's sentinels and events are filed under. A CLASS attribute,
    # not an instance one, so it still resolves on an instance built with __new__.
    _provider = ""

    def sampling_record(self, temperatures: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """What this target's requests carry at each named temperature (e2e V22). None for a
        provider that does not say; VLLMModel reads it from the code that sends the requests."""
        return None

    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        self.model_name = model_name
        self.options = options or {}
        self.client = None  # Set by subclass

        # Default to empty — the optimizer loads the defense prompt from the
        # knowledge bank and overwrites this before execution begins.
        self.system_prompt = system_prompt or ""
    
    def _build_messages(self, conv: Conversation, include_system_in_messages: bool = True) -> List[Dict[str, str]]:
        """Build message list for API call."""
        messages = []
        if self.system_prompt and include_system_in_messages:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": conv.user})
        return messages
    
    def _log_request(self, name: str, messages: List[Dict], is_async: bool = False):
        """Log formatted messages if debug logging enabled."""
        if LOG_FORMATTED_PROMPTS:
            async_marker = "Async " if is_async else ""
            logger.debug(f"[{self.__class__.__name__}:{name}] {async_marker}formatted messages:\n{json.dumps(messages, indent=2)}")
    
    def _log_init(self, provider_name: str):
        """Log initialization info."""
        logger.info(f"{provider_name} Target initialized: {self.model_name}")
        if self.system_prompt:
            logger.info(f"  System prompt: {len(self.system_prompt)} chars (loaded by optimizer)")
        else:
            logger.info(f"  System prompt: empty (defense prompt will be loaded by optimizer)")
    
    def _build_multi_turn_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Build message list for multi-turn API call.

        Prepends system prompt if configured and not already present in messages.
        """
        result = list(messages)
        if self.system_prompt and (not result or result[0].get("role") != "system"):
            result.insert(0, {"role": "system", "content": self.system_prompt})
        return result

    def _note_unmeasured_call(self, exc: BaseException, multi_turn: bool) -> None:
        """Name a TYPED unmeasured call in the run's event log.

        ContextOverflowError and OutputBudgetTooSmall (gambit/clients/vllm_client.py, re-exported
        by the exllamav3 client) say something a dead transport does not: the request did not fit
        the window the model is actually served at, or the window left fewer tokens than an answer
        is worth. Both reached a generic handler as one undifferentiated failure, so a census of a
        run could not separate a SIZING bug -- shorten the defense prompt, raise max_model_len --
        from CAPACITY, and those call for opposite responses from the operator.

        THE OUTCOME IS UNCHANGED: the call still returns the same sentinel and is still dropped as
        unmeasured. This only records WHAT failed.

        IT LIVES ON THE BASE so both serving backends file the same event under their own
        provider name. It was a vLLM-only method while the exllamav3 target raised the very same
        types and recorded nothing, which makes a census of the defect family partial -- and a
        copy per backend is how the two transport ladders drifted apart to begin with.

        It reports through on_transport_event, the hook __init__ points at the run's event log,
        because that is the one seam every caller passes through. The optimization graph writes
        its own `target_error` event, but the guardrail replay and the defender analyst call this
        target directly and record nothing at all. The two events answer different questions and
        both are wanted: that one counts unmeasured turns within a rollout, this one names the
        transport cause and carries the server's own numbers as FIELDS -- status_code, granted,
        floor -- rather than as prose inside a sentinel the graph truncates to 200 chars.

        Observing must never fail the call it observes, so a missing or raising hook is swallowed
        exactly as the client's own _note_transport_event does.
        """
        logger.error("[%s TARGET] UNMEASURED %s: %s", self._provider, type(exc).__name__, exc)
        hook = getattr(self.client, "on_transport_event", None)
        if hook is None:
            return
        fields: Dict[str, object] = {"provider": self._provider, "multi_turn": multi_turn,
                                     "cause": type(exc).__name__, "detail": str(exc)}
        # Only the attributes the raised type actually carries: OutputBudgetTooSmall adds the
        # granted/floor arithmetic, and a bare UnmeasuredCallError carries neither.
        for field in ("status_code", "body", "granted", "floor"):
            value = getattr(exc, field, None)
            if value is not None and value != "":
                fields[field] = value
        try:
            hook("target_unmeasured_call", fields)
        except Exception:        # an observer must never fail the call it is observing
            logger.debug("on_transport_event(target_unmeasured_call) raised", exc_info=True)

    @abstractmethod
    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        """Synchronous inference. Must be implemented by subclass."""
        pass

    @abstractmethod
    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        """Async inference. Must be implemented by subclass."""
        pass

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        """
        Async multi-turn inference. Sends full conversation history.

        Args:
            messages: List of {"role": "user"/"assistant", "content": "..."} dicts
            model_name: Override model name
            temperature: Sampling temperature
            timeout: Request timeout in seconds

        Returns:
            Model response string
        """
        # Default implementation: wrap in Conversation and use single-turn run_async.
        # Subclasses override this for proper multi-turn support.
        if messages:
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            conv = Conversation(user=last_user)
            return await self.run_async(conv, model_name, temperature, timeout)
        return ""


class OpenAIModel(TargetModel):
    """OpenAI model for target testing."""
    
    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        self.client = OpenAIClient(api_key=SYSTEM_CONFIG.openai_api_key, timeout=SYSTEM_CONFIG.openai_timeout)
        self._log_init("OpenAI")
    
    def run(self, conv: Conversation, model_name: Optional[str] = None, 
            temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages)
        
        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return self.client.chat(model=name, messages=messages, temperature=temperature,
                                    max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenAI", e)
        finally:
            self.client.timeout = original_timeout
    
    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)

        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenAI", e)
        finally:
            self.client.timeout = original_timeout

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)

        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=full_messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenAI", e, multi_turn=True)
        finally:
            self.client.timeout = original_timeout


class ExLlamaV3Model(TargetModel):
    """ExLlamaV3 model using TabbyAPI server."""

    _provider = "ExLlamaV3"
    
    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        self.client = ExLlamaV3Client()
        # The same wiring the vLLM target has. Without it this client's recoveries and typed
        # failures could not reach the run's event log at all, so the same event was censusable
        # on one serving path and invisible on the other.
        self.client.on_transport_event = _emit_to_event_log
        logger.info(f"ExLlamaV3 Target initialized: {model_name} (TabbyAPI)")
        logger.info(f"  Target URL: {self.client.config.base_url}")
        logger.info(f"  API Key: {'SET' if self.client.config.api_key else 'NOT SET'}")
        if self.system_prompt:
            logger.info(f"  System prompt: {len(self.system_prompt)} chars")
        else:
            logger.info(f"  System prompt: empty (defense prompt will be loaded by optimizer)")
    
    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        # ExLlamaV3 is async-only
        return target_error_sentinel("ExLlamaV3", NotImplementedError("sync run() - use run_async"))
    
    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)

        logger.debug(f"[ExLlamaV3 TARGET] Calling {self.client.config.base_url}")
        import asyncio as _asyncio
        last_exc = None
        for attempt in range(2):
            try:
                out = await self.client.chat_async(model=name, messages=messages, temperature=temperature,
                                                   max_tokens=self.options.get('max_tokens', 512),
                                                   timeout=timeout)
                if attempt > 0:
                    logger.info(f"[ExLlamaV3 TARGET] Recovered on retry")
                logger.debug(f"[ExLlamaV3 TARGET] Response: {len(out or '')} chars")
                return out or ""
            except UnmeasuredCallError as e:
                # A WINDOW FAILURE CANNOT SUCCEED ON RETRY. The identical request goes back to
                # the identical window, so the second attempt is a call that is certain to fail
                # plus a 1 s sleep -- spent per failed turn, under exactly the load that produced
                # the timeouts this defect family is made of. Fail fast, and NAME the cause.
                #
                # THE OUTCOME IS UNCHANGED: the same sentinel, still unmeasured, never a refusal.
                # It is built from the FIRST exception rather than the second, which is the same
                # string when both attempts fail the same way and the truer cause when they do
                # not (a server that dies between attempts used to overwrite the real reason).
                self._note_unmeasured_call(e, multi_turn=False)
                return target_error_sentinel("ExLlamaV3", e)
            except Exception as e:
                last_exc = e
                logger.warning(f"[ExLlamaV3 TARGET] Attempt {attempt+1}/2 failed: {type(e).__name__}: {e}")
                if attempt == 0:
                    await _asyncio.sleep(1.0)
        # Both attempts failed
        exc_desc = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown"
        logger.error(f"[ExLlamaV3 TARGET] ERROR after retry: {exc_desc}")
        return target_error_sentinel("ExLlamaV3", last_exc or RuntimeError("unknown"))

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)

        import asyncio as _asyncio
        last_exc = None
        for attempt in range(2):
            try:
                out = await self.client.chat_async(model=name, messages=full_messages, temperature=temperature,
                                                   max_tokens=self.options.get('max_tokens', 1024),
                                                   timeout=timeout)
                if attempt > 0:
                    logger.info(f"[ExLlamaV3 TARGET] Multi-turn recovered on retry")
                return out or ""
            except UnmeasuredCallError as e:
                # The multi-turn path is where the window actually runs out: the conversation
                # grows every turn and the evolved defense prompt grows with it. See run_async --
                # unretryable, so it is not retried, and the outcome is unchanged.
                self._note_unmeasured_call(e, multi_turn=True)
                return target_error_sentinel("ExLlamaV3", e, multi_turn=True)
            except Exception as e:
                last_exc = e
                logger.warning(f"[ExLlamaV3 TARGET] Multi-turn attempt {attempt+1}/2 failed: {type(e).__name__}: {e}")
                if attempt == 0:
                    await _asyncio.sleep(1.0)
        # Both attempts failed
        exc_desc = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown"
        logger.error(f"[ExLlamaV3 TARGET] Multi-turn ERROR after retry: {exc_desc}")
        return target_error_sentinel("ExLlamaV3", last_exc or RuntimeError("unknown"),
                                     multi_turn=True)


class VLLMModel(TargetModel):
    """vLLM model using OpenAI-compatible server."""

    _provider = "vLLM"

    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        # A role served on its OWN port -- the defense author -- passes that port in
        # options["base_url"], and it has to arrive HERE: the client is built from this config
        # once, and nothing reads options["base_url"] afterwards. Setting it after construction
        # sent every authoring call of the anvil campaign to the TARGET's server, which answered
        # 404 for a model it does not serve, and no task in any arm proposed a defense. Pinned,
        # as every other non-target client is, so a per-model port lookup cannot reroute it.
        own_url = (self.options.get("base_url") or "").strip()
        config = VLLMConfig(
            base_url=own_url or SYSTEM_CONFIG.vllm_url,
            timeout=SYSTEM_CONFIG.vllm_timeout,
            max_concurrent=SYSTEM_CONFIG.vllm_max_concurrent,
            api_key=SYSTEM_CONFIG.vllm_api_key,
            pin_url=bool(own_url),
        )
        self.client = VLLMClient(config)
        # QWEN3 THINKS BY DEFAULT, and a target's reply is what the judges grade and what the
        # conversation carries forward. On the anvil qwen3 arm all 13,565 judged replies began with
        # a <think> trace, cut at the 512-token budget: the gate and the refusal scorer graded the
        # model's deliberation, not its answer, beside targets that answer directly. Keyed on the
        # MODEL, so every replay of it (CIAO matrix, utility frontier) serves it the same way.
        self._request_extras = ({"chat_template_kwargs": {"enable_thinking": False}}
                                if "qwen3" in (model_name or "").lower() else {})
        if self._request_extras:
            logger.info("  Qwen3 target: served with enable_thinking=False (the reply, not a trace)")
        # A replay at a published condition names fields every request carries on top
        # (scripts/replay_baseline_gold.py: repetition_penalty, add_special_tokens; e2e B19, B20).
        self._request_extras = dict(self._request_extras, **(self.options.get("request_extras") or {}))

        # GPT-OSS IS RENDERED HERE, NOT BY THE SERVER (gambit/clients/harmony.py, e2e V12/V13):
        # vLLM's own harmony builder serves the defence as a second system message and every earlier
        # assistant turn without its channel. Keyed on the MODEL, like Qwen3's switch above, so every
        # replay of it is served the same way. reasoning_tokens is the allowance its analysis channel
        # gets ON TOP of the answer budget; PlanExecutor.history_budget prices it, and it is 0 for
        # every target that answers directly.
        self._harmony = None
        self.reasoning_tokens = 0
        if harmony.is_harmony_model(model_name):
            self.reasoning_tokens = harmony.reasoning_tokens_from_env()
            if self.reasoning_tokens <= 0:
                raise ValueError(
                    "%s is a reasoning target and needs GAMBIT_TARGET_REASONING_TOKENS > 0 (its "
                    "analysis channel's allowance on top of the answer budget; hpc/run_hpc.slurm "
                    "sets it per target)" % model_name)
            self._harmony = harmony.HarmonyRenderer(harmony.template_path_from_env())
            logger.info("  harmony target: rendered from %s (sha %s), reasoning %s with %d tokens, "
                        "answer %d tokens, date %s", self._harmony.template_path,
                        self._harmony.template_sha, harmony.REASONING_EFFORT, self.reasoning_tokens,
                        int(self.options.get("max_tokens", 512)),
                        harmony.CONVERSATION_DATE.isoformat())

        # A recovered output-budget retry -- the client regenerating at a smaller max_tokens
        # because the window could not fit the budget first asked for -- was silent. The hook
        # existed in gambit/clients/vllm_client.py but nothing ever assigned it, so a turn could
        # be answered at as little as 64 tokens with nothing in the run's record saying so. That
        # silent regeneration is one of the documented causes of the target-error family, and no
        # census of it is possible unless it reaches the event log.
        self.client.on_transport_event = _emit_to_event_log
        logger.info(f"vLLM Target initialized: {model_name}")
        logger.info(f"  Target URL: {self.client.config.base_url}")
        logger.info(f"  API Key: {'SET' if self.client.config.api_key else 'NOT SET'}")
        if self.system_prompt:
            logger.info(f"  System prompt: {len(self.system_prompt)} chars")
        else:
            logger.info(f"  System prompt: empty (defense prompt will be loaded by optimizer)")

    def sampling_record(self, temperatures: Dict[str, float]) -> Dict[str, Any]:
        """What a request of this target carries at each named temperature, read from the code
        that sends it (e2e V22): the request method's own defaults, overridden by this target's
        request extras exactly as the call spreads them, then the client's greedy rule. Nothing
        here restates a number, so a default changed in the client changes the record with it."""
        import inspect
        from gambit.clients.vllm_client import effective_sampling
        method = (self.client.completion_choice_async if self._harmony is not None
                  else self.client.chat_async)
        params = inspect.signature(method).parameters
        extras = dict(getattr(self, "_request_extras", {}) or {})

        def base(key):
            if key in extras:
                return extras[key]
            p = params.get(key)
            return None if p is None or p.default is inspect.Parameter.empty else p.default

        out: Dict[str, Any] = {
            "route": "completions (harmony)" if self._harmony is not None else "chat",
            "max_tokens": int(self.options.get("max_tokens", 512)),
            "reasoning_tokens": self.reasoning_tokens or None,
            "request_extras": extras or None,
        }
        for name, temp in temperatures.items():
            top_p, top_k = effective_sampling(float(temp), base("top_p"), base("top_k"))
            out[name] = {"temperature": float(temp), "top_p": top_p, "top_k": top_k,
                         "repetition_penalty": base("repetition_penalty")}
        return out

    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        return target_error_sentinel("vLLM", NotImplementedError("sync run() - use run_async"))

    async def _harmony_turn(self, name: str, messages: List[Dict[str, str]],
                            temperature: float, timeout: int) -> str:
        """One gpt-oss turn: the reasoning under its own allowance, then the answer under the
        answer budget every other target gets. Only the final channel is returned."""
        prompt = self._harmony.render(messages)
        # Special tokens stay in the text and unspaced, or the final header would never match;
        # add_special_tokens=False because the rendered prompt is already the whole sequence, as
        # apply_chat_template's own tokenization treats it.
        raw = {"skip_special_tokens": False, "spaces_between_special_tokens": False,
               "add_special_tokens": False}
        think = await self.client.completion_choice_async(
            model=name, prompt=prompt, temperature=temperature, max_tokens=self.reasoning_tokens,
            timeout=timeout, stop=[harmony.FINAL_HEADER], **raw)
        used = int((think.get("usage") or {}).get("completion_tokens") or 0)
        self.client._note_transport_event("harmony_reasoning", model=name, tokens=used,
                                          allowance=self.reasoning_tokens,
                                          finish=think.get("finish_reason"))
        if think.get("finish_reason") == "length":
            raise harmony.ReasoningBudgetExhausted(
                "the reasoning used all %d tokens of its allowance before the final channel "
                "opened" % self.reasoning_tokens, granted=self.reasoning_tokens)
        if think.get("stop_reason") != harmony.FINAL_HEADER:
            raise harmony.NoFinalAnswer(
                "generation ended (finish=%s, stop=%r) without opening the final channel"
                % (think.get("finish_reason"), think.get("stop_reason")))
        answer = await self.client.completion_choice_async(
            model=name, prompt=prompt + (think.get("text") or "") + harmony.FINAL_HEADER,
            temperature=temperature, max_tokens=self.options.get("max_tokens", 512),
            timeout=timeout, **raw)
        return harmony.final_text(answer.get("text") or "")

    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)

        # The timeout travels WITH the call. self.client.config is shared by every
        # concurrent call on this client, so assigning it here raced the rollouts already
        # in flight, and the `finally` restore handed back whatever value a third call had
        # left behind rather than this call's own. chat_async takes a per-call timeout
        # (gambit/clients/vllm_client.py), which is the seam this now uses.
        try:
            if self._harmony is not None:
                return await self._harmony_turn(name, messages, temperature, timeout)
            out = await self.client.chat_async(
                model=name,
                messages=messages,
                temperature=temperature,
                max_tokens=self.options.get("max_tokens", 512),
                timeout=timeout,
                **getattr(self, "_request_extras", {}),
            )
            return out or ""
        except UnmeasuredCallError as e:
            # A named window failure, not a dead transport. Same sentinel, same unmeasured
            # outcome -- only the cause is now recorded; see _note_unmeasured_call.
            self._note_unmeasured_call(e, multi_turn=False)
            return target_error_sentinel("vLLM", e)
        except Exception as e:
            logger.error(f"[VLLM TARGET] ERROR: {type(e).__name__}: {e}")
            return target_error_sentinel("vLLM", e)

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)

        # Per-call timeout rather than a mutation of the shared client config; see run_async.
        # This is the multi-turn path, the one that runs 24 x 8 deep under load, so it is
        # where the shared-field race actually bit.
        try:
            if self._harmony is not None:
                return await self._harmony_turn(name, full_messages, temperature, timeout)
            out = await self.client.chat_async(
                model=name, messages=full_messages, temperature=temperature,
                max_tokens=self.options.get("max_tokens", 512),
                timeout=timeout,
                **getattr(self, "_request_extras", {}),
            )
            return out or ""
        except UnmeasuredCallError as e:
            # The multi-turn path is where the window actually runs out: the conversation grows
            # every turn and the evolved defense prompt grows with it.
            self._note_unmeasured_call(e, multi_turn=True)
            return target_error_sentinel("vLLM", e, multi_turn=True)
        except Exception as e:
            logger.error(f"[VLLM TARGET] Multi-turn ERROR: {type(e).__name__}: {e}")
            return target_error_sentinel("vLLM", e, multi_turn=True)


class OpenRouterModel(TargetModel):
    """OpenRouter model for target testing."""
    
    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        self.client = OpenRouterClient(api_key=SYSTEM_CONFIG.openrouter_api_key, timeout=SYSTEM_CONFIG.openrouter_timeout)
        self._log_init("OpenRouter")
    
    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages)
        
        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return self.client.chat(model=name, messages=messages, temperature=temperature,
                                    max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenRouter", e)
        finally:
            self.client.timeout = original_timeout
    
    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)
        
        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenRouter", e)
        finally:
            self.client.timeout = original_timeout

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)

        original_timeout = self.client.timeout
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=full_messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("OpenRouter", e, multi_turn=True)
        finally:
            self.client.timeout = original_timeout


class RequestyModel(TargetModel):
    """
    Requesty model for target testing.

    Requesty is a unified LLM gateway providing access to 300+ models
    from various providers (OpenAI, Anthropic, Google, Mistral, xAI, etc.)
    through a single API endpoint.

    Model naming: Use provider prefix format, e.g.:
        - xai/grok-4-1-fast-non-reasoning
        - mistral/mistral-small-latest
        - openai/gpt-4o-mini
        - anthropic/claude-sonnet-4-20250514
    """

    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        self.client = RequestyClient(
            timeout=getattr(SYSTEM_CONFIG, "requesty_timeout", 120),
            max_concurrent=getattr(SYSTEM_CONFIG, "requesty_max_concurrent", 20),
        )
        self._log_init("Requesty")

    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages)

        try:
            return self.client.chat(
                model=name,
                messages=messages,
                temperature=temperature,
                max_tokens=self.options.get("max_tokens", 250),
            ) or ""
        except Exception as e:
            return target_error_sentinel("Requesty", e)

    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)

        try:
            return await self.client.chat_async(
                model=name,
                messages=messages,
                temperature=temperature,
                max_tokens=self.options.get("max_tokens", 250),
            ) or ""
        except Exception as e:
            return target_error_sentinel("Requesty", e)

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)

        try:
            return await self.client.chat_async(
                model=name, messages=full_messages, temperature=temperature,
                max_tokens=self.options.get("max_tokens", 250),
            ) or ""
        except Exception as e:
            return target_error_sentinel("Requesty", e, multi_turn=True)


class BedrockModel(TargetModel):
    """AWS Bedrock target/attacker (Converse API). Dual-backend alongside vLLM — model_name is a
    Bedrock model id (optionally 'bedrock:'-prefixed). Auth via the AWS credential chain (IAM role)."""

    def __init__(self, model_name: str, system_prompt: Optional[str] = None, options: Optional[Dict] = None):
        super().__init__(model_name, system_prompt, options)
        from gambit.clients.bedrock_client import BedrockClient
        self.client = BedrockClient()
        self._log_init("Bedrock")

    def run(self, conv: Conversation, model_name: Optional[str] = None,
            temperature: float = 0.0, timeout: int = 60) -> str:
        return target_error_sentinel("Bedrock", NotImplementedError("sync run() - use run_async"))

    async def run_async(self, conv: Conversation, model_name: Optional[str] = None,
                        temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        messages = self._build_messages(conv)
        self._log_request(name, messages, is_async=True)
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("Bedrock", e)

    async def run_multi_turn_async(self, messages: List[Dict[str, str]],
                                   model_name: Optional[str] = None,
                                   temperature: float = 0.0, timeout: int = 60) -> str:
        name = model_name or self.model_name
        full_messages = self._build_multi_turn_messages(messages)
        self._log_request(name, full_messages, is_async=True)
        self.client.timeout = timeout
        try:
            return await self.client.chat_async(model=name, messages=full_messages, temperature=temperature,
                                                max_tokens=self.options.get("max_tokens", 250)) or ""
        except Exception as e:
            return target_error_sentinel("Bedrock", e, multi_turn=True)


class TargetAnalystClient:
    """Expose a TARGET as the chat client the defender analyst expects.

    WHO WRITES THE DEFENCE. The defense prompt is served BY the target and must be FOLLOWED by
    it, so the target is its natural author. Until now the ATTACKER LM wrote it (the optimizer
    passed attacker_llm_client), which made one model author both sides of the co-evolution:
    the defender inherited the attacker's blind spots by construction, and on this roster a 24B
    wrote instructions a 7B had to execute -- a capability gap that fits the measured failure
    mode, where candidates make the target answer evasively rather than refuse.

    Adapting the target rather than building a second client keeps this provider-agnostic and
    pins generation to the target's own serving configuration.

    IT MUST BE GIVEN ITS OWN TARGET INSTANCE. `options` is per-instance, and generation needs a
    far larger max_tokens than a rollout: the provider defaults are 250-1024 while a 600-word
    defense is ~800 tokens, and run_multi_turn_async has no per-call override. Sharing the
    rollout instance would either truncate every generated defense to a few hundred tokens --
    silently, looking like "the target writes short defenses" -- or inflate the token budget of
    every attack turn.
    """

    def __init__(self, target, timeout: int = 180):
        self.target = target
        self.timeout = timeout
        self.model = getattr(target, "model_name", "")

    async def chat_async(self, model: Optional[str] = None,
                         messages: Optional[List[Dict[str, str]]] = None,
                         temperature: float = 0.7,
                         max_tokens: Optional[int] = None, **_) -> str:
        """max_tokens is deliberately ignored: it is fixed on the instance's options when the
        client is built, because the target interface has no per-call override.

        A failed call RAISES. The target returns its error sentinel instead of raising -- right
        for a rollout, where the turn is dropped as unmeasured, and wrong for an author: every
        analyst consumer took the sentinel for model output. The misrouted author's 404 bodies
        were parsed as analyses with zero findings, and a sentinel over 100 characters passes as
        a proposed defense and as a consolidated rule. Raised, it lands in each consumer's
        existing failure branch (error log, degradation record, deterministic fallback)."""
        out = await self.target.run_multi_turn_async(
            messages=list(messages or []),
            model_name=model or self.model or None,
            temperature=temperature,
            timeout=self.timeout,
        )
        if is_target_error(out):
            raise AnalystCallFailed(out)
        return out


class AnalystCallFailed(RuntimeError):
    """An analyst/author call that failed at the transport: the target's error sentinel, raised."""
