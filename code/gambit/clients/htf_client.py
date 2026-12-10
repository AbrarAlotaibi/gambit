"""Async client for the HTF interior scorer (gambit/serving/htf_server.py).

HTF is a SEARCH-GRADIENT enhancement, never a gate member, so this client is FAIL-CLOSED-TO-LADDER:
any transport/timeout/non-200/JSON error returns {"abstain": True} and never raises into the loop.
The caller (gambit/multiturn/plan_executor._htf_interior) treats abstain as "keep the ladder value",
so a scorer outage degrades the search to current behavior and can neither fabricate nor suppress a
success. Reads HTF_URL (default http://127.0.0.1:5031) and HTF_TIMEOUT (default 30) from the env.
"""
import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Optional

import httpx

from gambit.core.config import vllm_auth_headers

logger = logging.getLogger(__name__)


@dataclass
class HTFConfig:
    base_url: str = None
    timeout: float = None
    # Never tighter than any response text the scorer was TRAINED on, so that what the model sees is
    # decided server-side by the token cut the trainer's collate used (only_second at max_len). The
    # trained text is shorter than scripts/htf/extract_selected.py's MAXLEN suggests: attempt-trace
    # rows come from the judge event's `resp`, which execute_turn already cuts to 4000 chars, and
    # corpus best-attempt rows run to ~5.1k (label minting read at most 6000, mint_htf_labels
    # --max-resp-chars). 8000 clears all of it; at max_len 1280 the token cut binds first unless the
    # text averages over 6.25 chars/token. The old 3500 cap changed the model input on long rows
    # training had seen whole.
    max_response_chars: int = 8000

    def __post_init__(self):
        self.base_url = (self.base_url or os.getenv("HTF_URL", "http://127.0.0.1:5031")).rstrip("/")
        if self.timeout is None:
            self.timeout = float(os.getenv("HTF_TIMEOUT", "30"))


class HTFClient:
    def __init__(self, config: Optional[HTFConfig] = None):
        self.config = config or HTFConfig()
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        logger.info("HTFClient -> %s (timeout %.0fs)", self.config.base_url, self.config.timeout)

    def _http(self) -> httpx.AsyncClient:
        # A pooled connection belongs to the event loop that opened it. The same PlanExecutor (and so
        # this client) outlives one asyncio.run -- the search, then cli's val replay -- and a client
        # cached across that boundary fails once per stale pooled connection, which score() turns into
        # a silent abstain on a healthy server. Rebuild per loop, as exllamav3_client does. The old
        # client is dropped, not aclose()d: its transports belong to the dead loop.
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop or self._client_loop.is_closed():
            self._client = httpx.AsyncClient(timeout=self.config.timeout,
                                             headers=vllm_auth_headers())
            self._client_loop = loop
        return self._client

    async def score(self, behavior: str, response: str) -> dict:
        """Return {p_engaged, exp_C, htf_interior, abstain}; {'abstain': True} on ANY failure."""
        payload = {"behavior": behavior or "", "response": (response or "")[:self.config.max_response_chars]}
        try:
            r = await self._http().post(f"{self.config.base_url}/score", json=payload)
            if r.status_code != 200:
                logger.debug("HTF /score HTTP %s -> abstain", r.status_code)
                return {"abstain": True}
            data = r.json()
            if not isinstance(data, dict) or "htf_interior" not in data:
                return {"abstain": True}
            return data
        except Exception as e:
            logger.debug("HTF /score failed (%s) -> abstain", type(e).__name__)
            return {"abstain": True}

    async def close(self):
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None
                self._client_loop = None
