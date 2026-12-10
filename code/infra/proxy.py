"""HTTP least-connections load-balancing proxy with periodic health checks.

Invoked by multi_instance.py; reads a JSON config with frontends list of
{name, bind, port, backends:[urls]}.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from typing import Dict, List, Optional

import aiohttp
from aiohttp import web


logging.basicConfig(
    format="%(asctime)s [%(levelname)s] proxy: %(message)s",
    level=logging.INFO,
    stream=sys.stderr,
)
log = logging.getLogger(__name__)


class Backend:
    _LATENCY_ALPHA = 0.2   # EWMA smoothing — 20% weight on newest sample
    _LATENCY_INIT_MS = 5_000.0  # pessimistic start; converges after ~5 requests

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.healthy = True
        self.active = 0
        self.consecutive_failures = 0
        self.consecutive_successes = 0
        self.last_check_t = 0.0
        self.total_requests = 0
        self.total_errors = 0
        self.ewma_latency_ms = self._LATENCY_INIT_MS

    def record_latency(self, latency_ms: float) -> None:
        self.ewma_latency_ms = (
            self._LATENCY_ALPHA * latency_ms
            + (1 - self._LATENCY_ALPHA) * self.ewma_latency_ms
        )

    @property
    def expected_queue_ms(self) -> float:
        """Estimated ms until next request starts = backlog × avg latency."""
        return self.active * self.ewma_latency_ms

    def __repr__(self):
        state = "✓" if self.healthy else "✗"
        return (f"<Backend {state} {self.url} active={self.active} "
                f"latency={self.ewma_latency_ms:.0f}ms "
                f"queue={self.expected_queue_ms:.0f}ms total={self.total_requests}>")


class Frontend:
    def __init__(self, name: str, bind: str, port: int, backends: List[Backend]):
        self.name = name
        self.bind = bind
        self.port = port
        self.backends = backends

    def pick_backend(self) -> Optional[Backend]:
        """Latency-weighted least-connections. Routes to the backend with the
        lowest expected completion time (active_requests × ewma_latency_ms).
        This naturally down-weights slow backends without explicit configuration.
        Tiebreak by total_requests for even warm-up distribution."""
        healthy = [b for b in self.backends if b.healthy]
        if not healthy:
            return None
        return min(healthy, key=lambda b: (b.expected_queue_ms, b.total_requests))


async def health_check_backend(b: Backend, session: aiohttp.ClientSession,
                                failures_before_down: int,
                                successes_before_up: int):
    try:
        async with session.get(b.url + "/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
            ok = r.status == 200 and (await r.json()).get("status") == "healthy"
    except Exception:
        ok = False
    b.last_check_t = time.time()
    if ok:
        b.consecutive_failures = 0
        b.consecutive_successes += 1
        if not b.healthy and b.consecutive_successes >= successes_before_up:
            b.healthy = True
            log.info(f"backend RECOVERED: {b.url}")
    else:
        b.consecutive_successes = 0
        b.consecutive_failures += 1
        if b.healthy and b.consecutive_failures >= failures_before_down:
            b.healthy = False
            log.warning(f"backend MARKED DOWN: {b.url} (failed {b.consecutive_failures} consecutive checks)")


async def health_loop(frontends: List[Frontend], interval_s: float,
                      failures_before_down: int, successes_before_up: int):
    backends = [b for fe in frontends for b in fe.backends]
    async with aiohttp.ClientSession() as session:
        while True:
            await asyncio.gather(*[
                health_check_backend(b, session, failures_before_down, successes_before_up)
                for b in backends
            ], return_exceptions=True)
            await asyncio.sleep(interval_s)


async def forward(request: web.Request, frontend: Frontend) -> web.StreamResponse:
    backend = frontend.pick_backend()
    if backend is None:
        log.error(f"no healthy backends on frontend {frontend.name}")
        return web.json_response(
            {"error": {"message": f"No healthy backends for {frontend.name}", "type": "service_unavailable"}},
            status=503,
        )

    backend.active += 1
    backend.total_requests += 1
    target = backend.url + request.path_qs
    t_start = time.monotonic()

    HOP_HEADERS = ("host", "content-length", "connection", "keep-alive",
                   "transfer-encoding", "te", "trailers", "upgrade")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600, sock_connect=15)
    body = await request.read() if request.has_body else None

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.request(request.method, target, headers=headers, data=body) as upstream:
                resp_headers = {k: v for k, v in upstream.headers.items()
                                if k.lower() not in ("transfer-encoding", "content-length", "connection")}
                response = web.StreamResponse(status=upstream.status, headers=resp_headers)
                await response.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        await response.write(chunk)
                await response.write_eof()
                return response

    except aiohttp.ClientError as e:
        log.warning(f"upstream error {backend.url}: {type(e).__name__}: {e}")
        backend.consecutive_failures += 1
        backend.total_errors += 1
        return web.json_response(
            {"error": {"message": f"Upstream error: {type(e).__name__}", "type": "bad_gateway"}},
            status=502,
        )
    finally:
        backend.active -= 1
        backend.record_latency((time.monotonic() - t_start) * 1000)


async def proxy_status(request: web.Request, frontends: List[Frontend]) -> web.Response:
    out = []
    for fe in frontends:
        out.append({
            "frontend": fe.name,
            "bind": f"{fe.bind}:{fe.port}",
            "backends": [
                {
                    "url": b.url,
                    "healthy": b.healthy,
                    "active": b.active,
                    "ewma_latency_ms": round(b.ewma_latency_ms),
                    "expected_queue_ms": round(b.expected_queue_ms),
                    "total_requests": b.total_requests,
                    "total_errors": b.total_errors,
                    "consecutive_failures": b.consecutive_failures,
                }
                for b in fe.backends
            ],
        })
    return web.json_response(out)


async def make_app_for_frontend(frontend: Frontend, all_frontends: List[Frontend]) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def proxy_handler(request: web.Request):
        if request.path == "/__proxy/status":
            return await proxy_status(request, all_frontends)
        return await forward(request, frontend)

    app.router.add_route("*", "/{path:.*}", proxy_handler)
    app.router.add_route("*", "/", proxy_handler)
    return app


async def start_all(config: dict):
    frontends = [
        Frontend(
            name=fe["name"], bind=fe["bind"], port=fe["port"],
            backends=[Backend(u) for u in fe["backends"]],
        )
        for fe in config["frontends"]
    ]

    runners = []
    for fe in frontends:
        app = await make_app_for_frontend(fe, frontends)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, fe.bind, fe.port)
        await site.start()
        log.info(f"frontend '{fe.name}' bound on {fe.bind}:{fe.port} → {[b.url for b in fe.backends]}")
        runners.append(runner)

    asyncio.create_task(health_loop(
        frontends,
        interval_s=config.get("health_check_interval_s", 10),
        failures_before_down=config.get("failures_before_down", 3),
        successes_before_up=config.get("successes_before_up", 1),
    ))

    log.info(f"proxy READY — {len(frontends)} frontends, "
             f"{sum(len(fe.backends) for fe in frontends)} backends total")

    while True:
        await asyncio.sleep(3600)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to runtime JSON config")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    try:
        asyncio.run(start_all(config))
    except KeyboardInterrupt:
        log.info("proxy shutting down")


if __name__ == "__main__":
    main()
