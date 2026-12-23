"""FastAPI transparent HTTP proxy for Stage 1 — The Observer.

Intercepts Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` traffic
without mutating a single byte of the upstream payload, streams SSE chunks with
zero added buffering delay, and records full prefix + dead-weight telemetry.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .config import ProxyConfig
from .models import ProviderFormat
from .observer import ContextObserver
from .parsers import SSEUsageTap, parse_usage_from_json
from .tokenizer import tokenizer_backend

_HOP_BY_HOP_HEADERS = {
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    # Strip accept-encoding so upstream sends plain text/SSE we can tap cleanly
    "accept-encoding",
}

_RESPONSE_SKIP_HEADERS = {
    "content-length",
    "transfer-encoding",
    "content-encoding",
    "connection",
    "keep-alive",
}


def _filter_request_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
        and not k.lower().startswith("x-context-proxy-")
    }


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v for k, v in headers.items() if k.lower() not in _RESPONSE_SKIP_HEADERS
    }


def create_app(
    config: ProxyConfig | None = None,
    observer: ContextObserver | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the FastAPI application for the Stage 1 Local Context Proxy."""
    cfg = config or ProxyConfig()
    obs = observer or ContextObserver(config=cfg)
    owns_client = http_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owns_client:
            app.state.http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=30.0,
                    read=cfg.upstream_timeout_seconds,
                    write=60.0,
                    pool=30.0,
                ),
                follow_redirects=False,
            )
        else:
            app.state.http_client = http_client
        try:
            yield
        finally:
            if owns_client and app.state.http_client is not None:
                await app.state.http_client.aclose()

    app = FastAPI(
        title="Local Context Proxy — Stage 1 Observer",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.observer = obs
    if not owns_client:
        app.state.http_client = http_client

    async def _get_client() -> httpx.AsyncClient:
        client = getattr(app.state, "http_client", None)
        if client is None:
            client = httpx.AsyncClient(timeout=cfg.upstream_timeout_seconds)
            app.state.http_client = client
        return client

    # ── Observer inspection endpoints ─────────────────────────────────────

    @app.get("/_observer/health")
    async def observer_health() -> dict:
        stage_names = {1: "stage-1-observer", 2: "stage-2-patcher", 3: "stage-3-compactor"}
        return {
            "status": "ok",
            "stage": stage_names.get(cfg.stage, f"stage-{cfg.stage}"),
            "stage_number": cfg.stage,
            "tokenizer": tokenizer_backend(),
            "anthropic_upstream": cfg.anthropic_upstream,
            "openai_upstream": cfg.openai_upstream,
            "log_path": str(cfg.log_path),
            "active_sessions": len(obs.sessions.list_sessions()),
            "budget": obs.budget.snapshot(),
        }

    @app.get("/_observer/budget")
    async def observer_budget() -> dict:
        return obs.budget.snapshot()

    @app.get("/_observer/sessions")
    async def observer_sessions() -> dict:
        return {"sessions": obs.sessions.list_sessions()}

    @app.get("/_observer/sessions/{session_id}")
    async def observer_session_detail(session_id: str) -> Response:
        sess = obs.sessions.get_session(session_id)
        if sess is None:
            return JSONResponse({"error": f"Unknown session: {session_id}"}, status_code=404)
        return JSONResponse(
            {
                "summary": sess.summary_dict(),
                "turns": [t.model_dump() for t in sess.history],
            }
        )

    @app.get("/_observer/recent")
    async def observer_recent(limit: int = 20) -> dict:
        turns = obs.sessions.recent_turns(limit=max(1, min(limit, 200)))
        return {"turns": [t.model_dump() for t in turns]}

    # ── Core LLM proxy handler ────────────────────────────────────────────

    async def _proxy_llm_turn(
        request: Request,
        provider: ProviderFormat,
        upstream_base: str,
        upstream_path: str,
    ) -> Response:
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}},
                status_code=400,
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Request body must be a JSON object"}},
                status_code=400,
            )

        explicit_session = request.headers.get("x-context-proxy-session")
        pending = obs.begin_turn(
            provider=provider,
            payload=payload,
            endpoint=upstream_path,
            explicit_session_id=explicit_session,
        )

        # Hard pre-flight USD budget enforcement (blocks BEFORE calling upstream!)
        max_out = payload.get("max_tokens") or payload.get("max_completion_tokens")
        max_out_int = int(max_out) if isinstance(max_out, int) else None
        bcheck = obs.budget.check_preflight(
            model=pending.request.model,
            prompt_tokens=pending.request.total_tokens,
            max_output_tokens=max_out_int,
        )
        if not bcheck.allowed:
            return JSONResponse(
                {
                    "error": {
                        "type": "budget_limit_exceeded",
                        "message": bcheck.reason,
                        "spent_usd": round(bcheck.spent_usd, 6),
                        "max_spend_usd": bcheck.max_spend_usd,
                    }
                },
                status_code=429,
                headers={
                    "X-Context-Proxy-Spend-USD": f"{bcheck.spent_usd:.6f}",
                    "X-Context-Proxy-Budget-Remaining-USD": f"{bcheck.remaining_usd or 0.0:.6f}",
                },
            )

        # Build exact upstream URL & forward untouched bytes (Stage 1) or rewritten bytes (Stage 2)
        query = f"?{request.url.query}" if request.url.query else ""
        target_url = f"{upstream_base}{upstream_path}{query}"
        fwd_headers = _filter_request_headers(dict(request.headers))
        outbound_body = pending.wire_body_bytes if pending.wire_body_bytes is not None else raw_body
        client = await _get_client()

        observer_headers = {
            "X-Context-Proxy-Stage": str(cfg.stage),
            "X-Context-Proxy-Session": pending.session.session_id,
            "X-Context-Proxy-Turn": str(pending.turn_number),
            "X-Context-Proxy-Cache-Hit": "true" if pending.prefix.is_full_cache_hit else "false",
            "X-Context-Proxy-Dead-Tokens": str(pending.dead_weight.dead_weight_tokens),
        }
        if pending.stage2 is not None and pending.stage2.enabled:
            observer_headers["X-Context-Proxy-Tokens-Saved"] = str(pending.stage2.tokens_saved)
            observer_headers["X-Context-Proxy-Patches"] = str(
                pending.stage2.patches_emitted + pending.stage2.unchanged_stubs_emitted
            )
        if pending.stage3 is not None and pending.stage3.enabled:
            observer_headers["X-Context-Proxy-Compacted"] = (
                "true" if pending.stage3.compacted_this_turn else "false"
            )
            observer_headers["X-Context-Proxy-Compaction-Trigger"] = pending.stage3.trigger.value
            observer_headers["X-Context-Proxy-Reclaimed-Tokens"] = str(
                pending.stage3.tokens_reclaimed
            )
        if obs.budget.max_spend_usd is not None:
            observer_headers["X-Context-Proxy-Max-Spend-USD"] = f"{obs.budget.max_spend_usd:.2f}"
            observer_headers["X-Context-Proxy-Spend-USD"] = f"{obs.budget.spent_usd:.6f}"
            observer_headers["X-Context-Proxy-Budget-Remaining-USD"] = f"{obs.budget.remaining_usd or 0.0:.6f}"

        if pending.request.stream:
            upstream_req = client.build_request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=outbound_body,
            )
            try:
                upstream_resp = await client.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                obs.finish_turn(pending, provider_usage=None, http_status=502)
                return JSONResponse(
                    {"error": {"type": "proxy_upstream_error", "message": str(exc)}},
                    status_code=502,
                )

            resp_headers = _filter_response_headers(upstream_resp.headers)
            resp_headers.update(observer_headers)
            media_type = upstream_resp.headers.get("content-type", "text/event-stream")
            tap = SSEUsageTap(provider=provider)

            async def _stream_generator() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        tap.feed(chunk)
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    obs.finish_turn(
                        pending,
                        provider_usage=tap.finalize(),
                        http_status=upstream_resp.status_code,
                    )

            return StreamingResponse(
                _stream_generator(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=media_type,
            )

        # Non-streaming request
        try:
            upstream_resp = await client.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=outbound_body,
            )
        except httpx.HTTPError as exc:
            obs.finish_turn(pending, provider_usage=None, http_status=502)
            return JSONResponse(
                {"error": {"type": "proxy_upstream_error", "message": str(exc)}},
                status_code=502,
            )

        usage = None
        try:
            resp_json = upstream_resp.json()
            if isinstance(resp_json, dict):
                usage = parse_usage_from_json(provider, resp_json)
        except Exception:
            usage = None

        report = obs.finish_turn(
            pending,
            provider_usage=usage,
            http_status=upstream_resp.status_code,
        )

        resp_headers = _filter_response_headers(upstream_resp.headers)
        resp_headers.update(observer_headers)
        if report.cumulative_spend_usd is not None:
            resp_headers["X-Context-Proxy-Spend-USD"] = f"{report.cumulative_spend_usd:.6f}"
            if obs.budget.remaining_usd is not None:
                resp_headers["X-Context-Proxy-Budget-Remaining-USD"] = f"{obs.budget.remaining_usd:.6f}"
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    # ── Anthropic Messages API routes ─────────────────────────────────────

    @app.post("/v1/messages")
    @app.post("/anthropic/v1/messages")
    async def proxy_anthropic_messages(request: Request) -> Response:
        return await _proxy_llm_turn(
            request=request,
            provider=ProviderFormat.ANTHROPIC,
            upstream_base=cfg.anthropic_upstream,
            upstream_path="/v1/messages",
        )

    # ── OpenAI Chat Completions API routes ────────────────────────────────

    @app.post("/v1/chat/completions")
    @app.post("/openai/v1/chat/completions")
    @app.post("/chat/completions")
    async def proxy_openai_chat(request: Request) -> Response:
        return await _proxy_llm_turn(
            request=request,
            provider=ProviderFormat.OPENAI,
            upstream_base=cfg.openai_upstream,
            upstream_path="/v1/chat/completions",
        )

    # ── Auxiliary pass-through for coding-agent SDK calls ─────────────────

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def passthrough(full_path: str, request: Request) -> Response:
        path = "/" + full_path.lstrip("/")
        if path.startswith("/anthropic/"):
            upstream_base = cfg.anthropic_upstream
            upstream_path = path[len("/anthropic") :]
        elif path.startswith("/openai/"):
            upstream_base = cfg.openai_upstream
            upstream_path = path[len("/openai") :]
        elif (
            "x-api-key" in request.headers
            or "anthropic-version" in request.headers
            or path.startswith("/v1/messages")
        ):
            upstream_base = cfg.anthropic_upstream
            upstream_path = path
        else:
            upstream_base = cfg.openai_upstream
            upstream_path = path

        query = f"?{request.url.query}" if request.url.query else ""
        target_url = f"{upstream_base}{upstream_path}{query}"
        fwd_headers = _filter_request_headers(dict(request.headers))
        raw_body = await request.body()
        client = await _get_client()

        try:
            upstream_resp = await client.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=raw_body if raw_body else None,
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                {"error": {"type": "proxy_upstream_error", "message": str(exc)}},
                status_code=502,
            )

        resp_headers = _filter_response_headers(upstream_resp.headers)
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    return app
