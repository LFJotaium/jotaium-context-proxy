"""End-to-end tests for the FastAPI Stage 1 proxy (Anthropic + OpenAI, streaming & JSON)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from context_proxy.app import create_app
from context_proxy.config import ProxyConfig
from context_proxy.demo import create_mock_upstream, run_demo_async
from context_proxy.observer import ContextObserver
from context_proxy.reporter import TelemetryReporter, inspect_jsonl_log


def test_stage1_never_mutates_upstream_request_bytes(tmp_path: Path):
    """Stage 1 must forward the exact raw request bytes without touching formatting or key order."""
    received_bodies: list[bytes] = []

    echo_upstream = FastAPI()

    @echo_upstream.post("/v1/messages")
    async def capture(request: Request):
        body = await request.body()
        received_bodies.append(body)
        return JSONResponse(
            {
                "id": "msg_1",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        )

    async def _run():
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=echo_upstream),
            base_url="http://mock-upstream",
        )
        cfg = ProxyConfig(
            anthropic_upstream="http://mock-upstream",
            openai_upstream="http://mock-upstream",
            log_dir=tmp_path,
            log_filename="bytes.jsonl",
            print_terminal=False,
        )
        app = create_app(config=cfg, http_client=upstream_client)

        # Deliberately weird key order & whitespace
        raw_payload = b'{\n  "messages": [  {"content": "hi", "role": "user"}  ],\n  "model": "claude-sonnet-4-5"\n}'
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://local-proxy",
        ) as client:
            resp = await client.post(
                "/v1/messages",
                content=raw_payload,
                headers={"content-type": "application/json", "x-api-key": "sk-test"},
            )
            assert resp.status_code == 200
            assert resp.headers["x-context-proxy-turn"] == "1"

        await upstream_client.aclose()
        assert received_bodies == [raw_payload]

    asyncio.run(_run())


def test_full_demo_e2e_and_observer_api(tmp_path: Path):
    log_file = tmp_path / "demo.jsonl"

    async def _run():
        out_path = await run_demo_async(provider="both", log_path=log_file)
        assert out_path.exists()
        lines = [ln for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # 6 Anthropic turns + 4 OpenAI turns = 10 turns
        assert len(lines) == 10

        records = [json.loads(ln) for ln in lines]
        ant = [r for r in records if r["provider"] == "anthropic"]
        oai = [r for r in records if r["provider"] == "openai"]

        assert len(ant) == 6
        assert len(oai) == 4

        # Anthropic: Turn 1 cold start, Turns 2-4 full cache hits, Turn 5 modified break, Turn 6 hit + compaction ready
        assert ant[0]["prefix"]["is_cold_start"] is True
        assert ant[1]["prefix"]["is_full_cache_hit"] is True
        assert ant[2]["prefix"]["is_full_cache_hit"] is True
        assert ant[3]["prefix"]["is_full_cache_hit"] is True
        assert ant[4]["prefix"]["is_full_cache_hit"] is False
        assert ant[4]["prefix"]["break_reason"] == "modified"
        assert ant[4]["prefix"]["break_message_index"] == 4
        assert ant[4]["prefix"]["cache_miss_penalty_tokens"] > 0
        assert ant[5]["prefix"]["is_full_cache_hit"] is True
        assert ant[5]["dead_weight"]["compaction_recommended"] is True

        # Streaming SSE usage was captured from mock upstream
        assert ant[1]["provider_usage"]["cache_read_input_tokens"] > 0
        assert ant[1]["provider_usage"]["output_tokens"] == 42

        # OpenAI: Turn 1 cold, Turns 2-3 hit, Turn 4 deleted-message break
        assert oai[0]["prefix"]["is_cold_start"] is True
        assert oai[1]["prefix"]["is_full_cache_hit"] is True
        assert oai[2]["prefix"]["is_full_cache_hit"] is True
        assert oai[3]["prefix"]["is_full_cache_hit"] is False
        assert oai[3]["prefix"]["break_reason"] == "deleted"
        assert oai[1]["provider_usage"]["output_tokens"] == 35

    asyncio.run(_run())

    # Offline inspector parses the JSONL cleanly
    inspected = inspect_jsonl_log(log_file)
    assert len(inspected) == 10


def test_observer_http_endpoints(tmp_path: Path):
    async def _run():
        mock_upstream = create_mock_upstream()
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_upstream),
            base_url="http://mock-upstream",
        )
        cfg = ProxyConfig(
            anthropic_upstream="http://mock-upstream",
            openai_upstream="http://mock-upstream",
            log_dir=tmp_path,
            log_filename="api.jsonl",
            print_terminal=False,
        )
        obs = ContextObserver(
            config=cfg,
            reporter=TelemetryReporter(log_path=cfg.log_path, print_terminal=False),
        )
        app = create_app(config=cfg, observer=obs, http_client=upstream_client)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://local-proxy",
        ) as client:
            h = await client.get("/_observer/health")
            assert h.status_code == 200
            assert h.json()["stage"] == "stage-1-observer"

            r = await client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]},
                headers={"X-Context-Proxy-Session": "sess-custom-1"},
            )
            assert r.status_code == 200
            assert r.headers["x-context-proxy-session"] == "sess-custom-1"

            sessions = (await client.get("/_observer/sessions")).json()["sessions"]
            assert len(sessions) == 1
            assert sessions[0]["session_id"] == "sess-custom-1"

            detail = (await client.get("/_observer/sessions/sess-custom-1")).json()
            assert len(detail["turns"]) == 1

            recent = (await client.get("/_observer/recent")).json()["turns"]
            assert len(recent) == 1

        await upstream_client.aclose()

    asyncio.run(_run())
