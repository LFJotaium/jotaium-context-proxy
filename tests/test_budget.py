"""Tests for the hard USD budget cap guard and pre-flight HTTP 429 enforcement."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from context_proxy.app import create_app
from context_proxy.budget import BudgetGuard
from context_proxy.config import ProxyConfig
from context_proxy.models import ProviderUsage


def test_budget_guard_pricing_and_blocking():
    guard = BudgetGuard(max_spend_usd=0.05)

    # First check on Haiku with 10K prompt + 1K output (~$0.0175 worst case) -> allowed
    chk = guard.check_preflight("claude-haiku-4-5", prompt_tokens=10_000, max_output_tokens=1_000)
    assert chk.allowed is True

    # Record actual cost: 100K uncached input on Sonnet ($0.30) exceeds $0.05 cap
    cost = guard.record_turn_cost(
        "claude-sonnet-4-5",
        ProviderUsage(input_tokens=100_000, cache_read_input_tokens=0, output_tokens=0),
        fallback_prompt_tokens=100_000,
    )
    assert abs(cost - 0.30) < 1e-6

    # Next request MUST be blocked before calling upstream
    chk2 = guard.check_preflight("claude-haiku-4-5", prompt_tokens=100, max_output_tokens=50)
    assert chk2.allowed is False
    assert "Hard budget cap reached" in chk2.reason
    assert guard.snapshot()["blocked_requests"] == 1


def test_proxy_blocks_upstream_with_429_when_hard_cap_would_be_exceeded(tmp_path: Path):
    upstream_hits = 0
    upstream = FastAPI()

    @upstream.post("/v1/messages")
    async def mock_api():
        nonlocal upstream_hits
        upstream_hits += 1
        return JSONResponse(
            {
                "id": "m1",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {
                    "input_tokens": 5_000,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 1_000,
                },
            }
        )

    async def _run():
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=upstream), base_url="http://up"
        )
        # Tight $0.012 cap: Turn 1 on Haiku (max_tokens=1000 -> ~$0.005) succeeds and bills ~$0.010;
        # Turn 2 (~$0.005 projected -> $0.015 > $0.012) MUST be blocked with HTTP 429 and ZERO upstream hit!
        cfg = ProxyConfig(
            stage=3,
            anthropic_upstream="http://up",
            log_dir=tmp_path,
            log_filename="budget.jsonl",
            max_spend_usd=0.012,
            print_terminal=False,
        )
        app = create_app(config=cfg, http_client=upstream_client)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            r1 = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-haiku-4-5",
                    "max_tokens": 1000,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert r1.status_code == 200
            assert upstream_hits == 1
            assert float(r1.headers["x-context-proxy-spend-usd"]) > 0.009

            r2 = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-haiku-4-5",
                    "max_tokens": 1000,
                    "messages": [{"role": "user", "content": "Second turn"}],
                },
            )
            assert r2.status_code == 429
            assert r2.json()["error"]["type"] == "budget_limit_exceeded"
            # Crucially, upstream was NEVER contacted on Turn 2!
            assert upstream_hits == 1

            b = (await client.get("/_observer/budget")).json()
            assert b["max_spend_usd"] == 0.012
            assert b["blocked_requests"] == 1

        await upstream_client.aclose()

    asyncio.run(_run())
