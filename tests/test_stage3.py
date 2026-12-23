"""Tests for Stage 3 — Compaction + Deterministic `.cache/` Virtual Memory Swap."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from context_proxy.app import create_app
from context_proxy.config import ProxyConfig
from context_proxy.demo import AUTH_PY_V1, AUTH_PY_V2, PYTEST_TRACEBACK, SERVER_PY
from context_proxy.models import ProviderFormat, Stage3Trigger
from context_proxy.observer import ContextObserver
from context_proxy.reporter import TelemetryReporter


def _build_heavy_conversation() -> list[dict]:
    """14 messages (7 turns) containing read_file, write_file, edit_file, and bash logs."""
    return [
        {"role": "user", "content": "Fix auth clock skew and harden server endpoints."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Reading auth.py and server.py first."},
                {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"Path": "src/auth.py"}},
                {"type": "tool_use", "id": "t2", "name": "write_file", "input": {"Path": "src/server.py", "Content": SERVER_PY}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": AUTH_PY_V1},
                {"type": "tool_result", "tool_use_id": "t2", "content": "Created src/server.py"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Running pytest to reproduce the bug."},
                {"type": "tool_use", "id": "t3", "name": "run_command", "input": {"CommandLine": "pytest"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t3", "is_error": True, "content": PYTEST_TRACEBACK},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Patching src/auth.py with 30s grace period."},
                {
                    "type": "tool_use",
                    "id": "t4",
                    "name": "edit_file",
                    "input": {
                        "Path": "src/auth.py",
                        "Target": AUTH_PY_V1[:1200],
                        "Replacement": AUTH_PY_V2[:1200],
                    },
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t4", "content": "Edited src/auth.py"},
            ],
        },
        # Protected recent tail (last 4 messages)
        {"role": "assistant", "content": "Re-running tests to confirm fix."},
        {"role": "user", "content": "18 passed in 0.8s!"},
        {"role": "assistant", "content": "All tests pass. Anything else?"},
        {"role": "user", "content": "Now review deployment config."},
    ]


def test_ttl_piggyback_compaction_swaps_to_disk_preserves_tail_and_recaches(tmp_path: Path):
    cfg = ProxyConfig(
        stage=3,
        cache_swap_dir=tmp_path / ".cache",
        stage3_keep_recent_messages=4,
        stage3_swap_min_tokens=100,
        stage3_ttl_min_reclaim_tokens=500,
        stage3_min_turns_between_compactions=99,  # disable threshold trigger to test pure TTL piggyback
        cache_ttl_seconds=300.0,
        print_terminal=False,
    )
    obs = ContextObserver(config=cfg, reporter=TelemetryReporter(log_path=None, print_terminal=False))

    msgs = _build_heavy_conversation()
    # Turn 1 at t=1000s (first 9 msgs)
    p1 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {"model": "claude-sonnet-4-5", "system": "Agent.", "messages": msgs[:9]},
        "/v1/messages",
        explicit_session_id="s-ttl",
        now_monotonic=1000.0,
    )
    r1 = obs.finish_turn(p1, now_monotonic=1000.0)
    assert r1.stage3 is not None
    assert r1.stage3.compacted_this_turn is False

    # Turn 2 after 360s idle (>300s TTL!) -> Free TTL-piggyback compaction!
    p2 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {"model": "claude-sonnet-4-5", "system": "Agent.", "messages": msgs},
        "/v1/messages",
        explicit_session_id="s-ttl",
        now_monotonic=1360.0,
    )
    r2 = obs.finish_turn(p2, now_monotonic=1360.0)
    assert r2.stage3 is not None
    assert r2.stage3.compacted_this_turn is True
    assert r2.stage3.trigger == Stage3Trigger.TTL_EXPIRED
    assert r2.stage3.tokens_reclaimed > 2500
    assert r2.stage3.items_swapped >= 4
    assert r2.stage3.protected_tail_messages == 4

    # Every swapped file exists deterministically on disk with original contents!
    for item in r2.stage3.swapped_items:
        p = Path(item.swap_path)
        assert p.exists()
        assert p.stat().st_size > 100

    # User messages, assistant prose, and last 4 tail messages MUST remain untouched!
    assert p2.wire_payload is not None
    wmsgs = p2.wire_payload["messages"]
    assert wmsgs[0]["content"] == msgs[0]["content"]
    assert wmsgs[1]["content"][0]["text"] == "Reading auth.py and server.py first."
    assert wmsgs[-4:] == msgs[-4:]
    # Swapped tool result has deterministic pointer stub
    assert "[SWAPPED:" in wmsgs[2]["content"][0]["content"]
    assert ".cache" in wmsgs[2]["content"][0]["content"]

    # Turn 3 (15s later, client sends RAW un-compacted history + 2 new msgs) -> 100% CACHE HIT on compacted prefix!
    msgs_t3 = msgs + [
        {"role": "assistant", "content": "Checking Dockerfile."},
        {"role": "user", "content": "Looks clean!"},
    ]
    p3 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {"model": "claude-sonnet-4-5", "system": "Agent.", "messages": msgs_t3},
        "/v1/messages",
        explicit_session_id="s-ttl",
        now_monotonic=1375.0,
    )
    r3 = obs.finish_turn(p3, now_monotonic=1375.0)
    assert r3.stage3 is not None
    assert r3.stage3.compacted_this_turn is False
    assert r3.prefix.is_full_cache_hit is True
    assert r3.prefix.invalidated_prev_tokens == 0
    assert r3.total_prompt_tokens < r1.total_prompt_tokens


def test_dead_weight_threshold_compaction_and_http_headers(tmp_path: Path):
    received: list[dict] = []
    upstream = FastAPI()

    @upstream.post("/v1/messages")
    async def capture(request: Request):
        received.append(await request.json())
        return JSONResponse(
            {"id": "m", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 50, "output_tokens": 10}}
        )

    async def _run():
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=upstream), base_url="http://up"
        )
        cfg = ProxyConfig(
            stage=3,
            anthropic_upstream="http://up",
            log_dir=tmp_path,
            log_filename="s3.jsonl",
            cache_swap_dir=tmp_path / ".cache",
            stage3_keep_recent_messages=4,
            stage3_swap_min_tokens=100,
            stage3_min_reclaim_tokens=1000,
            stage3_min_turns_between_compactions=1,
            compaction_dead_ratio_threshold=0.40,
            print_terminal=False,
        )
        app = create_app(config=cfg, http_client=upstream_client)

        msgs = _build_heavy_conversation()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            h = (await client.get("/_observer/health")).json()
            assert h["stage"] == "stage-3-compactor"

            resp = await client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4-5", "system": "Agent.", "messages": msgs},
                headers={"X-Context-Proxy-Session": "http-s3"},
            )
            assert resp.status_code == 200
            assert resp.headers["x-context-proxy-stage"] == "3"
            assert resp.headers["x-context-proxy-compacted"] == "true"
            assert resp.headers["x-context-proxy-compaction-trigger"] == "dead_weight_threshold"
            assert int(resp.headers["x-context-proxy-reclaimed-tokens"]) > 2500
            assert "[SWAPPED:" in received[0]["messages"][4]["content"][0]["content"]

        await upstream_client.aclose()

    asyncio.run(_run())
