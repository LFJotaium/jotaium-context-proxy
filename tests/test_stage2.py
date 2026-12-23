"""Tests for Stage 2 — Stability Layout + Append-Only `<PATCH>` Patching."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from context_proxy.app import create_app
from context_proxy.benchmark import run_benchmark_async
from context_proxy.config import ProxyConfig
from context_proxy.demo import AUTH_PY_V1, AUTH_PY_V2, SERVER_PY
from context_proxy.models import ProviderFormat, Stage2ActionKind
from context_proxy.observer import ContextObserver
from context_proxy.reporter import TelemetryReporter


def test_in_place_mutation_shielding_keeps_prefix_100pct_cached():
    cfg = ProxyConfig(stage=2, print_terminal=False)
    obs = ContextObserver(config=cfg, reporter=TelemetryReporter(log_path=None, print_terminal=False))

    auth_v3 = AUTH_PY_V2 + "\ndef extra_check(): return True\n"

    def _pinned(src: str) -> dict:
        return {"role": "user", "content": f'Files:\n<file path="src/auth.py">\n{src}\n</file>\nFix bug.'}

    # Turn 1: Cold start pins v1
    p1 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {"model": "claude-sonnet-4-5", "system": "Agent.", "messages": [_pinned(AUTH_PY_V1)]},
        endpoint="/v1/messages",
        explicit_session_id="s-shield",
        now_monotonic=100.0,
    )
    r1 = obs.finish_turn(p1, now_monotonic=100.0)
    assert r1.prefix.is_cold_start is True
    assert p1.wire_payload is not None
    assert AUTH_PY_V1 in p1.wire_payload["messages"][0]["content"]

    # Turn 2: Client mutates msg[0] in-place to v2! Stage 2 must shield msg[0] & append <PATCH>
    p2 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {
            "model": "claude-sonnet-4-5",
            "system": "Agent.",
            "messages": [
                _pinned(AUTH_PY_V2),
                {"role": "assistant", "content": "Applied fix."},
                {"role": "user", "content": "Check the update."},
            ],
        },
        endpoint="/v1/messages",
        explicit_session_id="s-shield",
        now_monotonic=110.0,
    )
    r2 = obs.finish_turn(p2, now_monotonic=110.0)
    assert r2.prefix.is_full_cache_hit is True
    assert r2.prefix.invalidated_prev_tokens == 0
    assert r2.stage2 is not None
    assert r2.stage2.in_place_mutations_shielded == 1
    assert r2.stage2.patches_emitted == 1
    assert p2.wire_payload is not None
    # msg[0] stays frozen at v1!
    assert AUTH_PY_V1 in p2.wire_payload["messages"][0]["content"]
    # Tail user message gets <PATCH base="v1" rev="v2">
    assert '<PATCH path="src/auth.py" base="v1" rev="v2"' in p2.wire_payload["messages"][2]["content"]

    # Turn 3: Client mutates msg[0] AGAIN to v3! Prefix up to Turn 2 (including v1->v2 patch!) stays 100% hit!
    p3 = obs.begin_turn(
        ProviderFormat.ANTHROPIC,
        {
            "model": "claude-sonnet-4-5",
            "system": "Agent.",
            "messages": [
                _pinned(auth_v3),
                {"role": "assistant", "content": "Applied fix."},
                {"role": "user", "content": "Check the update."},
                {"role": "assistant", "content": "Looks good."},
                {"role": "user", "content": "Added extra_check."},
            ],
        },
        endpoint="/v1/messages",
        explicit_session_id="s-shield",
        now_monotonic=120.0,
    )
    r3 = obs.finish_turn(p3, now_monotonic=120.0)
    assert r3.prefix.is_full_cache_hit is True
    assert r3.prefix.invalidated_prev_tokens == 0
    assert p3.wire_payload is not None
    assert AUTH_PY_V1 in p3.wire_payload["messages"][0]["content"]
    assert '<PATCH path="src/auth.py" base="v1" rev="v2"' in p3.wire_payload["messages"][2]["content"]
    assert '<PATCH path="src/auth.py" base="v2" rev="v3"' in p3.wire_payload["messages"][4]["content"]


def test_tool_reread_patch_and_unchanged_stub_openai_and_anthropic():
    cfg = ProxyConfig(stage=2, print_terminal=False)
    obs = ContextObserver(config=cfg, reporter=TelemetryReporter(log_path=None, print_terminal=False))

    # OpenAI multi-turn tool re-read: v1 -> v2 (patch) -> v2 (unchanged stub)
    sys_m = {"role": "system", "content": "Coding agent."}
    u0 = {"role": "user", "content": "Read auth.py"}
    a1 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/auth.py"})}}
        ],
    }
    t1 = {"role": "tool", "tool_call_id": "c1", "content": AUTH_PY_V1}

    p1 = obs.begin_turn(
        ProviderFormat.OPENAI,
        {"model": "gpt-4o", "messages": [sys_m, u0, a1, t1]},
        endpoint="/v1/chat/completions",
        explicit_session_id="s-oai",
        now_monotonic=10.0,
    )
    obs.finish_turn(p1, now_monotonic=10.0)

    # Turn 2: Re-read with a realistic localized 2-line fix (v2)
    auth_local_v2 = AUTH_PY_V1.replace(
        "if claims.expires_at <= int(time.time()):\n        return False  # BUG: off-by-one skew check on scope 1\n",
        "if claims.expires_at + 30 < int(time.time()):\n        return False  # Fixed 30s clock-skew grace on scope 1\n",
    )
    a2 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/auth.py"})}}
        ],
    }
    t2 = {"role": "tool", "tool_call_id": "c2", "content": auth_local_v2}
    p2 = obs.begin_turn(
        ProviderFormat.OPENAI,
        {"model": "gpt-4o", "messages": [sys_m, u0, a1, t1, a2, t2]},
        endpoint="/v1/chat/completions",
        explicit_session_id="s-oai",
        now_monotonic=20.0,
    )
    r2 = obs.finish_turn(p2, now_monotonic=20.0)
    assert r2.prefix.is_full_cache_hit is True
    assert r2.stage2 is not None
    assert r2.stage2.patches_emitted == 1
    assert r2.stage2.tokens_saved > 500
    assert p2.wire_payload is not None
    assert '<PATCH path="src/auth.py" base="v1" rev="v2"' in p2.wire_payload["messages"][5]["content"]

    # Turn 3: Re-read unchanged v2 -> 1-line stub! And prefix from Turn 2 stays 100% cached!
    a3 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/auth.py"})}}
        ],
    }
    t3 = {"role": "tool", "tool_call_id": "c3", "content": auth_local_v2}
    p3 = obs.begin_turn(
        ProviderFormat.OPENAI,
        {"model": "gpt-4o", "messages": [sys_m, u0, a1, t1, a2, t2, a3, t3]},
        endpoint="/v1/chat/completions",
        explicit_session_id="s-oai",
        now_monotonic=30.0,
    )
    r3 = obs.finish_turn(p3, now_monotonic=30.0)
    assert r3.prefix.is_full_cache_hit is True
    assert r3.stage2 is not None
    assert r3.stage2.unchanged_stubs_emitted == 1
    assert p3.wire_payload is not None
    assert p3.wire_payload["messages"][7]["content"] == '<PATCH path="src/auth.py" base="v2" status="unchanged"/>'


def test_large_diff_skips_patch_and_line_ranges_do_not_collide():
    cfg = ProxyConfig(stage=2, stage2_patch_max_ratio=0.72, print_terminal=False)
    obs = ContextObserver(config=cfg, reporter=TelemetryReporter(log_path=None, print_terminal=False))

    # Turn 1: Read lines 1..30 of a.py
    msgs = [
        {"role": "user", "content": "Read slices"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "r1", "name": "read_file", "input": {"path": "a.py", "StartLine": 1, "EndLine": 30}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "r1", "content": AUTH_PY_V1}],
        },
    ]
    p1 = obs.begin_turn(ProviderFormat.ANTHROPIC, {"model": "claude-sonnet-4-5", "messages": msgs}, "/v1/messages", "s-range", 1.0)
    obs.finish_turn(p1, now_monotonic=1.0)

    # Turn 2: Read lines 31..60 of a.py (different slice -> pinned separately, not diffed against 1..30!)
    msgs2 = msgs + [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "r2", "name": "read_file", "input": {"path": "a.py", "StartLine": 31, "EndLine": 60}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "r2", "content": SERVER_PY}],
        },
    ]
    p2 = obs.begin_turn(ProviderFormat.ANTHROPIC, {"model": "claude-sonnet-4-5", "messages": msgs2}, "/v1/messages", "s-range", 2.0)
    r2 = obs.finish_turn(p2, now_monotonic=2.0)
    assert r2.stage2 is not None
    assert r2.stage2.files_tracked == 2
    assert r2.stage2.patches_emitted == 0

    # Turn 3: Replace lines 1..30 with completely different text (>72% diff) -> skipped safely!
    msgs3 = msgs2 + [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "r3", "name": "read_file", "input": {"path": "a.py", "StartLine": 1, "EndLine": 30}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "r3", "content": SERVER_PY}],
        },
    ]
    p3 = obs.begin_turn(ProviderFormat.ANTHROPIC, {"model": "claude-sonnet-4-5", "messages": msgs3}, "/v1/messages", "s-range", 3.0)
    r3 = obs.finish_turn(p3, now_monotonic=3.0)
    assert r3.stage2 is not None
    assert any(a.kind == Stage2ActionKind.SKIPPED_LARGE_DIFF for a in r3.stage2.actions)
    assert p3.wire_payload is not None
    assert p3.wire_payload["messages"][6]["content"][0]["content"] == SERVER_PY


def test_stage2_live_http_proxy_and_benchmark_cuts_cost(tmp_path: Path):
    received: list[dict] = []
    upstream = FastAPI()

    @upstream.post("/v1/messages")
    async def capture(request: Request):
        body = await request.json()
        received.append(body)
        return JSONResponse(
            {"id": "m", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 50, "output_tokens": 10}}
        )

    async def _run():
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=upstream), base_url="http://up"
        )
        cfg = ProxyConfig(
            stage=2,
            anthropic_upstream="http://up",
            log_dir=tmp_path,
            log_filename="s2.jsonl",
            print_terminal=False,
        )
        app = create_app(config=cfg, http_client=upstream_client)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            h = (await client.get("/_observer/health")).json()
            assert h["stage_number"] == 2

            # Turn 1: Read auth.py
            t1 = {
                "model": "claude-sonnet-4-5",
                "system": "Be helpful.",
                "messages": [
                    {"role": "user", "content": "Read auth"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "read_file", "input": {"file_path": "auth.py"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": AUTH_PY_V1}]},
                ],
            }
            r1 = await client.post("/v1/messages", json=t1, headers={"X-Context-Proxy-Session": "http-s2"})
            assert r1.status_code == 200
            assert r1.headers["x-context-proxy-stage"] == "2"

            # Turn 2: Re-read auth.py unchanged
            t2 = {
                "model": "claude-sonnet-4-5",
                "system": "Be helpful.",
                "messages": t1["messages"]
                + [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "read_file", "input": {"file_path": "auth.py"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u2", "content": AUTH_PY_V1}]},
                ],
            }
            r2 = await client.post("/v1/messages", json=t2, headers={"X-Context-Proxy-Session": "http-s2"})
            assert r2.status_code == 200
            assert int(r2.headers["x-context-proxy-tokens-saved"]) > 500
            assert r2.headers["x-context-proxy-patches"] == "1"
            assert received[1]["messages"][4]["content"][0]["content"] == '<PATCH path="auth.py" base="v1" status="unchanged"/>'

        await upstream_client.aclose()

        # Also verify the A/B benchmark shows substantial Stage 2 cuts on both workloads
        rows = await run_benchmark_async(include_synthetic=True, stages=[1, 2])
        assert len(rows) == 2
        for row in rows:
            s1, s2 = row[1], row[2]
            assert s2.cache_breaks == 0
            assert s2.effective_cost_tokens < s1.effective_cost_tokens * 0.70

    asyncio.run(_run())
