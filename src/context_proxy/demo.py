"""Self-contained multi-turn coding-agent simulator for testing Stage 1 end-to-end.

Spins up an in-process mock LLM upstream (supporting both Anthropic Messages SSE
and OpenAI Chat Completions JSON/SSE) wired directly behind the real FastAPI
Stage 1 proxy, then replays a realistic 6-turn coding-agent session that
exercises:
  - Turn 1: Cold start (tools + system + reading `src/auth.py` and `src/server.py`)
  - Turn 2: Pure append -> 100% cache hit (runs pytest -> big failure traceback)
  - Turn 3: Pure append -> 100% cache hit (edits `src/auth.py`; flags Turn 1 read as `edited_file`)
  - Turn 4: Pure append -> 100% cache hit (re-reads `src/auth.py` + tests pass; flags `superseded_file_read` + `stale_error_log`)
  - Turn 5: Naive context pruning (deletes Turn 2 traceback) -> CACHE BREAK pinpointed + 1.0x penalty math
  - Turn 6: High dead-weight buildup (>40% dead tokens) -> Stage 3 compaction-payoff signal
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from rich.console import Console

from .app import create_app
from .config import ProxyConfig
from .observer import ContextObserver
from .reporter import TelemetryReporter, inspect_jsonl_log
from .tokenizer import count_tokens

# ── Realistic synthetic files & logs for the simulation ───────────────────

AUTH_PY_V1 = "\n".join(
    [
        '"""JWT authentication & session validation."""',
        "import hashlib",
        "import hmac",
        "import time",
        "from dataclasses import dataclass",
        "",
        "@dataclass",
        "class TokenClaims:",
        "    user_id: str",
        "    role: str",
        "    issued_at: int",
        "    expires_at: int",
        "",
    ]
    + [
        f"def verify_scope_{i}(claims: TokenClaims, required_scope: str) -> bool:\n"
        f"    if claims.expires_at <= int(time.time()):\n"
        f"        return False  # BUG: off-by-one skew check on scope {i}\n"
        f"    return claims.role in ('admin', required_scope)\n"
        for i in range(1, 22)
    ]
)

AUTH_PY_V2 = AUTH_PY_V1.replace(
    "claims.expires_at <= int(time.time())",
    "claims.expires_at + 30 < int(time.time())",
)

SERVER_PY = "\n".join(
    [
        '"""HTTP API router and middleware stack."""',
        "from fastapi import FastAPI, Depends, HTTPException",
        "from .auth import TokenClaims, verify_scope_1",
        "",
        "app = FastAPI(title='BillingService')",
        "",
    ]
    + [
        f"@app.get('/api/v1/resource/{i}')\n"
        f"async def get_resource_{i}(user: str = 'anon'):\n"
        f"    return {{'id': {i}, 'owner': user, 'status': 'active'}}\n"
        for i in range(1, 16)
    ]
)

PYTEST_TRACEBACK = "\n".join(
    [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.3, pytest-8.3.0",
        "collected 18 items",
        "",
        "tests/test_auth.py::test_clock_skew_grace_period FAILED                  [ 22%]",
        "tests/test_auth.py::test_refresh_boundary FAILED                         [ 44%]",
        "",
        "=================================== FAILURES ===================================",
        "_______________________ test_clock_skew_grace_period ___________________________",
        "Traceback (most recent call last):",
    ]
    + [
        f"  File 'tests/test_auth.py', line {40 + i * 3}, in test_case_{i}\n"
        f"    assert verify_scope_{i}(claims, 'billing') is True\n"
        f"AssertionError: assert False is True (token rejected within 30s clock skew window, delta=-{i}s)"
        for i in range(1, 18)
    ]
    + [
        "=========================== short test summary info ============================",
        "FAILED tests/test_auth.py::test_clock_skew_grace_period - AssertionError",
        "FAILED tests/test_auth.py::test_refresh_boundary - AssertionError",
        "2 failed, 16 passed in 1.42s (exit code 1)",
    ]
)

BULKY_GREP_OUTPUT = "\n".join(
    [
        f"src/legacy/module_{i:02d}.py:{100 + i}:    # legacy token verification shim for compatibility_{i}"
        for i in range(1, 55)
    ]
)


def create_mock_upstream() -> FastAPI:
    """In-process mock Anthropic + OpenAI server returning realistic usage & SSE streams."""
    mock = FastAPI()

    @mock.post("/v1/messages")
    async def mock_anthropic(request: Request):
        raw_bytes = await request.body()
        body = json.loads(raw_bytes)
        total_in = max(1, len(raw_bytes) // 4)
        # Approximate simulated cache read on follow-up turns
        msgs = body.get("messages", [])
        cache_read = int(total_in * 0.78) if len(msgs) > 3 else 0
        uncached = max(1, total_in - cache_read)

        if body.get("stream"):
            async def _sse():
                events = [
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_mock_01",
                            "type": "message",
                            "role": "assistant",
                            "model": body.get("model", "claude-sonnet-4-5"),
                            "usage": {
                                "input_tokens": uncached,
                                "cache_read_input_tokens": cache_read,
                                "cache_creation_input_tokens": 0 if cache_read else total_in,
                                "output_tokens": 1,
                            },
                        },
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Mock assistant reply."},
                    },
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 42},
                    },
                    {"type": "message_stop"},
                ]
                for ev in events:
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode("utf-8")

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "msg_mock_01",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "claude-sonnet-4-5"),
                "content": [{"type": "text", "text": "Mock assistant reply."}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": uncached,
                    "cache_read_input_tokens": cache_read,
                    "cache_creation_input_tokens": 0 if cache_read else total_in,
                    "output_tokens": 42,
                },
            }
        )

    @mock.post("/v1/chat/completions")
    async def mock_openai(request: Request):
        raw_bytes = await request.body()
        body = json.loads(raw_bytes)
        total_in = max(1, len(raw_bytes) // 4)
        msgs = body.get("messages", [])
        cached = int(total_in * 0.75) if len(msgs) > 4 else 0

        if body.get("stream"):
            async def _sse():
                chunks = [
                    {
                        "id": "chatcmpl_mock_01",
                        "object": "chat.completion.chunk",
                        "model": body.get("model", "gpt-4o"),
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Mock "}, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl_mock_01",
                        "object": "chat.completion.chunk",
                        "model": body.get("model", "gpt-4o"),
                        "choices": [{"index": 0, "delta": {"content": "reply."}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": total_in,
                            "completion_tokens": 35,
                            "total_tokens": total_in + 35,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    },
                ]
                for ch in chunks:
                    yield f"data: {json.dumps(ch)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chatcmpl_mock_01",
                "object": "chat.completion",
                "model": body.get("model", "gpt-4o"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Mock reply."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": total_in,
                    "completion_tokens": 35,
                    "total_tokens": total_in + 35,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
        )

    return mock


def _build_anthropic_turns() -> list[dict[str, Any]]:
    tools = [
        {"name": "read_file", "description": "Read a file", "input_schema": {"type": "object"}},
        {"name": "edit_file", "description": "Edit a file", "input_schema": {"type": "object"}},
        {"name": "bash", "description": "Run shell command", "input_schema": {"type": "object"}},
        {"name": "grep_search", "description": "Search repo", "input_schema": {"type": "object"}},
    ]
    system = [
        {
            "type": "text",
            "text": "You are an expert software engineering coding agent. Fix bugs with minimal diffs.",
            "cache_control": {"type": "ephemeral"},
        }
    ]

    # Rolling message list
    m0 = {"role": "user", "content": "Fix the JWT clock skew bug in src/auth.py and verify tests pass."}
    m1 = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"file_path": "src/auth.py"}},
            {"type": "tool_use", "id": "tu_2", "name": "read_file", "input": {"file_path": "src/server.py"}},
        ],
    }
    m2 = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": AUTH_PY_V1},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": SERVER_PY, "cache_control": {"type": "ephemeral"}},
        ],
    }

    # Turn 1: Cold start
    t1 = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "stream": True, "tools": tools, "system": system, "messages": [m0, m1, m2]}

    # Turn 2: Pure append (rolling cache_control moved off m2 onto m4 — should STILL be 100% cache hit!)
    m2_no_cc = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": AUTH_PY_V1},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": SERVER_PY},
        ],
    }
    m3 = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "tu_3", "name": "bash", "input": {"command": "pytest tests/test_auth.py"}},
        ],
    }
    m4 = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "tu_3",
                "is_error": True,
                "content": PYTEST_TRACEBACK,
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    t2 = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "stream": True, "tools": tools, "system": system, "messages": [m0, m1, m2_no_cc, m3, m4]}

    # Turn 3: Pure append — edits src/auth.py (flags m2's read_file(src/auth.py) as edited_file)
    m4_no_cc = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_3", "is_error": True, "content": PYTEST_TRACEBACK}
        ],
    }
    m5 = {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "tu_4",
                "name": "edit_file",
                "input": {"file_path": "src/auth.py", "old_str": "<= int(time.time())", "new_str": "+ 30 < int(time.time())"},
            },
            {
                "type": "tool_use",
                "id": "tu_5",
                "name": "grep_search",
                "input": {"query": "verify_scope"},
            },
        ],
    }
    m6 = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_4", "content": "Successfully updated src/auth.py (21 occurrences)."},
            {"type": "tool_result", "tool_use_id": "tu_5", "content": BULKY_GREP_OUTPUT, "cache_control": {"type": "ephemeral"}},
        ],
    }
    t3 = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "stream": True, "tools": tools, "system": system, "messages": [m0, m1, m2_no_cc, m3, m4_no_cc, m5, m6]}

    # Turn 4: Pure append — re-reads src/auth.py & runs tests (flags superseded_file_read + stale_error_log)
    m6_no_cc = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_4", "content": "Successfully updated src/auth.py (21 occurrences)."},
            {"type": "tool_result", "tool_use_id": "tu_5", "content": BULKY_GREP_OUTPUT},
        ],
    }
    m7 = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "tu_6", "name": "read_file", "input": {"file_path": "src/auth.py"}},
            {"type": "tool_use", "id": "tu_7", "name": "bash", "input": {"command": "pytest tests/test_auth.py"}},
        ],
    }
    m8 = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_6", "content": AUTH_PY_V2},
            {"type": "tool_result", "tool_use_id": "tu_7", "content": "18 passed in 0.89s", "cache_control": {"type": "ephemeral"}},
        ],
    }
    t4 = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "stream": True, "tools": tools, "system": system, "messages": [m0, m1, m2_no_cc, m3, m4_no_cc, m5, m6_no_cc, m7, m8]}

    # Turn 5: NAIVE PRUNING — mutates/truncates Turn 2 error log m4 in-place -> CACHE BREAK!
    m4_pruned = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_3", "is_error": True, "content": "[truncated old error log]"}
        ],
    }
    m8_no_cc = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_6", "content": AUTH_PY_V2},
            {"type": "tool_result", "tool_use_id": "tu_7", "content": "18 passed in 0.89s"},
        ],
    }
    m9 = {"role": "assistant", "content": "All 18 tests now pass after adding the 30s clock skew tolerance."}
    m10 = {"role": "user", "content": "Great, now also check src/server.py for any missing auth checks."}
    t5 = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "stream": False,
        "tools": tools,
        "system": system,
        "messages": [m0, m1, m2_no_cc, m3, m4_pruned, m5, m6_no_cc, m7, m8_no_cc, m9, m10],
    }

    # Turn 6: Pure append after break — re-reads src/auth.py & edits src/server.py -> dead weight > 40%!
    m11 = {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "tu_8", "name": "edit_file", "input": {"file_path": "src/server.py", "old_str": "anon", "new_str": "verified"}},
            {"type": "tool_use", "id": "tu_9", "name": "read_file", "input": {"file_path": "src/auth.py"}},
        ],
    }
    m12 = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_8", "content": "Updated src/server.py."},
            {"type": "tool_result", "tool_use_id": "tu_9", "content": AUTH_PY_V2},
        ],
    }
    t6 = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "stream": False,
        "tools": tools,
        "system": system,
        "messages": [m0, m1, m2_no_cc, m3, m4_pruned, m5, m6_no_cc, m7, m8_no_cc, m9, m10, m11, m12],
    }

    return [t1, t2, t3, t4, t5, t6]


def _build_openai_turns() -> list[dict[str, Any]]:
    tools = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
    ]
    sys_msg = {"role": "system", "content": "You are a coding assistant. Always run tests after editing."}
    u0 = {"role": "user", "content": "Fix the JWT skew check in src/auth.py."}
    a1 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"file_path": "src/auth.py"})}}
        ],
    }
    r1 = {"role": "tool", "tool_call_id": "call_1", "content": AUTH_PY_V1}

    # Turn 1: Cold start
    t1 = {"model": "gpt-4o", "stream": True, "tools": tools, "messages": [sys_msg, u0, a1, r1]}

    # Turn 2: Pure append (runs tests -> failure)
    a2 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest"})}}
        ],
    }
    r2 = {"role": "tool", "tool_call_id": "call_2", "content": PYTEST_TRACEBACK}
    t2 = {"model": "gpt-4o", "stream": True, "tools": tools, "messages": [sys_msg, u0, a1, r1, a2, r2]}

    # Turn 3: Pure append (edits src/auth.py)
    a3 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"file_path": "src/auth.py"})}}
        ],
    }
    r3 = {"role": "tool", "tool_call_id": "call_3", "content": "Applied edit to src/auth.py"}
    t3 = {"model": "gpt-4o", "stream": False, "tools": tools, "messages": [sys_msg, u0, a1, r1, a2, r2, a3, r3]}

    # Turn 4: Cache break — deletes r2 (old traceback) from the middle!
    a4 = {"role": "assistant", "content": "Patch applied."}
    u4 = {"role": "user", "content": "Re-run tests to confirm."}
    t4 = {"model": "gpt-4o", "stream": False, "tools": tools, "messages": [sys_msg, u0, a1, r1, a2, a3, r3, a4, u4]}

    return [t1, t2, t3, t4]


async def run_demo_async(
    provider: str = "both",
    log_path: Path = Path("logs/demo_turns.jsonl"),
    console: Console | None = None,
) -> Path:
    out = console or Console()
    if log_path.exists():
        log_path.unlink()

    mock_upstream = create_mock_upstream()
    upstream_transport = httpx.ASGITransport(app=mock_upstream)
    upstream_client = httpx.AsyncClient(transport=upstream_transport, base_url="http://mock-upstream")

    cfg = ProxyConfig(
        anthropic_upstream="http://mock-upstream",
        openai_upstream="http://mock-upstream",
        log_dir=log_path.parent,
        log_filename=log_path.name,
        print_terminal=True,
    )
    reporter = TelemetryReporter(log_path=log_path, print_terminal=True, console=out)
    observer = ContextObserver(config=cfg, reporter=reporter)
    proxy_app = create_app(config=cfg, observer=observer, http_client=upstream_client)

    proxy_transport = httpx.ASGITransport(app=proxy_app)
    async with httpx.AsyncClient(transport=proxy_transport, base_url="http://local-proxy") as client:
        if provider in ("anthropic", "both"):
            out.rule("[bold cyan]Simulating 6-Turn Anthropic Coding-Agent Session[/bold cyan]")
            for payload in _build_anthropic_turns():
                if payload.get("stream"):
                    async with client.stream(
                        "POST",
                        "/v1/messages",
                        json=payload,
                        headers={"x-api-key": "sk-ant-demo", "anthropic-version": "2023-06-01"},
                    ) as resp:
                        assert resp.status_code == 200
                        async for _ in resp.aiter_bytes():
                            pass
                else:
                    resp = await client.post(
                        "/v1/messages",
                        json=payload,
                        headers={"x-api-key": "sk-ant-demo", "anthropic-version": "2023-06-01"},
                    )
                    assert resp.status_code == 200

        if provider in ("openai", "both"):
            out.rule("[bold magenta]Simulating 4-Turn OpenAI Coding-Agent Session[/bold magenta]")
            for payload in _build_openai_turns():
                if payload.get("stream"):
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        json=payload,
                        headers={"Authorization": "Bearer sk-demo"},
                    ) as resp:
                        assert resp.status_code == 200
                        async for _ in resp.aiter_bytes():
                            pass
                else:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json=payload,
                        headers={"Authorization": "Bearer sk-demo"},
                    )
                    assert resp.status_code == 200

    await upstream_client.aclose()

    out.rule("[bold green]Offline Log Inspector Replay[/bold green]")
    inspect_jsonl_log(log_path, console=out)
    return log_path


def run_demo(
    provider: str = "both",
    log_path: Path = Path("logs/demo_turns.jsonl"),
) -> Path:
    return asyncio.run(run_demo_async(provider=provider, log_path=log_path))
