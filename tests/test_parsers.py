"""Tests for Anthropic and OpenAI request/response/SSE parsers."""

from __future__ import annotations

import json

from context_proxy.models import ProviderFormat, UnitKind
from context_proxy.parsers import (
    SSEUsageTap,
    parse_anthropic_request,
    parse_openai_request,
    parse_usage_from_json,
)


def test_anthropic_prefix_order_and_tool_linking():
    payload = {
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
        "system": [{"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "Inspect src/app.py"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"file_path": "src/app.py"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "print('hello')"}
                ],
            },
        ],
    }

    req = parse_anthropic_request(payload)
    assert req.provider == ProviderFormat.ANTHROPIC
    assert [u.kind for u in req.units] == [
        UnitKind.TOOLS,
        UnitKind.SYSTEM,
        UnitKind.MESSAGE,
        UnitKind.MESSAGE,
        UnitKind.MESSAGE,
    ]
    assert req.cache_control_breakpoints == [1]

    # tool_result should inherit tool_name, operation, and file_path from tool_use
    res_unit = req.units[-1]
    assert len(res_unit.tool_activities) == 1
    act = res_unit.tool_activities[0]
    assert act.direction == "result"
    assert act.tool_name == "read_file"
    assert act.operation == "read"
    assert act.file_path == "src/app.py"


def test_anthropic_rolling_cache_control_does_not_alter_content_hash():
    base_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is the file.", "cache_control": {"type": "ephemeral"}}
        ],
    }
    moved_msg = {
        "role": "user",
        "content": [{"type": "text", "text": "Here is the file."}],
    }
    r1 = parse_anthropic_request({"model": "claude-sonnet-4-5", "messages": [base_msg]})
    r2 = parse_anthropic_request({"model": "claude-sonnet-4-5", "messages": [moved_msg]})
    assert r1.units[0].has_cache_control is True
    assert r2.units[0].has_cache_control is False
    assert r1.units[0].block_hash == r2.units[0].block_hash
    assert r1.units[0].prefix_hash == r2.units[0].prefix_hash


def test_openai_tool_calls_and_str_replace_editor_classification():
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "View and edit main.py"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_view",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps({"command": "view", "path": "main.py"}),
                        },
                    },
                    {
                        "id": "call_edit",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps({"command": "str_replace", "path": "main.py"}),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_view", "content": "def main(): pass"},
            {"role": "tool", "tool_call_id": "call_edit", "content": "Replaced successfully"},
        ],
    }

    req = parse_openai_request(payload)
    assert req.provider == ProviderFormat.OPENAI
    assert req.units[0].kind == UnitKind.SYSTEM
    assert req.units[3].tool_activities[0].operation == "read"
    assert req.units[3].tool_activities[0].file_path == "main.py"
    assert req.units[4].tool_activities[0].operation == "edit"
    assert req.units[4].tool_activities[0].file_path == "main.py"


def test_usage_parsing_json_and_sse():
    # Anthropic JSON
    u_ant = parse_usage_from_json(
        ProviderFormat.ANTHROPIC,
        {
            "usage": {
                "input_tokens": 120,
                "cache_read_input_tokens": 2400,
                "cache_creation_input_tokens": 0,
                "output_tokens": 80,
            }
        },
    )
    assert u_ant is not None
    assert u_ant.cache_read_input_tokens == 2400
    assert u_ant.total_input_tokens == 2520

    # OpenAI JSON
    u_oai = parse_usage_from_json(
        ProviderFormat.OPENAI,
        {
            "usage": {
                "prompt_tokens": 3000,
                "completion_tokens": 90,
                "prompt_tokens_details": {"cached_tokens": 2500},
            }
        },
    )
    assert u_oai is not None
    assert u_oai.cache_read_input_tokens == 2500
    assert u_oai.input_tokens == 500
    assert u_oai.output_tokens == 90

    # Anthropic SSE tap
    tap = SSEUsageTap(ProviderFormat.ANTHROPIC)
    tap.feed(
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":50,"cache_read_input_tokens":900}}}\n\n'
    )
    tap.feed(
        b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":77}}\n\n'
    )
    u_sse = tap.finalize()
    assert u_sse is not None
    assert u_sse.input_tokens == 50
    assert u_sse.cache_read_input_tokens == 900
    assert u_sse.output_tokens == 77
