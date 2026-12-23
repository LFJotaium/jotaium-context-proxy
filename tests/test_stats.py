"""Tests for PostInvocation zero-token scorecard hook and per-prompt stats ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from context_proxy.demo import AUTH_PY_V1
from context_proxy.hooks import handle_post_invocation, handle_post_tool_use
from context_proxy.stats import analyze_conversation_ledger, write_html_dashboard


@pytest.fixture(autouse=True)
def _isolate_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_PROXY_HOOK_LOG", str(tmp_path / "test_hook_telemetry.jsonl"))


def test_post_invocation_inline_scorecard_and_dedupe(tmp_path: Path):
    src_file = tmp_path / "score.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    art_dir = tmp_path / "art"

    ev = {
        "conversationId": "conv-score",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 2,
        "toolCall": {"id": "s1", "name": "read_file", "args": {"Path": str(src_file)}},
    }
    assert handle_post_tool_use(ev) == {}
    assert "overwriteResult" in handle_post_tool_use({**ev, "stepIdx": 4})

    res = handle_post_invocation({"conversationId": "conv-score", "artifactDirectoryPath": str(art_dir)})
    assert set(res.keys()) == {"injectSteps", "terminationBehavior"}
    sm = res["injectSteps"][0]["systemMessage"]
    assert sm["systemMessage"] == ""
    md = sm["metadata"]["user_markdown"]
    assert "Supposed to read" in md
    assert "Actually read" in md
    assert "score.py" in md

    # Second PostInvocation without new savings -> {}
    assert handle_post_invocation({"conversationId": "conv-score", "artifactDirectoryPath": str(art_dir)}) == {}


def test_stats_ledger_and_html_dashboard(tmp_path: Path):
    conv = tmp_path / "abc12345-test"
    logs = conv / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nRead auth.py\n</USER_REQUEST>"},
        {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-flash", "input_tokens": 20000, "cache_read_tokens": 0, "output_tokens": 100},
        {"step_index": 2, "type": "GENERIC", "content": "Showing lines 1-400"},
        {"step_index": 3, "type": "USER_INPUT", "content": "<USER_REQUEST>\nRead auth.py again\n</USER_REQUEST>"},
        {"step_index": 4, "type": "GENERIC", "content": '<PATCH path="auth.py" base="v1" status="unchanged"/>\n[context-proxy saved ~4,000 tok; file unchanged]'},
        {"step_index": 5, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-flash", "input_tokens": 2000, "cache_read_tokens": 20000, "output_tokens": 80},
    ]
    (logs / "transcript_full.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    lg = analyze_conversation_ledger(conv)
    assert lg is not None
    assert len(lg.rows) == 2
    assert lg.rows[0].saved_tokens == 0
    assert lg.rows[1].saved_tokens > 3500
    assert lg.total_supposed > lg.total_actually_read

    html_path = write_html_dashboard([lg], tmp_path / "dash.html")
    assert html_path.is_file()
    assert "Supposed to Read" in html_path.read_text(encoding="utf-8")


def test_stats_ledger_tracks_compact_checkpoint_savings(tmp_path: Path):
    conv = tmp_path / "compact1-test"
    logs = conv / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nBefore compact\n</USER_REQUEST>"},
        {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-neon", "input_tokens": 2000, "cache_read_tokens": 368000, "output_tokens": 100},
        {"step_index": 2, "type": "USER_INPUT", "content": "<USER_REQUEST>\n/compact\n</USER_REQUEST>"},
        {"step_index": 3, "type": "CHECKPOINT", "input_tokens": 3000, "cache_read_tokens": 367000, "output_tokens": 4500},
        {"step_index": 4, "type": "USER_INPUT", "content": "<USER_REQUEST>\nAfter compact\n</USER_REQUEST>"},
        {"step_index": 5, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-neon", "input_tokens": 45000, "cache_read_tokens": 0, "output_tokens": 200},
        {"step_index": 6, "type": "PLANNER_RESPONSE", "status": "DONE", "model": "gemini-neon", "input_tokens": 2000, "cache_read_tokens": 45000, "output_tokens": 150},
    ]
    (logs / "transcript_full.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    lg = analyze_conversation_ledger(conv)
    assert lg is not None
    assert len(lg.rows) == 2
    # Shed = 370,000 - 45,000 = 325,000 per call across 2 calls = 650,000 saved
    assert lg.rows[1].compact_saved_tokens == 650_000
    assert lg.rows[1].saved_tokens == 650_000
    assert lg.rows[1].actually_read == 92_000
    assert lg.rows[1].supposed_to_read == 742_000
    assert lg.total_compact_saved == 650_000
    assert any("/compact" in ev for ev in lg.rows[1].hook_events)
