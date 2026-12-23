"""Tests for Antigravity lifecycle hooks (`PostToolUse` & `PreInvocation`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from context_proxy.demo import AUTH_PY_V1
from context_proxy.hooks import (
    MAX_STUB_STEP_DISTANCE,
    handle_post_tool_use,
    handle_pre_invocation,
)


@pytest.fixture(autouse=True)
def _isolate_hook_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep pytest runs from polluting the real production hook_telemetry.jsonl."""
    monkeypatch.setenv("CONTEXT_PROXY_HOOK_LOG", str(tmp_path / "test_hook_telemetry.jsonl"))


def test_post_tool_use_read_file_unchanged_and_patched(tmp_path: Path):
    src_file = tmp_path / "auth.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    art_dir = tmp_path / "artifacts"

    base_event = {
        "conversationId": "conv-test-1",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 3,
        "toolCall": {"id": "t1", "name": "read_file", "args": {"Path": str(src_file)}},
    }

    # 1. First read -> returns {} (full file allowed into context)
    assert handle_post_tool_use(base_event) == {}

    # 2. Second identical read -> 1-line unchanged <PATCH> stub!
    r2 = handle_post_tool_use({**base_event, "stepIdx": 7})
    assert "overwriteResult" in r2
    assert 'status="unchanged"' in r2["overwriteResult"]
    assert "context-proxy saved" in r2["overwriteResult"]
    assert "If exact line context is needed or an edit fails, read " in r2["overwriteResult"]
    assert " for the full file." in r2["overwriteResult"]

    # 3. Reading the hook's own archived snapshot file is ALWAYS whitelisted (never intercepted!)
    snap_files = list((art_dir / "scratch" / "context_proxy_hooks" / "snapshots").rglob("*.txt"))
    assert len(snap_files) == 1
    snap_event = {
        "conversationId": "conv-test-1",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 9,
        "toolCall": {"id": "t_snap", "name": "read_file", "args": {"Path": str(snap_files[0])}},
    }
    assert handle_post_tool_use(snap_event) == {}
    assert handle_post_tool_use({**snap_event, "stepIdx": 10}) == {}

    # 4. Localized 1-function edit on disk, then re-read -> compact unified <PATCH> diff!
    edited = AUTH_PY_V1.replace(
        "if claims.expires_at <= int(time.time()):\n        return False  # BUG: off-by-one skew check on scope 1\n",
        "if claims.expires_at + 30 < int(time.time()):\n        return False  # Fixed 30s grace on scope 1\n",
    )
    src_file.write_text(edited, encoding="utf-8")
    r3 = handle_post_tool_use({**base_event, "stepIdx": 11})
    assert "overwriteResult" in r3
    assert '<PATCH path="' in r3["overwriteResult"]
    assert 'base="v1" rev="v2"' in r3["overwriteResult"]


def test_post_compact_amnesia_bug_resets_tracked_files(tmp_path: Path):
    """After `/compact` drops prompt tokens sharply, re-reading a previously seen file must return full contents."""
    src_file = tmp_path / "auth.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    art_dir = tmp_path / "artifacts"
    transcript = tmp_path / "transcript.jsonl"

    # Pre-compaction transcript at 120K tokens
    pre_rows = [
        {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-12-23T18:00:00Z", "input_tokens": 5000, "cache_read_tokens": 115000, "tool_calls": []},
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in pre_rows) + "\n", encoding="utf-8")

    read_ev = {
        "conversationId": "conv-compact",
        "artifactDirectoryPath": str(art_dir),
        "transcriptPath": str(transcript),
        "stepIdx": 2,
        "toolCall": {"id": "r1", "name": "read_file", "args": {"Path": str(src_file)}},
    }
    # First read pins v1 and records last_total_tokens=120,000
    assert handle_post_tool_use(read_ev) == {}
    # Second read before /compact -> stubbed
    assert "overwriteResult" in handle_post_tool_use({**read_ev, "stepIdx": 4})

    # Now user runs `/compact` -> prompt tokens drop sharply from 120,000 -> 28,000!
    post_rows = pre_rows + [
        {"step_index": 5, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-12-23T18:02:00Z", "input_tokens": 28000, "cache_read_tokens": 0, "tool_calls": []},
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in post_rows) + "\n", encoding="utf-8")

    # Next read_file MUST detect compaction, clear tracked v1 state, and return {} (full file)!
    after_compact = handle_post_tool_use({**read_ev, "stepIdx": 6})
    assert after_compact == {}


def test_line_range_reads_do_not_collide(tmp_path: Path):
    """Reading lines 1-45 then lines 46-90 of the same file must never return `status=unchanged`."""
    src_file = tmp_path / "big.py"
    src_file.write_text("\n".join(f"def fn_{i}(x): return x + {i}  # padding line" for i in range(1, 120)), encoding="utf-8")
    art_dir = tmp_path / "artifacts"

    ev_first_half = {
        "conversationId": "conv-ranges",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 2,
        "toolCall": {"id": "r1", "name": "read_file", "args": {"Path": str(src_file), "StartLine": 1, "EndLine": 45}},
    }
    ev_second_half = {
        "conversationId": "conv-ranges",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 4,
        "toolCall": {"id": "r2", "name": "read_file", "args": {"Path": str(src_file), "StartLine": 46, "EndLine": 90}},
    }

    assert handle_post_tool_use(ev_first_half) == {}
    # Different range -> MUST pass through untouched!
    assert handle_post_tool_use(ev_second_half) == {}
    # Re-reading the exact same range (1-45) -> stubbed!
    repeat = handle_post_tool_use({**ev_first_half, "stepIdx": 6})
    assert "overwriteResult" in repeat
    assert 'status="unchanged"' in repeat["overwriteResult"]


def test_post_tool_use_run_command_trims_bulky_output(tmp_path: Path):
    art_dir = tmp_path / "artifacts"
    transcript_full = tmp_path / "transcript_full.jsonl"
    transcript_compact = tmp_path / "transcript.jsonl"
    transcript_compact.write_text("", encoding="utf-8")

    big_stdout = "\n".join(f"test_case_{i:03d}: PASSED in 0.0{i % 9}s — verbose fixture detail xyz" for i in range(1, 220))
    transcript_full.write_text(
        json.dumps({"step_index": 12, "type": "GENERIC", "content": big_stdout}) + "\n",
        encoding="utf-8",
    )

    res = handle_post_tool_use(
        {
            "conversationId": "conv-cmd",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript_compact),
            "stepIdx": 12,
            "toolCall": {"id": "c1", "name": "run_command", "args": {"CommandLine": "pytest -vv"}},
        }
    )
    assert "overwriteResult" in res
    assert "[SWAPPED:" in res["overwriteResult"]
    assert "test_case_001" in res["overwriteResult"]
    assert "test_case_219" in res["overwriteResult"]
    assert "Middle lines omitted. If the exact error, stack trace, or failing assertion is not visible above, read " in res["overwriteResult"]
    assert " before editing—do not guess." in res["overwriteResult"]
    logs = list((art_dir / "scratch" / "context_proxy_hooks" / "logs").glob("*.txt"))
    assert len(logs) == 1
    assert logs[0].read_text(encoding="utf-8") == big_stdout


def test_pre_invocation_banner_math_matches_total_prompt_and_debounces(tmp_path: Path):
    art_dir = tmp_path / "artifacts"
    transcript = tmp_path / "transcript_full.jsonl"

    # ~20K dead chars (~5K dead tokens) out of 50K total prompt = 10% -> must NOT fire 40% banner!
    small_dead = "x = 1\n" * 3300
    rows_low = []
    for i in range(8):
        row = {
            "step_index": i * 2,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-23T21:00:00Z",
            "input_tokens": 5000,
            "cache_read_tokens": 45000,
            "tool_calls": [],
        }
        if i == 0:
            row["tool_calls"] = [{"name": "write_file", "args": {"Path": "/repo/a.py", "Content": small_dead}}]
        elif i == 5:
            row["tool_calls"] = [{"name": "edit_file", "args": {"Path": "/repo/a.py", "Target": "x = 1", "Replacement": "x = 2"}}]
        rows_low.append(row)
    transcript.write_text("\n".join(json.dumps(r) for r in rows_low) + "\n", encoding="utf-8")

    # 5K / 50K = 10% (< 40%) -> must NOT falsely fire!
    no_alert = handle_pre_invocation(
        {
            "conversationId": "conv-math-low",
            "artifactDirectoryPath": str(art_dir / "low"),
            "transcriptPath": str(transcript),
            "invocationNum": 0,
        }
    )
    assert no_alert == {}

    # Now ~100K dead chars (~25K dead tokens) out of 50K total prompt = 50% (>= 40%) -> MUST fire!
    big_dead = "x = 1\n" * 16500
    rows_low[0]["tool_calls"] = [{"name": "write_file", "args": {"Path": "/repo/a.py", "Content": big_dead}}]
    transcript.write_text("\n".join(json.dumps(r) for r in rows_low) + "\n", encoding="utf-8")

    alert = handle_pre_invocation(
        {
            "conversationId": "conv-math-high",
            "artifactDirectoryPath": str(art_dir / "high"),
            "transcriptPath": str(transcript),
            "invocationNum": 0,
        }
    )
    assert set(alert.keys()) == {"injectSteps", "terminationBehavior"}
    step = alert["injectSteps"][0]["systemMessage"]
    assert step["systemMessage"] == ""
    md = step["metadata"]["user_markdown"]
    assert "50,000 tok" in md
    assert "28,884 tok (58%)" in md
    assert "/compact" in md

    # Second call at same bucket -> debounced!
    assert (
        handle_pre_invocation(
            {
                "conversationId": "conv-math-high",
                "artifactDirectoryPath": str(art_dir / "high"),
                "transcriptPath": str(transcript),
                "invocationNum": 0,
            }
        )
        == {}
    )


def test_installed_hook_binary_cli_roundtrip(tmp_path: Path):
    bin_path = Path(sys.executable).parent / "context-proxy"
    assert bin_path.exists()

    src_file = tmp_path / "cli_test.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    payload = json.dumps(
        {
            "conversationId": "conv-cli",
            "artifactDirectoryPath": str(tmp_path / "art"),
            "stepIdx": 1,
            "toolCall": {"id": "c1", "name": "read_file", "args": {"Path": str(src_file)}},
        }
    )

    p1 = subprocess.run(
        [str(bin_path), "hook", "post-tool-use"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(p1.stdout) == {}

    p2 = subprocess.run(
        [str(bin_path), "hook", "post-tool-use"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    out2 = json.loads(p2.stdout)
    assert "overwriteResult" in out2
    assert 'status="unchanged"' in out2["overwriteResult"]


def test_inline_stub_escape_hatches_grep_search(tmp_path: Path):
    art_dir = tmp_path / "artifacts"
    transcript_full = tmp_path / "transcript_full.jsonl"
    transcript_compact = tmp_path / "transcript.jsonl"
    transcript_compact.write_text("", encoding="utf-8")

    # Single-line/short-line bulky output to also cover the non-line-count branch (>2,400 tok)
    big_single = " ".join(f"match_{i:04d}=value_with_extra_padding" for i in range(1, 400))
    transcript_full.write_text(
        json.dumps({"step_index": 5, "type": "GENERIC", "content": big_single}) + "\n",
        encoding="utf-8",
    )

    res = handle_post_tool_use(
        {
            "conversationId": "conv-grep",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript_compact),
            "stepIdx": 5,
            "toolCall": {"id": "g1", "name": "grep_search", "args": {"Query": "match_"}},
        }
    )
    assert "overwriteResult" in res
    logs = list((art_dir / "scratch" / "context_proxy_hooks" / "logs").glob("*.txt"))
    assert len(logs) == 1
    expected = (
        f"Middle lines omitted. If the exact error, stack trace, or failing assertion "
        f"is not visible above, read {logs[0]} before editing—do not guess."
    )
    assert expected in res["overwriteResult"]


@pytest.mark.parametrize(
    "failure_patch",
    [
        {"error": "target not found in file"},
        {"status": "failed"},
        {"result": {"isError": True, "message": "edit failed"}},
        {"result": "Target not found in auth.py"},
    ],
)
def test_failed_edit_file_evicts_all_tracked_entries(
    tmp_path: Path, failure_patch: dict
):
    src_file = tmp_path / "auth.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    art_dir = tmp_path / "artifacts"
    telemetry_log = tmp_path / "test_hook_telemetry.jsonl"

    read_full = {
        "conversationId": "conv-evict",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 2,
        "toolCall": {"id": "r1", "name": "read_file", "args": {"Path": str(src_file)}},
    }
    read_slice = {
        "conversationId": "conv-evict",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 3,
        "toolCall": {
            "id": "r2",
            "name": "read_file",
            "args": {"Path": str(src_file), "StartLine": 1, "EndLine": 45},
        },
    }

    # Track both full and sliced ranges
    assert handle_post_tool_use(read_full) == {}
    assert handle_post_tool_use(read_slice) == {}
    # Confirm unchanged_stub triggers before edit failure
    assert "overwriteResult" in handle_post_tool_use({**read_full, "stepIdx": 4})

    # Simulate failed edit_file
    edit_fail = {
        "conversationId": "conv-evict",
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": 5,
        "toolCall": {
            "id": "e1",
            "name": "edit_file",
            "args": {"Path": str(src_file), "Target": "nope", "Replacement": "yep"},
        },
        **failure_patch,
    }
    assert handle_post_tool_use(edit_fail) == {}

    # Both tracked entries must have been evicted -> next reads return {} (full content)
    state_path = art_dir / "scratch" / "context_proxy_hooks" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["files"] == {}

    assert handle_post_tool_use({**read_full, "stepIdx": 6}) == {}
    assert handle_post_tool_use({**read_slice, "stepIdx": 7}) == {}

    events = [
        json.loads(line)
        for line in telemetry_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evict_events = [e for e in events if e.get("action") == "edit_failure_evict"]
    assert len(evict_events) == 1
    assert evict_events[0]["evicted_keys"] == 2
    assert evict_events[0]["file"] == str(src_file)


def test_unchanged_stub_expires_after_max_step_distance(tmp_path: Path):
    src_file = tmp_path / "auth.py"
    src_file.write_text(AUTH_PY_V1, encoding="utf-8")
    art_dir = tmp_path / "artifacts"

    base_ev = {
        "conversationId": "conv-refresh",
        "artifactDirectoryPath": str(art_dir),
        "toolCall": {"id": "r1", "name": "read_file", "args": {"Path": str(src_file)}},
    }

    # Initial full read at step 10
    assert handle_post_tool_use({**base_ev, "stepIdx": 10}) == {}

    # Re-read exactly at boundary (10 + MAX_STUB_STEP_DISTANCE) -> still stubbed
    at_boundary = handle_post_tool_use(
        {**base_ev, "stepIdx": 10 + MAX_STUB_STEP_DISTANCE}
    )
    assert "overwriteResult" in at_boundary
    assert 'status="unchanged"' in at_boundary["overwriteResult"]

    # Re-read beyond boundary (10 + MAX_STUB_STEP_DISTANCE + 1) -> fresh full read!
    refresh_step = 10 + MAX_STUB_STEP_DISTANCE + 1
    refreshed = handle_post_tool_use({**base_ev, "stepIdx": refresh_step})
    assert refreshed == {}

    # Recorded step index must have updated, so next nearby re-read is stubbed again
    after_refresh = handle_post_tool_use({**base_ev, "stepIdx": refresh_step + 5})
    assert "overwriteResult" in after_refresh
    assert 'status="unchanged"' in after_refresh["overwriteResult"]


def test_run_command_medium_output_below_threshold_stays_inline(tmp_path: Path):
    """A ~1,600-token command output must stay inline so it never triggers an unnecessary fallback read."""
    art_dir = tmp_path / "artifacts"
    step_out = art_dir / ".system_generated" / "steps" / "18" / "output.txt"
    step_out.parent.mkdir(parents=True)
    # ~1,600 tokens (30 medium lines) — below CMD_SWAP_MIN_TOKENS (2,400)
    medium_stdout = "\n".join(f"line_{i:02d}: " + ("status_ok_payload " * 12) for i in range(1, 31))
    step_out.write_text(medium_stdout, encoding="utf-8")

    res = handle_post_tool_use(
        {
            "conversationId": "conv-cmd-inline",
            "artifactDirectoryPath": str(art_dir),
            "stepIdx": 18,
            "toolCall": {"id": "c_med", "name": "run_command", "args": {"CommandLine": "python3 check.py"}},
        }
    )
    assert res == {}
