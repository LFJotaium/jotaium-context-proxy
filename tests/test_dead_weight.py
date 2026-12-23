"""Tests for dead-weight detection and Stage 3 compaction readiness alerts."""

from __future__ import annotations

from context_proxy.config import ProxyConfig
from context_proxy.dead_weight import analyze_dead_weight
from context_proxy.models import DeadWeightCategory
from context_proxy.parsers import parse_anthropic_request
from context_proxy.prefix import analyze_prefix


def test_edited_file_and_superseded_read_and_stale_error():
    cfg = ProxyConfig(
        stale_error_min_tokens=50,
        stale_error_min_age_turns=2,
        stale_tool_min_tokens=150,
        stale_tool_min_age_turns=2,
    )
    big_file_v1 = "\n".join(f"def fn_{i}(x): return x + {i}" for i in range(40))
    big_file_v2 = big_file_v1.replace("return x +", "return x *")
    big_traceback = (
        "Traceback (most recent call last):\n"
        + "\n".join(f'  File "tests/test_x.py", line {i}, in test_f\n    assert False' for i in range(25))
        + "\nAssertionError: FAILED (exit code 1)"
    )

    payload = {
        "model": "claude-sonnet-4-5",
        "system": "Coding agent.",
        "messages": [
            {"role": "user", "content": "Fix bug in src/core.py"},
            # Read core.py (v1) + stable.py (never edited — should stay clean!)
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"file_path": "src/core.py"}},
                    {"type": "tool_use", "id": "t2", "name": "read_file", "input": {"file_path": "src/stable.py"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": big_file_v1}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t2", "content": big_file_v1}],
            },
            # Run tests -> big error traceback
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t3", "name": "bash", "input": {"command": "pytest"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t3", "is_error": True, "content": big_traceback}],
            },
            # Edit src/core.py
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t4", "name": "edit_file", "input": {"file_path": "src/core.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t4", "content": "Edited src/core.py"}],
            },
            # Re-read src/core.py (v2)
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t5", "name": "read_file", "input": {"file_path": "src/core.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t5", "content": big_file_v2}],
            },
            {"role": "assistant", "content": "Tests now pass."},
            {"role": "user", "content": "Done?"},
        ],
    }

    req = parse_anthropic_request(payload)
    prefix = analyze_prefix(None, req, None, cfg)
    dw = analyze_dead_weight(req, prefix, cfg)

    categories = {f.category for f in dw.findings}
    assert DeadWeightCategory.SUPERSEDED_FILE_READ in categories
    assert DeadWeightCategory.STALE_ERROR_LOG in categories

    # Active unedited file src/stable.py should NOT be flagged as dead weight!
    flagged_paths = {f.file_path for f in dw.findings if f.file_path}
    assert "src/core.py" in flagged_paths
    assert "src/stable.py" not in flagged_paths

    # Dead tokens should never exceed total prompt tokens
    assert 0 < dw.dead_weight_tokens < req.total_tokens


def test_edited_file_flagged_even_without_reread():
    cfg = ProxyConfig()
    content = "\n".join(f"line_{i} = {i} * 2" for i in range(60))
    payload = {
        "model": "claude-sonnet-4-5",
        "messages": [
            {"role": "user", "content": "Edit a.py"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"file_path": "a.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
            },
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t2", "name": "edit_file", "input": {"file_path": "a.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "OK"}],
            },
        ],
    }
    req = parse_anthropic_request(payload)
    prefix = analyze_prefix(None, req, None, cfg)
    dw = analyze_dead_weight(req, prefix, cfg)

    assert len(dw.findings) == 1
    assert dw.findings[0].category == DeadWeightCategory.EDITED_FILE
    assert dw.findings[0].file_path == "a.py"
    # Dead weight > 40% of prompt -> compaction recommended!
    assert dw.dead_weight_ratio >= 0.40
    assert dw.compaction_recommended is True


def test_batched_write_file_then_edit_only_flags_edited_file_tokens():
    """When an agent writes 2 files in parallel and later edits 1, only the edited file counts as dead weight."""
    cfg = ProxyConfig()
    file_a = "\n".join(f"def alpha_{i}(): return {i}" for i in range(45))
    file_b = "\n".join(f"def beta_{i}(): return {i}" for i in range(45))

    payload = {
        "model": "claude-sonnet-4-5",
        "messages": [
            {"role": "user", "content": "Create alpha.py and beta.py"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "w1", "name": "write_file", "input": {"Path": "/repo/alpha.py", "Content": file_a}},
                    {"type": "tool_use", "id": "w2", "name": "write_file", "input": {"Path": "/repo/beta.py", "Content": file_b}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "w1", "content": "Created"},
                    {"type": "tool_result", "tool_use_id": "w2", "content": "Created"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "e1", "name": "edit_file", "input": {"Path": "/repo/alpha.py", "Target": "return 0", "Replacement": "return 42"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "e1", "content": "Applied edit"}],
            },
        ],
    }

    req = parse_anthropic_request(payload)
    prefix = analyze_prefix(None, req, None, cfg)
    dw = analyze_dead_weight(req, prefix, cfg)

    assert len(dw.findings) == 1
    assert dw.findings[0].category == DeadWeightCategory.EDITED_FILE
    assert dw.findings[0].file_path == "/repo/alpha.py"
    # Batched unit has BOTH alpha.py and beta.py; dead tokens should be roughly half of that unit, not all of it
    batch_unit_tokens = req.units[1].tokens
    assert 0.35 * batch_unit_tokens < dw.dead_weight_tokens < 0.65 * batch_unit_tokens
