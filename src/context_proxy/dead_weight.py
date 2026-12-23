"""Dead-weight detector for LLM coding-agent prompts.

Flags stale content that accumulates across turns and charges 0.1x prefix rent
while degrading model attention:
  1. `edited_file`: file read in an earlier turn, then edited/written later
  2. `superseded_file_read`: file read multiple times (earlier copies are obsolete)
  3. `stale_error_log`: old failed command outputs / stack traces
  4. `stale_tool_output`: aging bulky search/shell/tool outputs
  5. `duplicate_block`: identical large message blocks repeated in the same prompt
"""

from __future__ import annotations

import os
import re
from collections import defaultdict

from .config import ProxyConfig
from .models import (
    CanonicalRequest,
    DeadWeightCategory,
    DeadWeightFinding,
    DeadWeightSummary,
    PrefixAnalysis,
    PrefixUnit,
    ToolActivity,
    UnitKind,
)
from .tokenizer import count_tokens

_ERROR_SIGNALS_RE = re.compile(
    r"(Traceback \(most recent call last\)|"
    r"\b(?:AssertionError|TypeError|ValueError|SyntaxError|ImportError|KeyError|AttributeError|RuntimeError|ModuleNotFoundError)\b|"
    r"\b(?:FAILED|FAIL:|ERROR:|error\[E\d+\]|Exception:|exit code [1-9]\d*|Exited with status [1-9]\d*|npm ERR!|Command failed)\b|"
    r"=== FAILURES ===|FAILED \(errors=\d+|failures=\d+\))",
    re.IGNORECASE,
)

_INLINE_FILE_RE = re.compile(
    r'(?:<file\s+[^>]*path=["\']([^"\']+)["\']|---\s*File:\s*([^\n]+?)\s*---)',
    re.IGNORECASE,
)


def _norm_path(path: str | None) -> str | None:
    if not path:
        return None
    cleaned = path.strip().strip("\"'")
    if not cleaned:
        return None
    return os.path.normpath(cleaned)


def _activity_tokens(unit: PrefixUnit, act: ToolActivity | None, model: str) -> int:
    """Estimate tokens for one tool activity inside a batched message, capped at unit.tokens."""
    if act is None or len(unit.tool_activities) <= 1:
        return unit.tokens
    payload = act.content_text if act.direction == "result" else act.arguments_raw
    if not payload:
        return min(unit.tokens, 20)
    return min(unit.tokens, count_tokens(payload, model=model))


def _extract_file_events(
    units: list[PrefixUnit],
) -> tuple[
    dict[str, list[tuple[int, ToolActivity | None]]],
    dict[str, list[int]],
]:
    """Return `(snapshots_by_path, writes_by_path)` mapping normalized path -> events.

    `snapshots_by_path` includes both full `read` tool results AND full `write` tool calls
    (e.g., `write_file` carrying the entire file in assistant arguments), since both become
    stale dead weight if the same file is edited or re-read/rewritten later.
    """
    snapshots: dict[str, list[tuple[int, ToolActivity | None]]] = defaultdict(list)
    writes: dict[str, list[int]] = defaultdict(list)

    for u in units:
        if u.kind != UnitKind.MESSAGE:
            continue

        saw_activity_for_unit = False
        for act in u.tool_activities:
            fpath = _norm_path(act.file_path)
            if not fpath:
                continue
            saw_activity_for_unit = True
            if act.direction == "result" and act.operation == "read":
                snapshots[fpath].append((u.index, act))
            elif act.direction == "call" and act.operation == "write":
                snapshots[fpath].append((u.index, act))
                writes[fpath].append(u.index)
            elif act.direction == "call" and act.operation == "edit":
                writes[fpath].append(u.index)

        # Fallback: inline file injections like `<file path="src/auth.py">` in user messages
        if not saw_activity_for_unit and u.role == "user" and u.tokens >= 80:
            m = _INLINE_FILE_RE.search(u.raw_text_for_analysis[:500])
            if m:
                fpath = _norm_path(m.group(1) or m.group(2))
                if fpath:
                    snapshots[fpath].append((u.index, None))

    return snapshots, writes


def _is_error_like(unit: PrefixUnit) -> bool:
    for act in unit.tool_activities:
        if act.direction == "result" and act.is_error:
            return True
    return bool(_ERROR_SIGNALS_RE.search(unit.raw_text_for_analysis))


def _is_tool_result_unit(unit: PrefixUnit) -> bool:
    if unit.role in ("tool", "function"):
        return True
    return any(act.direction == "result" for act in unit.tool_activities)


def analyze_dead_weight(
    req: CanonicalRequest,
    prefix: PrefixAnalysis,
    config: ProxyConfig,
) -> DeadWeightSummary:
    """Scan all units in a prompt and flag dead weight + compaction payoff readiness."""
    units = req.units
    msg_units = [u for u in units if u.kind == UnitKind.MESSAGE]
    total_msgs = len(msg_units)

    findings: list[DeadWeightFinding] = []
    # Track flagged `(unit_index, file_path)` pairs to avoid duplicate alerts on the same snapshot,
    # and cap total attributed dead tokens per unit at `unit.tokens`.
    flagged_unit_paths: set[tuple[int, str | None]] = set()
    flagged_whole_units: set[int] = set()

    def record(finding: DeadWeightFinding, whole_unit: bool = False) -> None:
        key = (finding.unit_index, finding.file_path)
        if key in flagged_unit_paths or finding.unit_index in flagged_whole_units:
            return
        flagged_unit_paths.add(key)
        if whole_unit:
            flagged_whole_units.add(finding.unit_index)
        findings.append(finding)

    snapshots_by_path, writes_by_path = _extract_file_events(units)

    # 1. Superseded file snapshots (same file read or written again in a later turn)
    for fpath, snap_events in snapshots_by_path.items():
        if len(snap_events) > 1:
            latest_idx, _ = snap_events[-1]
            for old_idx, old_act in snap_events[:-1]:
                u = units[old_idx]
                age = (total_msgs - 1 - u.message_index) if u.message_index is not None else 0
                toks = _activity_tokens(u, old_act, req.model)
                record(
                    DeadWeightFinding(
                        category=DeadWeightCategory.SUPERSEDED_FILE_READ,
                        unit_index=u.index,
                        message_index=u.message_index,
                        label=u.label,
                        tokens=toks,
                        age_messages=age,
                        file_path=fpath,
                        superseded_by_unit_index=latest_idx,
                        reason=f"File '{fpath}' was re-read/rewritten later at unit {latest_idx}; this earlier snapshot is obsolete",
                    ),
                    whole_unit=(len(u.tool_activities) <= 1),
                )

    # 2. Edited / overwritten files (file read or written earlier, then edited in a later turn)
    for fpath, snap_events in snapshots_by_path.items():
        write_indices = writes_by_path.get(fpath)
        if not write_indices:
            continue
        latest_write = max(write_indices)
        for s_idx, s_act in snap_events:
            if s_idx < latest_write and (s_idx, fpath) not in flagged_unit_paths:
                u = units[s_idx]
                age = (total_msgs - 1 - u.message_index) if u.message_index is not None else 0
                toks = _activity_tokens(u, s_act, req.model)
                verb = "write" if (s_act and s_act.operation == "write") else "read"
                record(
                    DeadWeightFinding(
                        category=DeadWeightCategory.EDITED_FILE,
                        unit_index=u.index,
                        message_index=u.message_index,
                        label=u.label,
                        tokens=toks,
                        age_messages=age,
                        file_path=fpath,
                        superseded_by_unit_index=latest_write,
                        reason=f"File '{fpath}' was edited later at unit {latest_write}; earlier {verb} snapshot is now stale",
                    ),
                    whole_unit=(len(u.tool_activities) <= 1),
                )

    # 3. Stale error logs & aging bulky tool outputs
    # Age is measured in message turns (approx 2 messages per assistant+tool round-trip)
    min_error_age_msgs = config.stale_error_min_age_turns * 2
    min_tool_age_msgs = config.stale_tool_min_age_turns * 2

    for u in msg_units:
        if u.index in flagged_whole_units:
            continue
        if not _is_tool_result_unit(u):
            continue
        age_msgs = (total_msgs - 1 - u.message_index) if u.message_index is not None else 0

        if (
            u.tokens >= config.stale_error_min_tokens
            and age_msgs >= min_error_age_msgs
            and _is_error_like(u)
        ):
            record(
                DeadWeightFinding(
                    category=DeadWeightCategory.STALE_ERROR_LOG,
                    unit_index=u.index,
                    message_index=u.message_index,
                    label=u.label,
                    tokens=u.tokens,
                    age_messages=age_msgs,
                    reason=(
                        f"Old error/traceback output ({u.tokens} tok, {age_msgs} messages old) "
                        f"still carried in context"
                    ),
                ),
                whole_unit=True,
            )
            continue

        # Skip pure file reads that have NOT been edited/superseded — those are active working set!
        is_active_file_read = any(
            act.direction == "result" and act.operation == "read" and act.file_path
            for act in u.tool_activities
        )
        if (
            not is_active_file_read
            and u.tokens >= config.stale_tool_min_tokens
            and age_msgs >= min_tool_age_msgs
        ):
            record(
                DeadWeightFinding(
                    category=DeadWeightCategory.STALE_TOOL_OUTPUT,
                    unit_index=u.index,
                    message_index=u.message_index,
                    label=u.label,
                    tokens=u.tokens,
                    age_messages=age_msgs,
                    reason=(
                        f"Bulky tool output ({u.tokens} tok, {age_msgs} messages old) "
                        f"likely replaceable with a pointer stub"
                    ),
                ),
                whole_unit=True,
            )

    # 4. Exact duplicate large message blocks
    seen_hashes: dict[str, int] = {}
    for u in msg_units:
        if u.tokens < config.duplicate_min_tokens:
            continue
        if u.block_hash in seen_hashes:
            if u.index not in flagged_whole_units:
                first_idx = seen_hashes[u.block_hash]
                age_msgs = (total_msgs - 1 - u.message_index) if u.message_index is not None else 0
                record(
                    DeadWeightFinding(
                        category=DeadWeightCategory.DUPLICATE_BLOCK,
                        unit_index=u.index,
                        message_index=u.message_index,
                        label=u.label,
                        tokens=u.tokens,
                        age_messages=age_msgs,
                        superseded_by_unit_index=first_idx,
                        reason=f"Exact duplicate of unit {first_idx} ({u.tokens} tok)",
                    ),
                    whole_unit=True,
                )
        else:
            seen_hashes[u.block_hash] = u.index

    # Aggregate dead-weight tokens, capping each unit's total attribution at `unit.tokens`
    per_unit_tokens: dict[int, int] = defaultdict(int)
    by_category: dict[str, int] = defaultdict(int)
    for f in findings:
        unit_cap = units[f.unit_index].tokens
        remaining = max(0, unit_cap - per_unit_tokens[f.unit_index])
        credited = min(f.tokens, remaining)
        per_unit_tokens[f.unit_index] += credited
        by_category[f.category.value] += credited

    dead_tokens = sum(per_unit_tokens.values())

    dead_ratio = dead_tokens / req.total_tokens if req.total_tokens > 0 else 0.0
    ongoing_rent = dead_tokens * config.cache_discount_multiplier

    # Stage 3 Compaction Readiness Preview (math check)
    compaction_reasons: list[str] = []
    if dead_ratio >= config.compaction_dead_ratio_threshold:
        compaction_reasons.append(
            f"Dead weight ({dead_ratio:.0%}) >= {config.compaction_dead_ratio_threshold:.0%} threshold"
        )
    if (
        dead_tokens > 0
        and prefix.ttl_remaining_seconds is not None
        and prefix.ttl_remaining_seconds <= config.ttl_warning_remaining_seconds
    ):
        compaction_reasons.append(
            f"Cache TTL nearly expired ({prefix.ttl_remaining_seconds:.0f}s left) with {dead_tokens:,} dead tokens"
        )
    if dead_tokens > 0 and prefix.ttl_expired:
        compaction_reasons.append(
            f"Cache TTL already expired — free compaction opportunity to reclaim {dead_tokens:,} dead tokens"
        )

    return DeadWeightSummary(
        findings=sorted(findings, key=lambda f: f.unit_index),
        dead_weight_tokens=dead_tokens,
        dead_weight_ratio=round(dead_ratio, 4),
        by_category_tokens=dict(by_category),
        ongoing_rent_per_turn_tokens=round(ongoing_rent, 1),
        compaction_recommended=bool(compaction_reasons),
        compaction_reasons=compaction_reasons,
    )
