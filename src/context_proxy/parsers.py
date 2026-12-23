"""Parsers for Anthropic Messages and OpenAI Chat Completions requests & responses.

Normalizes provider-specific JSON payloads into a `CanonicalRequest` with
byte-exact per-unit hashes, rolling prefix hashes, and structured tool activity.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .models import (
    CanonicalRequest,
    PrefixUnit,
    ProviderFormat,
    ProviderUsage,
    ToolActivity,
    UnitKind,
)
from .tokenizer import count_tokens_cached

# Common coding-agent tool name classifications
_READ_TOOLS = {
    "read",
    "read_file",
    "view_file",
    "open_file",
    "get_file",
    "cat",
    "show_file",
    "file_read",
    "read_notebook",
    "view_file_outline",
    "view_code_item",
}
_EDIT_TOOLS = {
    "edit",
    "edit_file",
    "multi_edit",
    "multiedit",
    "replace_file_content",
    "multi_replace_file_content",
    "str_replace",
    "str_replace_editor",
    "str_replace_based_edit_tool",
    "patch",
    "apply_patch",
    "apply_diff",
    "update_file",
    "modify_file",
}
_WRITE_TOOLS = {
    "write",
    "write_file",
    "write_to_file",
    "create_file",
    "save_file",
    "file_write",
}
_SHELL_TOOLS = {
    "bash",
    "shell",
    "run_command",
    "execute_command",
    "terminal",
    "exec",
    "run_shell",
    "sh",
}
_SEARCH_TOOLS = {
    "grep",
    "grep_search",
    "ripgrep",
    "rg",
    "find",
    "find_by_name",
    "glob",
    "search",
    "list_dir",
    "ls",
    "codebase_search",
}

_PATH_ARG_KEYS_LOWER = {
    "file_path",
    "path",
    "filepath",
    "filename",
    "target_file",
    "targetfile",
    "absolutepath",
    "file",
}

_INLINE_FILE_RE = re.compile(
    r'(?:<file\s+[^>]*path=["\']([^"\']+)["\']|---\s*File:\s*([^\n]+?)\s*---)',
    re.IGNORECASE,
)
_CAT_CMD_RE = re.compile(r"^\s*(?:cat|head|tail|sed\s+-n\s+['\"]?\d+,\d+p['\"]?)\s+([^\s|;&><]+)")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_cache_control(obj: Any) -> tuple[Any, bool]:
    """Return a copy with Anthropic `cache_control` metadata removed, plus whether any was found.

    Removing rolling `cache_control` markers before content hashing avoids false-positive
    prefix breaks when coding agents advance their ephemeral cache breakpoint each turn.
    """
    if isinstance(obj, dict):
        found = "cache_control" in obj
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "cache_control":
                continue
            cv, child_found = _strip_cache_control(v)
            cleaned[k] = cv
            if child_found:
                found = True
        return cleaned, found
    if isinstance(obj, list):
        found = False
        cleaned_list = []
        for item in obj:
            ci, child_found = _strip_cache_control(item)
            cleaned_list.append(ci)
            if child_found:
                found = True
        return cleaned_list, found
    return obj, False


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize preserving original dict key ordering for byte-exact prefix comparison."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _preview(text: str, limit: int = 80) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = item.get("type", "")
                if btype == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif btype == "thinking" and isinstance(item.get("thinking"), str):
                    parts.append(item["thinking"])
                elif btype == "tool_result":
                    parts.append(_extract_text_from_content(item.get("content", "")))
                elif btype == "tool_use":
                    parts.append(json.dumps(item.get("input", {}), ensure_ascii=False))
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _classify_tool(tool_name: str | None, args: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return `(operation, file_path)` for a tool invocation."""
    if not tool_name:
        return None, None

    name_lower = tool_name.strip().lower()
    # Handle MCP namespaced tools like `filesystem__read_file`
    short_name = name_lower.split("__")[-1].split("/")[-1]

    file_path: str | None = None
    for k, val in args.items():
        if k.lower() in _PATH_ARG_KEYS_LOWER and isinstance(val, str) and val.strip():
            file_path = val.strip()
            break

    # Special case: Anthropic text_editor / str_replace_editor uses `command`
    if short_name in ("str_replace_editor", "str_replace_based_edit_tool", "text_editor"):
        cmd = str(args.get("command", "")).lower()
        if cmd == "view":
            return "read", file_path
        if cmd == "create":
            return "write", file_path
        if cmd in ("str_replace", "insert", "undo_edit"):
            return "edit", file_path

    if short_name in _READ_TOOLS or short_name.startswith("read_"):
        return "read", file_path
    if short_name in _EDIT_TOOLS or "edit" in short_name or "patch" in short_name:
        return "edit", file_path
    if short_name in _WRITE_TOOLS or short_name.startswith("write_"):
        return "write", file_path
    if short_name in _SHELL_TOOLS:
        # Check if a shell command is simply `cat <file>`
        cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or "")
        m = _CAT_CMD_RE.match(cmd)
        if m and not file_path:
            return "read", m.group(1).strip("'\"")
        return "shell", file_path
    if short_name in _SEARCH_TOOLS or "search" in short_name or "grep" in short_name:
        return "search", file_path

    return "other", file_path


def _extract_inline_file_path(text: str) -> str | None:
    m = _INLINE_FILE_RE.search(text[:500])
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").strip()


def _format_unit_label(
    kind: UnitKind,
    role: str,
    msg_index: int | None,
    activities: list[ToolActivity],
    text: str,
) -> str:
    if kind == UnitKind.TOOLS:
        return "tools"
    if kind == UnitKind.SYSTEM:
        return "system"

    prefix = f"msg[{msg_index}] {role}"
    if activities:
        parts: list[str] = []
        for act in activities[:3]:
            tname = act.tool_name or "tool"
            tag = "call" if act.direction == "call" else "result"
            if act.file_path:
                parts.append(f"{tag}:{tname}({act.file_path})")
            else:
                parts.append(f"{tag}:{tname}")
        if len(activities) > 3:
            parts.append(f"+{len(activities) - 3} more")
        return f"{prefix} [{', '.join(parts)}]"

    inline_path = _extract_inline_file_path(text)
    if inline_path:
        return f"{prefix} (file:{inline_path})"
    prev = _preview(text, 44)
    return f'{prefix} "{prev}"' if prev else prefix


def _build_units_with_rolling_hashes(
    raw_unit_specs: list[dict[str, Any]],
    model: str,
) -> tuple[list[PrefixUnit], int, int, list[int]]:
    units: list[PrefixUnit] = []
    rolling_hasher = hashlib.sha256()
    total_tokens = 0
    total_bytes = 0
    breakpoints: list[int] = []

    for idx, spec in enumerate(raw_unit_specs):
        cleaned_obj, has_cc = _strip_cache_control(spec["raw_obj"])
        canon_bytes = _canonical_json_bytes(cleaned_obj)
        block_hash = _sha256_bytes(canon_bytes)

        # Length-delimited rolling hash prevents boundary collisions across units
        rolling_hasher.update(f"{idx}:{spec['kind'].value}:{len(canon_bytes)}:".encode("utf-8"))
        rolling_hasher.update(canon_bytes)
        prefix_hash = rolling_hasher.hexdigest()

        tokens = count_tokens_cached(block_hash, canon_bytes.decode("utf-8"), model=model)
        total_tokens += tokens
        total_bytes += len(canon_bytes)
        if has_cc:
            breakpoints.append(idx)

        raw_text: str = spec["raw_text"]
        activities: list[ToolActivity] = spec["activities"]
        label = _format_unit_label(
            kind=spec["kind"],
            role=spec["role"],
            msg_index=spec["message_index"],
            activities=activities,
            text=raw_text,
        )

        units.append(
            PrefixUnit(
                index=idx,
                kind=spec["kind"],
                role=spec["role"],
                message_index=spec["message_index"],
                label=label,
                canonical_bytes_len=len(canon_bytes),
                tokens=tokens,
                block_hash=block_hash,
                prefix_hash=prefix_hash,
                has_cache_control=has_cc,
                text_preview=_preview(raw_text, 90),
                tool_activities=activities,
                raw_text_for_analysis=raw_text,
            )
        )

    return units, total_tokens, total_bytes, breakpoints


def parse_anthropic_request(
    payload: dict[str, Any],
    endpoint: str = "/v1/messages",
    explicit_session_id: str | None = None,
) -> CanonicalRequest:
    """Parse an Anthropic Messages API request body into a `CanonicalRequest`."""
    model = str(payload.get("model", "unknown"))
    stream = bool(payload.get("stream", False))

    unit_specs: list[dict[str, Any]] = []

    # Anthropic prefix order: tools -> system -> messages
    tools = payload.get("tools")
    if tools:
        tool_names = [
            t.get("name", "?") for t in tools if isinstance(t, dict)
        ] if isinstance(tools, list) else []
        unit_specs.append(
            {
                "kind": UnitKind.TOOLS,
                "role": "tools",
                "message_index": None,
                "raw_obj": {"tools": tools},
                "raw_text": f"tools({len(tool_names)}): {', '.join(tool_names[:8])}",
                "activities": [],
            }
        )

    system = payload.get("system")
    if system is not None and system != "" and system != []:
        sys_text = _extract_text_from_content(system)
        unit_specs.append(
            {
                "kind": UnitKind.SYSTEM,
                "role": "system",
                "message_index": None,
                "raw_obj": {"system": system},
                "raw_text": sys_text,
                "activities": [],
            }
        )

    # Track tool_use calls by id so tool_result blocks inherit tool name & file path
    call_lookup: dict[str, ToolActivity] = {}

    messages = payload.get("messages") or []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "unknown"))
        content = msg.get("content", "")
        raw_text = _extract_text_from_content(content)
        activities: list[ToolActivity] = []

        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_use":
                    tc_id = str(block.get("id", "")) or None
                    tname = str(block.get("name", "")) or None
                    args = block.get("input") if isinstance(block.get("input"), dict) else {}
                    op, fpath = _classify_tool(tname, args)
                    act = ToolActivity(
                        tool_call_id=tc_id,
                        tool_name=tname,
                        direction="call",
                        arguments_raw=json.dumps(args, ensure_ascii=False),
                        arguments_parsed=args,
                        file_path=fpath,
                        operation=op,
                    )
                    activities.append(act)
                    if tc_id:
                        call_lookup[tc_id] = act
                elif btype == "tool_result":
                    tc_id = str(block.get("tool_use_id", "")) or None
                    origin = call_lookup.get(tc_id) if tc_id else None
                    res_text = _extract_text_from_content(block.get("content", ""))
                    fpath = origin.file_path if origin else _extract_inline_file_path(res_text)
                    act = ToolActivity(
                        tool_call_id=tc_id,
                        tool_name=origin.tool_name if origin else None,
                        direction="result",
                        content_text=res_text,
                        is_error=bool(block.get("is_error", False)),
                        file_path=fpath,
                        operation=origin.operation if origin else None,
                    )
                    activities.append(act)

        unit_specs.append(
            {
                "kind": UnitKind.MESSAGE,
                "role": role,
                "message_index": msg_idx,
                "raw_obj": msg,
                "raw_text": raw_text,
                "activities": activities,
            }
        )

    units, total_tokens, total_bytes, breakpoints = _build_units_with_rolling_hashes(
        unit_specs, model=model
    )

    system_hash = next((u.block_hash for u in units if u.kind == UnitKind.SYSTEM), None)
    first_user_hash = next(
        (u.block_hash for u in units if u.kind == UnitKind.MESSAGE and u.role == "user"),
        None,
    )

    return CanonicalRequest(
        provider=ProviderFormat.ANTHROPIC,
        endpoint=endpoint,
        model=model,
        stream=stream,
        units=units,
        total_tokens=total_tokens,
        total_bytes=total_bytes,
        first_user_hash=first_user_hash,
        system_hash=system_hash,
        explicit_session_id=explicit_session_id,
        cache_control_breakpoints=breakpoints,
    )


def parse_openai_request(
    payload: dict[str, Any],
    endpoint: str = "/v1/chat/completions",
    explicit_session_id: str | None = None,
) -> CanonicalRequest:
    """Parse an OpenAI Chat Completions request body into a `CanonicalRequest`."""
    model = str(payload.get("model", "unknown"))
    stream = bool(payload.get("stream", False))

    unit_specs: list[dict[str, Any]] = []

    tools = payload.get("tools") or payload.get("functions")
    if tools:
        tool_names: list[str] = []
        if isinstance(tools, list):
            for t in tools:
                if isinstance(t, dict):
                    fn = t.get("function")
                    if isinstance(fn, dict) and fn.get("name"):
                        tool_names.append(str(fn["name"]))
                    elif t.get("name"):
                        tool_names.append(str(t["name"]))
        unit_specs.append(
            {
                "kind": UnitKind.TOOLS,
                "role": "tools",
                "message_index": None,
                "raw_obj": {"tools": tools},
                "raw_text": f"tools({len(tool_names)}): {', '.join(tool_names[:8])}",
                "activities": [],
            }
        )

    call_lookup: dict[str, ToolActivity] = {}
    messages = payload.get("messages") or []

    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "unknown"))
        content = msg.get("content", "")
        raw_text = _extract_text_from_content(content)
        activities: list[ToolActivity] = []

        # Assistant tool_calls
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id", "")) or None
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tname = str(fn.get("name", "")) or None
                args_raw = fn.get("arguments", "")
                if isinstance(args_raw, dict):
                    args_parsed = args_raw
                    args_str = json.dumps(args_raw, ensure_ascii=False)
                else:
                    args_str = str(args_raw or "")
                    try:
                        parsed = json.loads(args_str) if args_str else {}
                        args_parsed = parsed if isinstance(parsed, dict) else {}
                    except json.JSONDecodeError:
                        args_parsed = {}
                op, fpath = _classify_tool(tname, args_parsed)
                act = ToolActivity(
                    tool_call_id=tc_id,
                    tool_name=tname,
                    direction="call",
                    arguments_raw=args_str,
                    arguments_parsed=args_parsed,
                    file_path=fpath,
                    operation=op,
                )
                activities.append(act)
                if tc_id:
                    call_lookup[tc_id] = act

        # Tool result message
        if role in ("tool", "function"):
            tc_id = str(msg.get("tool_call_id", "")) or None
            origin = call_lookup.get(tc_id) if tc_id else None
            tname = origin.tool_name if origin else (str(msg.get("name", "")) or None)
            fpath = origin.file_path if origin else _extract_inline_file_path(raw_text)
            act = ToolActivity(
                tool_call_id=tc_id,
                tool_name=tname,
                direction="result",
                content_text=raw_text,
                is_error=False,
                file_path=fpath,
                operation=origin.operation if origin else None,
            )
            activities.append(act)

        kind = UnitKind.SYSTEM if role in ("system", "developer") and msg_idx == 0 else UnitKind.MESSAGE
        unit_specs.append(
            {
                "kind": kind,
                "role": role,
                "message_index": msg_idx,
                "raw_obj": msg,
                "raw_text": raw_text,
                "activities": activities,
            }
        )

    units, total_tokens, total_bytes, breakpoints = _build_units_with_rolling_hashes(
        unit_specs, model=model
    )

    system_hash = next(
        (u.block_hash for u in units if u.role in ("system", "developer")),
        None,
    )
    first_user_hash = next(
        (u.block_hash for u in units if u.role == "user"),
        None,
    )

    return CanonicalRequest(
        provider=ProviderFormat.OPENAI,
        endpoint=endpoint,
        model=model,
        stream=stream,
        units=units,
        total_tokens=total_tokens,
        total_bytes=total_bytes,
        first_user_hash=first_user_hash,
        system_hash=system_hash,
        explicit_session_id=explicit_session_id,
        cache_control_breakpoints=breakpoints,
    )


def parse_request(
    provider: ProviderFormat,
    payload: dict[str, Any],
    endpoint: str,
    explicit_session_id: str | None = None,
) -> CanonicalRequest:
    if provider == ProviderFormat.ANTHROPIC:
        return parse_anthropic_request(payload, endpoint=endpoint, explicit_session_id=explicit_session_id)
    return parse_openai_request(payload, endpoint=endpoint, explicit_session_id=explicit_session_id)


def parse_usage_from_json(provider: ProviderFormat, data: dict[str, Any]) -> ProviderUsage | None:
    """Extract ground-truth cache & token usage from a non-streaming JSON response."""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None

    if provider == ProviderFormat.ANTHROPIC:
        return ProviderUsage(
            input_tokens=usage.get("input_tokens"),
            cache_read_input_tokens=usage.get("cache_read_input_tokens", 0),
            cache_creation_input_tokens=usage.get("cache_creation_input_tokens", 0),
            output_tokens=usage.get("output_tokens"),
            raw_usage=usage,
        )

    # OpenAI Chat Completions format
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached = prompt_details.get("cached_tokens", 0) if isinstance(prompt_details, dict) else 0
    prompt_tokens = usage.get("prompt_tokens")
    uncached_input = (
        max(0, prompt_tokens - cached) if isinstance(prompt_tokens, int) else None
    )
    return ProviderUsage(
        input_tokens=uncached_input,
        cache_read_input_tokens=cached,
        cache_creation_input_tokens=0,
        output_tokens=usage.get("completion_tokens"),
        raw_usage=usage,
    )


class SSEUsageTap:
    """Lightweight incremental SSE parser that extracts usage without buffering the stream."""

    def __init__(self, provider: ProviderFormat) -> None:
        self.provider = provider
        self._buf = ""
        self._input_tokens: int | None = None
        self._cache_read: int | None = None
        self._cache_creation: int | None = None
        self._output_tokens: int | None = None
        self._raw: dict[str, Any] = {}

    def feed(self, chunk: bytes) -> None:
        try:
            text = chunk.decode("utf-8", errors="ignore")
        except Exception:
            return
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                self._handle_event(event)

    def _handle_event(self, event: dict[str, Any]) -> None:
        if self.provider == ProviderFormat.ANTHROPIC:
            etype = event.get("type")
            if etype == "message_start":
                msg = event.get("message") or {}
                usage = msg.get("usage")
                if isinstance(usage, dict):
                    self._raw.update(usage)
                    if "input_tokens" in usage:
                        self._input_tokens = usage["input_tokens"]
                    if "cache_read_input_tokens" in usage:
                        self._cache_read = usage["cache_read_input_tokens"]
                    if "cache_creation_input_tokens" in usage:
                        self._cache_creation = usage["cache_creation_input_tokens"]
                    if "output_tokens" in usage:
                        self._output_tokens = usage["output_tokens"]
            elif etype == "message_delta":
                usage = event.get("usage")
                if isinstance(usage, dict):
                    self._raw.update(usage)
                    if "output_tokens" in usage:
                        self._output_tokens = usage["output_tokens"]
                    if "input_tokens" in usage:
                        self._input_tokens = usage["input_tokens"]
                    if "cache_read_input_tokens" in usage:
                        self._cache_read = usage["cache_read_input_tokens"]
        else:
            usage = event.get("usage")
            if isinstance(usage, dict):
                parsed = parse_usage_from_json(ProviderFormat.OPENAI, {"usage": usage})
                if parsed:
                    self._input_tokens = parsed.input_tokens
                    self._cache_read = parsed.cache_read_input_tokens
                    self._cache_creation = parsed.cache_creation_input_tokens
                    self._output_tokens = parsed.output_tokens
                    self._raw.update(usage)

    def finalize(self) -> ProviderUsage | None:
        if self._buf.strip():
            self.feed(b"\n")
        if (
            self._input_tokens is None
            and self._cache_read is None
            and self._output_tokens is None
        ):
            return None
        return ProviderUsage(
            input_tokens=self._input_tokens,
            cache_read_input_tokens=self._cache_read or 0,
            cache_creation_input_tokens=self._cache_creation or 0,
            output_tokens=self._output_tokens,
            raw_usage=self._raw,
        )
