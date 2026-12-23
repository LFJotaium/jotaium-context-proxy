"""Stage 2 — Stability Layout + Append-Only `<PATCH>` Patching Engine.

Preserves a byte-identical 0.1x prompt prefix across turns while cutting
redundant full-file tokens:

1. **In-Place Mutation Shielding (Stability Layout)**:
   If the client mutates a previously pinned file in an earlier message (e.g.,
   `<file path="src/auth.py">...</file>` or an earlier `read_file` result),
   Stage 2 restores the frozen baseline bytes at that prefix position so the
   0.1x prefix cache NEVER breaks, and appends a minimal `<PATCH>` unified diff
   at the tail of the prompt.

2. **Append-Only `<PATCH>` Deduplication**:
   When a new turn re-reads or rewrites a file already pinned in the cached
   prefix, Stage 2 replaces the repeated full-file payload with either:
   - `<PATCH path="..." base="vN" status="unchanged"/>` (if byte-identical), or
   - `<PATCH path="..." base="vN" rev="vM">unified diff</PATCH>` (if the diff
     is strictly smaller than `config.stage2_patch_max_ratio` of the full file).

3. **Deterministic Prefix Memoization**:
   Every transformed message is frozen in per-session layout state so future
   turns replay the exact same wire bytes for `messages[0..prev-1]`, guaranteeing
   zero self-inflicted cache breaks.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from .config import ProxyConfig
from .models import (
    ProviderFormat,
    Stage2Action,
    Stage2ActionKind,
    Stage2Summary,
)
from .parsers import _classify_tool, _strip_cache_control
from .tokenizer import count_tokens

PATCH_PROTOCOL_HINT = (
    "\n\n[Context Proxy] Earlier file snapshots remain pinned in the cached prefix. "
    'When a file changes or is re-read, subsequent `<PATCH path="..." base="vN" rev="vM">` '
    'blocks provide the unified diff (or `status="unchanged"`) relative to the prior version.'
)

_XML_FILE_BLOCK_RE = re.compile(
    r'(<file\b[^>]*\bpath=["\']([^"\']+)["\'][^>]*>)(.*?)(</file>)',
    re.DOTALL | re.IGNORECASE,
)

_RANGE_KEYS = (
    "start_line",
    "StartLine",
    "end_line",
    "EndLine",
    "byte_offset",
    "ByteOffset",
    "offset",
    "limit",
    "view_range",
)
_CONTENT_ARG_KEYS = ("Content", "content", "file_text", "text", "new_content")


def _norm_path(path: str) -> str:
    return os.path.normpath(path.strip().strip("\"'"))


def _file_key(path: str, args: dict[str, Any] | None = None) -> tuple[str, str]:
    """Scope file tracking by `(normalized_path, range_tag)` so partial line-slices don't collide."""
    norm = _norm_path(path)
    if not args:
        return norm, "full"
    parts: list[str] = []
    for k in _RANGE_KEYS:
        if k in args and args[k] is not None:
            parts.append(f"{k.lower()}={args[k]}")
    if not parts:
        return norm, "full"
    return norm, ",".join(parts)


def _content_fingerprint(obj: Any) -> str:
    cleaned, _ = _strip_cache_control(obj)
    raw = json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return ""


def _build_unified_patch(
    file_path: str,
    old_text: str,
    new_text: str,
    base_rev: int,
    new_rev: int,
    context_lines: int = 3,
) -> str | None:
    """Build a compact XML-wrapped unified diff between `old_text` and `new_text`.

    Returns `None` early when files are too large/minified or too dissimilar to
    benefit from quadratic `SequenceMatcher` diffing.
    """
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    if max(len(old_lines), len(new_lines)) > 4000:
        return None
    if len(old_lines) <= 2 and max(len(old_text), len(new_text)) > 20_000:
        return None

    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    if sm.quick_ratio() < 0.30:
        return None

    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            n=context_lines,
        )
    )
    # Strip the redundant `--- a/...` and `+++ b/...` headers since path is in the tag
    body_lines = diff_lines[2:] if len(diff_lines) >= 2 else diff_lines
    added = sum(1 for ln in body_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in body_lines if ln.startswith("-") and not ln.startswith("---"))
    body = "".join(body_lines).rstrip("\n")
    return (
        f'<PATCH path="{file_path}" base="v{base_rev}" rev="v{new_rev}" '
        f'delta="+{added}/-{removed}">\n'
        f"{body}\n"
        f"</PATCH>"
    )


def _build_unchanged_stub(file_path: str, rev: int) -> str:
    return f'<PATCH path="{file_path}" base="v{rev}" status="unchanged"/>'


def _copy_cache_control_overlay(raw_msg: dict[str, Any], wire_msg: dict[str, Any]) -> dict[str, Any]:
    """Preserve the client's rolling `cache_control` flags on an otherwise frozen wire message.

    Avoids deep-copying large frozen messages when no `cache_control` markers differ.
    """
    raw_content = raw_msg.get("content")
    wire_content = wire_msg.get("content")
    if not (
        isinstance(raw_content, list)
        and isinstance(wire_content, list)
        and len(raw_content) == len(wire_content)
    ):
        return wire_msg

    needs_update = False
    for r_blk, w_blk in zip(raw_content, wire_content):
        if isinstance(r_blk, dict) and isinstance(w_blk, dict):
            if r_blk.get("cache_control") != w_blk.get("cache_control"):
                needs_update = True
                break
    if not needs_update:
        return wire_msg

    out = dict(wire_msg)
    new_blocks: list[Any] = []
    for r_blk, w_blk in zip(raw_content, wire_content):
        if isinstance(r_blk, dict) and isinstance(w_blk, dict):
            if r_blk.get("cache_control") != w_blk.get("cache_control"):
                nb = dict(w_blk)
                if "cache_control" in r_blk:
                    nb["cache_control"] = r_blk["cache_control"]
                else:
                    nb.pop("cache_control", None)
                new_blocks.append(nb)
            else:
                new_blocks.append(w_blk)
        else:
            new_blocks.append(w_blk)
    out["content"] = new_blocks
    return out


def _inject_protocol_hint_anthropic(system: Any) -> Any:
    if system is None:
        return PATCH_PROTOCOL_HINT.strip()
    if isinstance(system, str):
        if "[Context Proxy]" in system:
            return system
        return system + PATCH_PROTOCOL_HINT
    if isinstance(system, list):
        copied = copy.deepcopy(system)
        for blk in reversed(copied):
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                if "[Context Proxy]" not in blk["text"]:
                    blk["text"] = blk["text"] + PATCH_PROTOCOL_HINT
                return copied
        copied.append({"type": "text", "text": PATCH_PROTOCOL_HINT.strip()})
        return copied
    return system


def _inject_protocol_hint_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not messages:
        return messages
    first = messages[0]
    if first.get("role") in ("system", "developer") and isinstance(first.get("content"), str):
        if "[Context Proxy]" not in first["content"]:
            first["content"] = first["content"] + PATCH_PROTOCOL_HINT
    return messages


def _extract_inline_file_blocks(text: str) -> list[tuple[str, str]]:
    """Return list of `(norm_path, inner_content)` for all `<file path="...">...</file>` blocks."""
    out: list[tuple[str, str]] = []
    for m in _XML_FILE_BLOCK_RE.finditer(text):
        out.append((_norm_path(m.group(2)), m.group(3)))
    return out


def _append_patches_to_tail(
    provider: ProviderFormat,
    messages: list[dict[str, Any]],
    patches: list[str],
) -> None:
    """Append queued `<PATCH>` blocks to the tail of `messages` without breaking role alternation."""
    if not patches:
        return
    patch_block = "\n\n".join(patches)

    if messages and messages[-1].get("role") in ("user", "tool"):
        last = messages[-1]
        content = last.get("content")
        if isinstance(content, str):
            last["content"] = f"{content}\n\n{patch_block}" if content else patch_block
            return
        if isinstance(content, list):
            content.append({"type": "text", "text": patch_block})
            return

    messages.append({"role": "user", "content": patch_block})


@dataclass
class FileVersionState:
    """Version state of one tracked file inside a session's stability layout."""

    path: str
    range_tag: str
    pinned_msg_index: int
    pinned_content: str
    current_content: str
    revision: int = 1


@dataclass
class SessionLayoutState:
    """Frozen prefix layout and file version ledger for one session."""

    session_id: str
    provider: ProviderFormat
    files: dict[tuple[str, str], FileVersionState] = field(default_factory=dict)
    frozen_messages: list[dict[str, Any]] = field(default_factory=list)
    frozen_raw_fingerprints: list[str] = field(default_factory=list)
    # Map tool_call_id -> (operation, file_path, range_tag)
    tool_call_meta: dict[str, tuple[str | None, str | None, str]] = field(default_factory=dict)
    hint_injected: bool = False


class StabilityPatchEngine:
    """Stage 2 rewriter: pins stable files in the prefix and emits append-only `<PATCH>` diffs."""

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self._layouts: dict[str, SessionLayoutState] = {}

    def get_layout(self, session_id: str) -> SessionLayoutState | None:
        return self._layouts.get(session_id)

    def _index_tool_calls(
        self,
        state: SessionLayoutState,
        provider: ProviderFormat,
        messages: list[dict[str, Any]],
    ) -> None:
        """Scan messages to ensure `state.tool_call_meta` knows every tool call's op & file path."""
        for msg in messages:
            if provider == ProviderFormat.ANTHROPIC:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for blk in content:
                    if not isinstance(blk, dict) or blk.get("type") != "tool_use":
                        continue
                    tc_id = str(blk.get("id", ""))
                    if not tc_id or tc_id in state.tool_call_meta:
                        continue
                    args = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                    op, fpath = _classify_tool(blk.get("name"), args)
                    _, rtag = _file_key(fpath, args) if fpath else ("", "full")
                    state.tool_call_meta[tc_id] = (op, _norm_path(fpath) if fpath else None, rtag)
            else:
                tool_calls = msg.get("tool_calls")
                if not isinstance(tool_calls, list):
                    continue
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tc_id = str(tc.get("id", ""))
                    if not tc_id or tc_id in state.tool_call_meta:
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    args_raw = fn.get("arguments", "")
                    try:
                        args = (
                            args_raw
                            if isinstance(args_raw, dict)
                            else json.loads(args_raw) if args_raw else {}
                        )
                        if not isinstance(args, dict):
                            args = {}
                    except json.JSONDecodeError:
                        args = {}
                    op, fpath = _classify_tool(fn.get("name"), args)
                    _, rtag = _file_key(fpath, args) if fpath else ("", "full")
                    state.tool_call_meta[tc_id] = (op, _norm_path(fpath) if fpath else None, rtag)

    def _try_patch_file_content(
        self,
        state: SessionLayoutState,
        key: tuple[str, str],
        new_text: str,
        msg_idx: int,
        model: str,
        actions: list[Stage2Action],
    ) -> tuple[str | None, int, int]:
        """Register or diff a file snapshot.

        Returns `(replacement_text_or_None, patches_delta, stubs_delta)`.
        If `replacement_text_or_None` is None, keep the original full text.
        """
        fpath, rtag = key
        raw_tok = count_tokens(new_text, model=model)
        if raw_tok < self.config.stage2_min_file_tokens:
            return None, 0, 0

        existing = state.files.get(key)
        if existing is None:
            state.files[key] = FileVersionState(
                path=fpath,
                range_tag=rtag,
                pinned_msg_index=msg_idx,
                pinned_content=new_text,
                current_content=new_text,
                revision=1,
            )
            actions.append(
                Stage2Action(
                    kind=Stage2ActionKind.PINNED_FILE,
                    file_path=fpath,
                    message_index=msg_idx,
                    new_rev=1,
                    raw_tokens=raw_tok,
                    rewritten_tokens=raw_tok,
                    tokens_saved=0,
                    detail=f"Pinned stable baseline v1 at msg[{msg_idx}] ({raw_tok:,} tok)",
                )
            )
            return None, 0, 0

        # Case 1: Identical to current tracked version -> tiny 1-line stub!
        if new_text == existing.current_content:
            stub = _build_unchanged_stub(fpath, existing.revision)
            stub_tok = count_tokens(stub, model=model)
            saved = max(0, raw_tok - stub_tok)
            actions.append(
                Stage2Action(
                    kind=Stage2ActionKind.UNCHANGED_STUB,
                    file_path=fpath,
                    message_index=msg_idx,
                    base_rev=existing.revision,
                    new_rev=existing.revision,
                    raw_tokens=raw_tok,
                    rewritten_tokens=stub_tok,
                    tokens_saved=saved,
                    detail=f"Replaced unchanged re-read of '{fpath}' (v{existing.revision}) with 1-line stub (-{saved:,} tok)",
                )
            )
            return stub, 0, 1

        # Case 2: File changed -> compute compact unified diff
        next_rev = existing.revision + 1
        old_rev = existing.revision
        patch_text = _build_unified_patch(
            file_path=fpath,
            old_text=existing.current_content,
            new_text=new_text,
            base_rev=old_rev,
            new_rev=next_rev,
        )
        # Always advance tracked content to latest truth
        existing.current_content = new_text
        existing.revision = next_rev

        if patch_text is None:
            actions.append(
                Stage2Action(
                    kind=Stage2ActionKind.SKIPPED_LARGE_DIFF,
                    file_path=fpath,
                    message_index=msg_idx,
                    base_rev=old_rev,
                    new_rev=next_rev,
                    raw_tokens=raw_tok,
                    rewritten_tokens=raw_tok,
                    tokens_saved=0,
                    detail=f"Kept full '{fpath}' v{next_rev} (diff skipped: too large or dissimilar)",
                )
            )
            return None, 0, 0

        patch_tok = count_tokens(patch_text, model=model)
        ratio = patch_tok / raw_tok if raw_tok > 0 else 1.0

        if ratio <= self.config.stage2_patch_max_ratio and patch_tok < raw_tok:
            saved = raw_tok - patch_tok
            actions.append(
                Stage2Action(
                    kind=Stage2ActionKind.PATCH_DIFF,
                    file_path=fpath,
                    message_index=msg_idx,
                    base_rev=old_rev,
                    new_rev=next_rev,
                    raw_tokens=raw_tok,
                    rewritten_tokens=patch_tok,
                    tokens_saved=saved,
                    detail=f"Compressed '{fpath}' v{old_rev}→v{next_rev} into <PATCH> ({raw_tok:,} → {patch_tok:,} tok, -{saved:,})",
                )
            )
            return patch_text, 1, 0

        actions.append(
            Stage2Action(
                kind=Stage2ActionKind.SKIPPED_LARGE_DIFF,
                file_path=fpath,
                message_index=msg_idx,
                base_rev=old_rev,
                new_rev=next_rev,
                raw_tokens=raw_tok,
                rewritten_tokens=raw_tok,
                tokens_saved=0,
                detail=f"Kept full '{fpath}' v{next_rev} (diff was {ratio:.0%} of file size)",
            )
        )
        return None, 0, 0

    def _detect_and_shield_mutation(
        self,
        state: SessionLayoutState,
        provider: ProviderFormat,
        raw_msg: dict[str, Any],
        msg_idx: int,
        model: str,
        actions: list[Stage2Action],
    ) -> tuple[bool, list[str]]:
        """Check whether an in-place mutated earlier message is a tracked file update.

        If so, compute append-only `<PATCH>` diffs for every changed file in that message
        and return `(True, queued_patches)` so the frozen prefix slot stays untouched!
        """
        queued_patches: list[str] = []
        matched_any_tracked_file = False

        # 1. Check inline `<file path="...">...</file>` blocks in text content
        raw_text = _extract_text(raw_msg.get("content", ""))
        inline_blocks = _extract_inline_file_blocks(raw_text)
        for fpath, new_body in inline_blocks:
            key = (fpath, "full")
            existing = state.files.get(key)
            if existing is None:
                continue
            matched_any_tracked_file = True
            if new_body != existing.current_content:
                old_rev = existing.revision
                next_rev = old_rev + 1
                patch_text = _build_unified_patch(
                    file_path=fpath,
                    old_text=existing.current_content,
                    new_text=new_body,
                    base_rev=old_rev,
                    new_rev=next_rev,
                )
                if patch_text is None:
                    patch_text = (
                        f'<PATCH path="{fpath}" base="v{old_rev}" rev="v{next_rev}" mode="replace">\n'
                        f"{new_body}\n</PATCH>"
                    )
                patch_tok = count_tokens(patch_text, model=model)
                raw_tok = count_tokens(new_body, model=model)
                existing.current_content = new_body
                existing.revision = next_rev
                queued_patches.append(patch_text)
                actions.append(
                    Stage2Action(
                        kind=Stage2ActionKind.SHIELDED_MUTATION,
                        file_path=fpath,
                        message_index=msg_idx,
                        base_rev=old_rev,
                        new_rev=next_rev,
                        raw_tokens=raw_tok,
                        rewritten_tokens=patch_tok,
                        tokens_saved=max(0, raw_tok - patch_tok),
                        detail=(
                            f"Shielded in-place mutation of '{fpath}' at msg[{msg_idx}] "
                            f"(kept v1 pinned; appended v{old_rev}→v{next_rev} <PATCH>)"
                        ),
                    )
                )

        # 2. Check Anthropic `tool_result` read_file mutations
        if provider == ProviderFormat.ANTHROPIC and isinstance(raw_msg.get("content"), list):
            for blk in raw_msg["content"]:
                if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                    continue
                tc_id = str(blk.get("tool_use_id", ""))
                meta = state.tool_call_meta.get(tc_id)
                if not meta or meta[0] != "read" or not meta[1]:
                    continue
                key = (meta[1], meta[2])
                existing = state.files.get(key)
                if existing is None:
                    continue
                matched_any_tracked_file = True
                new_body = _extract_text(blk.get("content", ""))
                if new_body != existing.current_content:
                    old_rev = existing.revision
                    next_rev = old_rev + 1
                    patch_text = _build_unified_patch(
                        file_path=meta[1],
                        old_text=existing.current_content,
                        new_text=new_body,
                        base_rev=old_rev,
                        new_rev=next_rev,
                    )
                    if patch_text is None:
                        patch_text = (
                            f'<PATCH path="{meta[1]}" base="v{old_rev}" rev="v{next_rev}" mode="replace">\n'
                            f"{new_body}\n</PATCH>"
                        )
                    patch_tok = count_tokens(patch_text, model=model)
                    raw_tok = count_tokens(new_body, model=model)
                    existing.current_content = new_body
                    existing.revision = next_rev
                    queued_patches.append(patch_text)
                    actions.append(
                        Stage2Action(
                            kind=Stage2ActionKind.SHIELDED_MUTATION,
                            file_path=meta[1],
                            message_index=msg_idx,
                            base_rev=old_rev,
                            new_rev=next_rev,
                            raw_tokens=raw_tok,
                            rewritten_tokens=patch_tok,
                            tokens_saved=max(0, raw_tok - patch_tok),
                            detail=(
                                f"Shielded in-place read_file mutation of '{meta[1]}' at msg[{msg_idx}] "
                                f"(kept v1 pinned; appended v{old_rev}→v{next_rev} <PATCH>)"
                            ),
                        )
                    )

        # 3. Check OpenAI `role: "tool"` read_file mutations
        if provider == ProviderFormat.OPENAI and raw_msg.get("role") in ("tool", "function"):
            tc_id = str(raw_msg.get("tool_call_id", ""))
            meta = state.tool_call_meta.get(tc_id)
            if meta and meta[0] == "read" and meta[1]:
                key = (meta[1], meta[2])
                existing = state.files.get(key)
                if existing is not None:
                    matched_any_tracked_file = True
                    new_body = _extract_text(raw_msg.get("content", ""))
                    if new_body != existing.current_content:
                        old_rev = existing.revision
                        next_rev = old_rev + 1
                        patch_text = _build_unified_patch(
                            file_path=meta[1],
                            old_text=existing.current_content,
                            new_text=new_body,
                            base_rev=old_rev,
                            new_rev=next_rev,
                        )
                        if patch_text is None:
                            patch_text = (
                                f'<PATCH path="{meta[1]}" base="v{old_rev}" rev="v{next_rev}" mode="replace">\n'
                                f"{new_body}\n</PATCH>"
                            )
                        patch_tok = count_tokens(patch_text, model=model)
                        raw_tok = count_tokens(new_body, model=model)
                        existing.current_content = new_body
                        existing.revision = next_rev
                        queued_patches.append(patch_text)
                        actions.append(
                            Stage2Action(
                                kind=Stage2ActionKind.SHIELDED_MUTATION,
                                file_path=meta[1],
                                message_index=msg_idx,
                                base_rev=old_rev,
                                new_rev=next_rev,
                                raw_tokens=raw_tok,
                                rewritten_tokens=patch_tok,
                                tokens_saved=max(0, raw_tok - patch_tok),
                                detail=(
                                    f"Shielded in-place tool mutation of '{meta[1]}' at msg[{msg_idx}] "
                                    f"(kept v1 pinned; appended v{old_rev}→v{next_rev} <PATCH>)"
                                ),
                            )
                        )

        return matched_any_tracked_file, queued_patches

    def _transform_new_message(
        self,
        state: SessionLayoutState,
        provider: ProviderFormat,
        raw_msg: dict[str, Any],
        msg_idx: int,
        model: str,
        actions: list[Stage2Action],
    ) -> tuple[dict[str, Any], int, int]:
        """Register pinned baselines or compress repeated files in a newly appended message."""
        msg = copy.deepcopy(raw_msg)
        patches_added = 0
        stubs_added = 0

        # 1. Inline `<file path="...">...</file>` blocks inside user/text messages
        if isinstance(msg.get("content"), str) and "<file" in msg["content"].lower():
            def _replace_xml(match: re.Match[str]) -> str:
                nonlocal patches_added, stubs_added
                open_tag, raw_path, body, close_tag = (
                    match.group(1),
                    match.group(2),
                    match.group(3),
                    match.group(4),
                )
                key = (_norm_path(raw_path), "full")
                repl, p_add, s_add = self._try_patch_file_content(
                    state, key, body, msg_idx, model, actions
                )
                patches_added += p_add
                stubs_added += s_add
                if repl is not None:
                    return repl
                return f"{open_tag}{body}{close_tag}"

            msg["content"] = _XML_FILE_BLOCK_RE.sub(_replace_xml, msg["content"])

        # 2. Anthropic content blocks (`tool_result` reads + optional `tool_use` write overwrites)
        if provider == ProviderFormat.ANTHROPIC and isinstance(msg.get("content"), list):
            for blk in msg["content"]:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")

                if btype == "tool_result":
                    tc_id = str(blk.get("tool_use_id", ""))
                    meta = state.tool_call_meta.get(tc_id)
                    if meta and meta[0] == "read" and meta[1]:
                        key = (meta[1], meta[2])
                        body = _extract_text(blk.get("content", ""))
                        repl, p_add, s_add = self._try_patch_file_content(
                            state, key, body, msg_idx, model, actions
                        )
                        patches_added += p_add
                        stubs_added += s_add
                        if repl is not None:
                            blk["content"] = repl

                elif btype == "tool_use" and self.config.stage2_patch_write_calls:
                    tc_id = str(blk.get("id", ""))
                    meta = state.tool_call_meta.get(tc_id)
                    inp = blk.get("input")
                    if meta and meta[0] == "write" and meta[1] and isinstance(inp, dict):
                        content_key = next(
                            (k for k in _CONTENT_ARG_KEYS if isinstance(inp.get(k), str)),
                            None,
                        )
                        if content_key is not None:
                            key = (meta[1], "full")
                            body = inp[content_key]
                            repl, p_add, s_add = self._try_patch_file_content(
                                state, key, body, msg_idx, model, actions
                            )
                            patches_added += p_add
                            stubs_added += s_add
                            if repl is not None:
                                inp[content_key] = repl

        # 3. OpenAI `role: "tool"` reads + `assistant.tool_calls` write overwrites
        if provider == ProviderFormat.OPENAI:
            if msg.get("role") in ("tool", "function") and isinstance(msg.get("content"), str):
                tc_id = str(msg.get("tool_call_id", ""))
                meta = state.tool_call_meta.get(tc_id)
                if meta and meta[0] == "read" and meta[1]:
                    key = (meta[1], meta[2])
                    repl, p_add, s_add = self._try_patch_file_content(
                        state, key, msg["content"], msg_idx, model, actions
                    )
                    patches_added += p_add
                    stubs_added += s_add
                    if repl is not None:
                        msg["content"] = repl

            elif isinstance(msg.get("tool_calls"), list) and self.config.stage2_patch_write_calls:
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    tc_id = str(tc.get("id", ""))
                    meta = state.tool_call_meta.get(tc_id)
                    fn = tc.get("function")
                    if not (meta and meta[0] == "write" and meta[1] and isinstance(fn, dict)):
                        continue
                    raw_args = fn.get("arguments", "")
                    if not isinstance(raw_args, str):
                        continue
                    try:
                        parsed = json.loads(raw_args)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(parsed, dict):
                        continue
                    content_key = next(
                        (k for k in _CONTENT_ARG_KEYS if isinstance(parsed.get(k), str)),
                        None,
                    )
                    if content_key is not None:
                        key = (meta[1], "full")
                        repl, p_add, s_add = self._try_patch_file_content(
                            state, key, parsed[content_key], msg_idx, model, actions
                        )
                        patches_added += p_add
                        stubs_added += s_add
                        if repl is not None:
                            parsed[content_key] = repl
                            fn["arguments"] = json.dumps(parsed, ensure_ascii=False)

        return msg, patches_added, stubs_added

    def rewrite(
        self,
        session_id: str,
        provider: ProviderFormat,
        payload: dict[str, Any],
        raw_prompt_tokens: int | None = None,
    ) -> tuple[dict[str, Any], Stage2Summary]:
        """Rewrite a request payload using Stability Layout + Append-Only `<PATCH>` diffs."""
        model = str(payload.get("model", ""))
        raw_tokens = (
            raw_prompt_tokens
            if raw_prompt_tokens is not None
            else count_tokens(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), model=model)
        )

        state = self._layouts.get(session_id)
        if state is None:
            state = SessionLayoutState(session_id=session_id, provider=provider)
            self._layouts[session_id] = state

        # Shallow copy top-level keys instead of deepcopying megabytes of messages
        out = {k: v for k, v in payload.items() if k != "messages"}
        raw_messages = payload.get("messages") or []
        if not isinstance(raw_messages, list):
            out["messages"] = raw_messages
            return out, Stage2Summary(
                enabled=True,
                raw_prompt_tokens=raw_tokens,
                rewritten_prompt_tokens=raw_tokens,
                files_tracked=len(state.files),
            )

        # Only index newly arrived messages for tool_calls (earlier ones are already indexed)
        index_start = len(state.frozen_messages) if len(raw_messages) >= len(state.frozen_messages) else 0
        self._index_tool_calls(state, provider, raw_messages[index_start:])

        actions: list[Stage2Action] = []
        queued_shield_patches: list[str] = []
        patches_emitted = 0
        stubs_emitted = 0
        mutations_shielded = 0

        # Inject 1-line `<PATCH>` protocol hint stably into system prompt
        if self.config.stage2_inject_protocol_hint:
            if provider == ProviderFormat.ANTHROPIC and "system" in out:
                out["system"] = _inject_protocol_hint_anthropic(out["system"])

        new_wire_messages: list[dict[str, Any]] = []
        new_raw_fps: list[str] = []

        prev_len = len(state.frozen_messages)
        prefix_intact = len(raw_messages) >= prev_len

        if prefix_intact and prev_len > 0:
            # Walk previously sent messages `0 .. prev_len - 1`
            for idx in range(prev_len):
                raw_msg = raw_messages[idx]
                raw_fp = _content_fingerprint(raw_msg)

                if raw_fp == state.frozen_raw_fingerprints[idx]:
                    # Fast path: replay exact frozen wire bytes (preserving rolling cache_control)
                    new_wire_messages.append(
                        _copy_cache_control_overlay(raw_msg, state.frozen_messages[idx])
                    )
                    new_raw_fps.append(raw_fp)
                else:
                    # Client mutated an earlier message in-place! Check if it's a tracked file update.
                    shielded, patches = self._detect_and_shield_mutation(
                        state=state,
                        provider=provider,
                        raw_msg=raw_msg,
                        msg_idx=idx,
                        model=model,
                        actions=actions,
                    )
                    if shielded:
                        # Keep frozen prefix slot byte-identical! Queue diffs for tail!
                        new_wire_messages.append(
                            _copy_cache_control_overlay(raw_msg, state.frozen_messages[idx])
                        )
                        new_raw_fps.append(raw_fp)
                        mutations_shielded += 1
                        if patches:
                            queued_shield_patches.extend(patches)
                            patches_emitted += len(patches)
                    else:
                        # Non-file mutation — accept client's edit cleanly from here
                        transformed, p_add, s_add = self._transform_new_message(
                            state, provider, raw_msg, idx, model, actions
                        )
                        patches_emitted += p_add
                        stubs_emitted += s_add
                        new_wire_messages.append(transformed)
                        new_raw_fps.append(raw_fp)

            tail_start = prev_len
        else:
            # Cold start or client truncated history
            if prev_len > 0:
                state.files.clear()
            tail_start = 0

        # Transform newly appended tail messages
        for idx in range(tail_start, len(raw_messages)):
            raw_msg = raw_messages[idx]
            raw_fp = _content_fingerprint(raw_msg)
            transformed, p_add, s_add = self._transform_new_message(
                state, provider, raw_msg, idx, model, actions
            )
            patches_emitted += p_add
            stubs_emitted += s_add
            new_wire_messages.append(transformed)
            new_raw_fps.append(raw_fp)

        # OpenAI system hint (on msg[0] if role is system/developer)
        if (
            self.config.stage2_inject_protocol_hint
            and provider == ProviderFormat.OPENAI
            and tail_start == 0
            and new_wire_messages
        ):
            _inject_protocol_hint_openai(new_wire_messages)

        # Append any `<PATCH>` blocks generated by shielding in-place mutations
        if queued_shield_patches:
            before_len = len(new_wire_messages)
            _append_patches_to_tail(provider, new_wire_messages, queued_shield_patches)
            if len(new_wire_messages) > before_len:
                new_raw_fps.append("__stage2_synthetic_patch__")

        out["messages"] = new_wire_messages

        # Store frozen message references (already fresh copies for new/mutated tail entries)
        state.frozen_messages = list(new_wire_messages)
        state.frozen_raw_fingerprints = list(new_raw_fps)

        summary = Stage2Summary(
            enabled=True,
            raw_prompt_tokens=raw_tokens,
            rewritten_prompt_tokens=raw_tokens,  # finalized by observer from cached unit hashes
            tokens_saved=0,
            patches_emitted=patches_emitted,
            unchanged_stubs_emitted=stubs_emitted,
            in_place_mutations_shielded=mutations_shielded,
            files_tracked=len(state.files),
            actions=actions,
        )
        return out, summary
