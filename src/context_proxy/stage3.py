"""Stage 3 — Compaction + Deterministic Virtual Memory Swap (`.cache/<filepath>/`).

Triggers a clean prefix rebuild ONLY when the cache economics pay off:
  1. **TTL-Piggyback Compaction (Free Rebuild)**:
     When `seconds_since_prev_turn > cache_ttl_seconds` (cache already expired!)
     or `ttl_remaining_seconds <= ttl_warning_remaining_seconds` (about to expire)
     and reclaimable tokens exceed `stage3_ttl_min_reclaim_tokens`.
  2. **Dead-Weight / Bloat Threshold Compaction**:
     When reclaimable tokens outside the protected recency window exceed
     `compaction_dead_ratio_threshold` (default 40% of prompt) and cooldown turns
     have elapsed.

During compaction:
  - Keeps the last `stage3_keep_recent_messages` messages (default 12 = ~6 turns)
    100% untouched so active model reasoning never breaks.
  - Preserves all user messages and assistant prose reasoning verbatim.
  - Swaps heavy historical tool payloads (old/superseded `read_file` results,
    `write_file` contents, `edit_file` diffs, terminal/search outputs, and bulky
    system notifications) to deterministic paths under `.cache/<session>/<filepath>/`,
    leaving concise 1-line pointer stubs so the agent can pull any item back on demand.
  - Bakes any Stage 2 tracked `<PATCH>` chains into clean latest files under
    `.cache/<session>/baked/<filepath>`.
  - Freezes the compacted prefix back into Stage 2's `SessionLayoutState` so every
    subsequent turn immediately resumes 100% byte-exact 0.1x prefix caching!
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ProxyConfig
from .models import (
    ProviderFormat,
    Stage3Summary,
    Stage3Trigger,
    SwappedItem,
)
from .stage2 import SessionLayoutState, _content_fingerprint, _extract_text, _norm_path
from .tokenizer import count_tokens_cached

_SWAP_MARKER = "[SWAPPED:"
_CONTENT_ARG_KEYS = ("Content", "content", "file_text", "text", "new_content")
_EDIT_PAYLOAD_KEYS = ("Edits", "edits", "Target", "Replacement", "old_str", "new_str", "old_string", "new_string", "patch", "diff")
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_rel_path(file_path: str | None, fallback_dir: str) -> Path:
    """Convert any absolute or relative filepath into a safe deterministic relative path."""
    if not file_path:
        return Path(fallback_dir)
    norm = _norm_path(file_path).lstrip("/\\")
    parts = [p for p in Path(norm).parts if p not in ("", ".", "..", "/")]
    if not parts:
        return Path(fallback_dir)
    # Keep last 4 meaningful path components to stay readable and avoid overly deep paths
    trimmed = parts[-4:]
    safe_parts = [_SAFE_SEGMENT_RE.sub("_", p)[:64] or "_" for p in trimmed]
    return Path(*safe_parts)


def _quick_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _first_meaningful_line(text: str, limit: int = 90) -> str:
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("Created At:", "Completed At:", "Command exited")):
            if "exited with code" in s:
                return s[:limit]
            continue
        return s[:limit]
    return ""


def _extract_exit_hint(text: str) -> str:
    m = re.search(r"Command exited with code (\d+)", text)
    if m:
        return f"exit={m.group(1)}"
    if "FAILED" in text or "Traceback" in text:
        return "had_errors"
    if "passed" in text.lower():
        m2 = re.search(r"(\d+\s+passed[^\n]{0,30})", text, re.IGNORECASE)
        if m2:
            return m2.group(1).strip()
    return ""


@dataclass
class _SwapCandidate:
    """One swappable payload located inside a message outside the protected recency window."""

    msg_idx: int
    block_idx: int | None  # None for OpenAI string message content
    kind: str  # "read_file" | "write_file" | "edit_file" | "tool_output" | "system_message"
    tool_name: str
    file_path: str | None
    arg_key: str | None  # key inside tool_use input / JSON arguments (for write_file / edit_file)
    raw_text: str
    tokens: int


@dataclass
class SessionCompactionState:
    compaction_count: int = 0
    last_compaction_turn: int = 0
    total_tokens_reclaimed: int = 0


class CompactionEngine:
    """Stage 3 Compaction + Deterministic `.cache/` Virtual Memory Swap."""

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self._sessions: dict[str, SessionCompactionState] = {}

    def get_state(self, session_id: str) -> SessionCompactionState:
        st = self._sessions.get(session_id)
        if st is None:
            st = SessionCompactionState()
            self._sessions[session_id] = st
        return st

    def _find_candidates(
        self,
        provider: ProviderFormat,
        messages: list[dict[str, Any]],
        layout: SessionLayoutState,
        model: str,
    ) -> tuple[list[_SwapCandidate], int]:
        """Scan messages outside the protected recency window and return swappable candidates."""
        keep_n = max(2, self.config.stage3_keep_recent_messages)
        cutoff = max(0, len(messages) - keep_n)
        if cutoff == 0:
            return [], 0

        min_tok = self.config.stage3_swap_min_tokens
        candidates: list[_SwapCandidate] = []

        for mi in range(cutoff):
            msg = messages[mi]
            role = str(msg.get("role", ""))
            content = msg.get("content")

            # Preserve normal human user prompts and assistant prose reasoning!
            # Only swap bulky `<SYSTEM_MESSAGE>` notifications if user-wrapped.
            if isinstance(content, str):
                if _SWAP_MARKER in content[:40]:
                    continue

                if role == "user" and content.startswith("<SYSTEM_MESSAGE>"):
                    toks = count_tokens_cached(_quick_hash(content), content, model=model)
                    if toks >= min_tok:
                        candidates.append(
                            _SwapCandidate(
                                msg_idx=mi,
                                block_idx=None,
                                kind="system_message",
                                tool_name="system_message",
                                file_path=None,
                                arg_key=None,
                                raw_text=content,
                                tokens=toks,
                            )
                        )
                elif provider == ProviderFormat.OPENAI and role in ("tool", "function"):
                    tc_id = str(msg.get("tool_call_id", ""))
                    meta = layout.tool_call_meta.get(tc_id)
                    op = meta[0] if meta else None
                    fpath = meta[1] if meta else None
                    toks = count_tokens_cached(_quick_hash(content), content, model=model)
                    if toks >= min_tok:
                        kind = "read_file" if op == "read" else "tool_output"
                        candidates.append(
                            _SwapCandidate(
                                msg_idx=mi,
                                block_idx=None,
                                kind=kind,
                                tool_name=str(msg.get("name") or op or "tool"),
                                file_path=fpath,
                                arg_key=None,
                                raw_text=content,
                                tokens=toks,
                            )
                        )

            # OpenAI assistant tool_calls (write_file / edit_file inputs)
            if provider == ProviderFormat.OPENAI and isinstance(msg.get("tool_calls"), list):
                for bi, tc in enumerate(msg["tool_calls"]):
                    if not isinstance(tc, dict):
                        continue
                    tc_id = str(tc.get("id", ""))
                    meta = layout.tool_call_meta.get(tc_id)
                    if not meta or meta[0] not in ("write", "edit"):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
                        continue
                    raw_args = fn["arguments"]
                    if _SWAP_MARKER in raw_args[:120]:
                        continue
                    toks = count_tokens_cached(_quick_hash(raw_args), raw_args, model=model)
                    if toks >= min_tok:
                        candidates.append(
                            _SwapCandidate(
                                msg_idx=mi,
                                block_idx=bi,
                                kind="write_file" if meta[0] == "write" else "edit_file",
                                tool_name=str(fn.get("name") or meta[0]),
                                file_path=meta[1],
                                arg_key="__openai_args__",
                                raw_text=raw_args,
                                tokens=toks,
                            )
                        )

            # Anthropic content blocks
            if provider == ProviderFormat.ANTHROPIC and isinstance(content, list):
                for bi, blk in enumerate(content):
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")

                    if btype == "tool_result":
                        tc_id = str(blk.get("tool_use_id", ""))
                        meta = layout.tool_call_meta.get(tc_id)
                        op = meta[0] if meta else None
                        fpath = meta[1] if meta else None
                        body = _extract_text(blk.get("content", ""))
                        if not body or _SWAP_MARKER in body[:40]:
                            continue
                        toks = count_tokens_cached(_quick_hash(body), body, model=model)
                        if toks >= min_tok:
                            kind = "read_file" if op == "read" else "tool_output"
                            candidates.append(
                                _SwapCandidate(
                                    msg_idx=mi,
                                    block_idx=bi,
                                    kind=kind,
                                    tool_name=op or "tool_result",
                                    file_path=fpath,
                                    arg_key=None,
                                    raw_text=body,
                                    tokens=toks,
                                )
                            )

                    elif btype == "tool_use":
                        tc_id = str(blk.get("id", ""))
                        tname = str(blk.get("name", "tool"))
                        meta = layout.tool_call_meta.get(tc_id)
                        op = meta[0] if meta else None
                        fpath = meta[1] if meta else None
                        inp = blk.get("input")
                        if not isinstance(inp, dict):
                            continue

                        if op == "write":
                            ckey = next((k for k in _CONTENT_ARG_KEYS if isinstance(inp.get(k), str)), None)
                            if ckey is not None:
                                val = inp[ckey]
                                if _SWAP_MARKER in val[:40]:
                                    continue
                                toks = count_tokens_cached(_quick_hash(val), val, model=model)
                                if toks >= min_tok:
                                    candidates.append(
                                        _SwapCandidate(
                                            msg_idx=mi,
                                            block_idx=bi,
                                            kind="write_file",
                                            tool_name=tname,
                                            file_path=fpath,
                                            arg_key=ckey,
                                            raw_text=val,
                                            tokens=toks,
                                        )
                                    )
                        elif op == "edit":
                            # Swap bulky edit payloads (`Edits`, `Target`/`Replacement`, etc.)
                            payload_subset = {
                                k: inp[k] for k in _EDIT_PAYLOAD_KEYS if k in inp
                            }
                            if not payload_subset:
                                continue
                            if any(
                                isinstance(v, str) and _SWAP_MARKER in v[:40]
                                for v in payload_subset.values()
                            ):
                                continue
                            raw_json = json.dumps(payload_subset, ensure_ascii=False)
                            toks = count_tokens_cached(_quick_hash(raw_json), raw_json, model=model)
                            if toks >= min_tok:
                                candidates.append(
                                    _SwapCandidate(
                                        msg_idx=mi,
                                        block_idx=bi,
                                        kind="edit_file",
                                        tool_name=tname,
                                        file_path=fpath,
                                        arg_key="__edit_fields__",
                                        raw_text=raw_json,
                                        tokens=toks,
                                    )
                                )
                        else:
                            # Large non-file tool calls (e.g., long inline python scripts in run_command)
                            raw_json = json.dumps(inp, ensure_ascii=False)
                            if _SWAP_MARKER in raw_json[:100]:
                                continue
                            toks = count_tokens_cached(_quick_hash(raw_json), raw_json, model=model)
                            if toks >= max(min_tok * 2, 300):
                                candidates.append(
                                    _SwapCandidate(
                                        msg_idx=mi,
                                        block_idx=bi,
                                        kind="tool_call",
                                        tool_name=tname,
                                        file_path=fpath,
                                        arg_key="__large_tool_call__",
                                        raw_text=raw_json,
                                        tokens=toks,
                                    )
                                )

        return candidates, cutoff

    def _write_swap_file(self, swap_rel: Path, content: str) -> str:
        """Persist swapped content to `.cache/<relpath>` when enabled; return deterministic path string."""
        full_path = self.config.cache_swap_dir / swap_rel
        if self.config.stage3_persist_swap_files:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding="utf-8")
        return str(full_path)

    def _make_stub(self, cand: _SwapCandidate, swap_path_str: str) -> str:
        if cand.kind == "read_file":
            label = cand.file_path or cand.tool_name
            return (
                f'[SWAPPED: read_file "{label}" ({cand.tokens:,} tok) -> '
                f"{swap_path_str} — read this path if full contents needed]"
            )
        if cand.kind == "write_file":
            label = cand.file_path or cand.tool_name
            return (
                f'[SWAPPED: write_file "{label}" ({cand.tokens:,} tok) -> '
                f"{swap_path_str}]"
            )
        if cand.kind == "edit_file":
            label = cand.file_path or cand.tool_name
            return (
                f'[SWAPPED: edit_file "{label}" ({cand.tokens:,} tok diff) -> '
                f"{swap_path_str}]"
            )
        if cand.kind == "system_message":
            first = _first_meaningful_line(cand.raw_text, 70)
            return (
                f"[SWAPPED: system_message ({cand.tokens:,} tok) -> "
                f"{swap_path_str} | {first}]"
            )
        # tool_output / tool_call
        hint = _extract_exit_hint(cand.raw_text) or _first_meaningful_line(cand.raw_text, 60)
        hint_part = f" | {hint}" if hint else ""
        return (
            f"[SWAPPED: {cand.tool_name} ({cand.tokens:,} tok) -> "
            f"{swap_path_str}{hint_part}]"
        )

    def maybe_compact(
        self,
        session_id: str,
        turn_number: int,
        provider: ProviderFormat,
        wire_payload: dict[str, Any],
        layout: SessionLayoutState,
        current_prompt_tokens: int,
        seconds_since_prev: float | None,
    ) -> tuple[dict[str, Any], Stage3Summary]:
        """Evaluate compaction payoff math and perform deterministic VM swap when worthwhile."""
        st = self.get_state(session_id)
        messages = wire_payload.get("messages") or []
        model = str(wire_payload.get("model", ""))

        if not isinstance(messages, list) or not messages:
            return wire_payload, Stage3Summary(enabled=True, compaction_number=st.compaction_count)

        candidates, cutoff = self._find_candidates(provider, messages, layout, model)
        reclaimable_est = sum(max(0, c.tokens - 28) for c in candidates)
        reclaim_ratio = (
            reclaimable_est / current_prompt_tokens if current_prompt_tokens > 0 else 0.0
        )

        # Evaluate mathematically sound compaction triggers
        ttl_expired = (
            seconds_since_prev is not None
            and seconds_since_prev > self.config.cache_ttl_seconds
        )
        ttl_remaining = (
            max(0.0, self.config.cache_ttl_seconds - seconds_since_prev)
            if seconds_since_prev is not None
            else None
        )
        ttl_expiring = (
            ttl_remaining is not None
            and ttl_remaining <= self.config.ttl_warning_remaining_seconds
        )
        turns_since_last = turn_number - st.last_compaction_turn

        trigger = Stage3Trigger.NONE
        trigger_detail = ""

        if ttl_expired and reclaimable_est >= self.config.stage3_ttl_min_reclaim_tokens:
            trigger = Stage3Trigger.TTL_EXPIRED
            trigger_detail = (
                f"Free TTL-piggyback rebuild (idle {seconds_since_prev:.0f}s > {self.config.cache_ttl_seconds:.0f}s; "
                f"~{reclaimable_est:,} tok reclaimable)"
            )
        elif ttl_expiring and reclaimable_est >= self.config.stage3_ttl_min_reclaim_tokens:
            trigger = Stage3Trigger.TTL_EXPIRING
            trigger_detail = (
                f"TTL nearly expired ({ttl_remaining:.0f}s left; ~{reclaimable_est:,} tok reclaimable)"
            )
        elif (
            reclaim_ratio >= self.config.compaction_dead_ratio_threshold
            and reclaimable_est >= self.config.stage3_min_reclaim_tokens
            and turns_since_last >= self.config.stage3_min_turns_between_compactions
        ):
            trigger = Stage3Trigger.DEAD_WEIGHT_THRESHOLD
            trigger_detail = (
                f"Reclaimable bloat ({reclaim_ratio:.1%}) >= {self.config.compaction_dead_ratio_threshold:.0%} "
                f"threshold (~{reclaimable_est:,} tok; {turns_since_last} turns since last compaction)"
            )

        if trigger == Stage3Trigger.NONE:
            return wire_payload, Stage3Summary(
                enabled=True,
                compacted_this_turn=False,
                trigger=Stage3Trigger.NONE,
                compaction_number=st.compaction_count,
                reclaimable_candidate_tokens=reclaimable_est,
                reclaimable_ratio=round(reclaim_ratio, 4),
                pre_compaction_tokens=current_prompt_tokens,
                post_compaction_tokens=current_prompt_tokens,
                protected_tail_messages=len(messages) - cutoff,
            )

        # ── Execute Compaction + Virtual Memory Swap ──────────────────────
        out = {k: v for k, v in wire_payload.items() if k != "messages"}
        new_messages = list(messages)
        copied_msgs: set[int] = set()
        swapped_items: list[SwappedItem] = []

        def _ensure_mutable(mi: int) -> dict[str, Any]:
            if mi not in copied_msgs:
                new_messages[mi] = copy.deepcopy(new_messages[mi])
                copied_msgs.add(mi)
            return new_messages[mi]

        safe_sid = _SAFE_SEGMENT_RE.sub("_", session_id)[:32]

        for cand in candidates:
            rel_dir = _safe_rel_path(cand.file_path, fallback_dir=cand.kind)
            ext = "json" if cand.kind in ("edit_file", "tool_call") else "txt"
            blk_suffix = f"_b{cand.block_idx}" if cand.block_idx is not None else ""
            swap_rel = Path(safe_sid) / rel_dir / f"{cand.kind}_m{cand.msg_idx:04d}{blk_suffix}.{ext}"
            swap_path_str = self._write_swap_file(swap_rel, cand.raw_text)
            stub = self._make_stub(cand, swap_path_str)
            stub_tok = count_tokens_cached(_quick_hash(stub), stub, model=model)
            if stub_tok >= cand.tokens:
                continue

            m = _ensure_mutable(cand.msg_idx)
            if cand.block_idx is None:
                m["content"] = stub
            elif provider == ProviderFormat.ANTHROPIC:
                blk = m["content"][cand.block_idx]
                if blk.get("type") == "tool_result":
                    blk["content"] = stub
                elif blk.get("type") == "tool_use":
                    inp = blk.get("input")
                    if isinstance(inp, dict):
                        if cand.arg_key == "__edit_fields__":
                            for ek in _EDIT_PAYLOAD_KEYS:
                                inp.pop(ek, None)
                            inp["swapped_diff"] = stub
                        elif cand.arg_key == "__large_tool_call__":
                            blk["input"] = {"swapped_args": stub}
                        elif cand.arg_key:
                            inp[cand.arg_key] = stub
            elif provider == ProviderFormat.OPENAI:
                tc = m["tool_calls"][cand.block_idx]
                fn = tc.get("function")
                if isinstance(fn, dict):
                    fn["arguments"] = json.dumps(
                        {"file_path": cand.file_path, "swapped": stub},
                        ensure_ascii=False,
                    )

            swapped_items.append(
                SwappedItem(
                    category=cand.kind,
                    message_index=cand.msg_idx,
                    file_path=cand.file_path,
                    swap_path=swap_path_str,
                    original_tokens=cand.tokens,
                    stub_tokens=stub_tok,
                    tokens_reclaimed=cand.tokens - stub_tok,
                )
            )

        # Bake any Stage 2 tracked files (with `<PATCH>` chains) into clean latest files on disk
        files_baked = 0
        for (fpath, rtag), fstate in list(layout.files.items()):
            if fstate.revision > 1:
                rel_dir = _safe_rel_path(fpath, fallback_dir="baked")
                bake_rel = Path(safe_sid) / "baked" / rel_dir / f"v{fstate.revision}_{rtag}.txt"
                self._write_swap_file(bake_rel, fstate.current_content)
                files_baked += 1
            # If the pinned baseline message was swapped out, drop from active Stage 2 pins
            # so any future fresh read pins cleanly again.
            if fstate.pinned_msg_index < cutoff:
                layout.files.pop((fpath, rtag), None)

        out["messages"] = new_messages

        # Freeze compacted messages directly into Stage 2's layout ledger so Turn N+1
        # replays this exact compacted prefix byte-for-byte -> immediate 100% 0.1x hits!
        layout.frozen_messages = list(new_messages)
        if len(layout.frozen_raw_fingerprints) != len(new_messages):
            layout.frozen_raw_fingerprints = [_content_fingerprint(m) for m in new_messages]

        st.compaction_count += 1
        st.last_compaction_turn = turn_number
        total_reclaimed = sum(item.tokens_reclaimed for item in swapped_items)
        st.total_tokens_reclaimed += total_reclaimed

        return out, Stage3Summary(
            enabled=True,
            compacted_this_turn=True,
            trigger=trigger,
            trigger_detail=trigger_detail,
            compaction_number=st.compaction_count,
            reclaimable_candidate_tokens=reclaimable_est,
            reclaimable_ratio=round(reclaim_ratio, 4),
            pre_compaction_tokens=current_prompt_tokens,
            post_compaction_tokens=max(0, current_prompt_tokens - total_reclaimed),
            tokens_reclaimed=total_reclaimed,
            items_swapped=len(swapped_items),
            files_baked=files_baked,
            protected_tail_messages=len(messages) - cutoff,
            swapped_items=swapped_items,
        )
