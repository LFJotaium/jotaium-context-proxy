"""Antigravity lifecycle hook handlers powered by the Context Proxy engine.

Wires into `~/.gemini/config/hooks.json` so Antigravity itself gets:
  1. `PostToolUse` (`read_file|view_file|write_file|edit_file`):
     Tracks every file version per conversation in `<artifactDir>/scratch/context_proxy_hooks/`.
     When the agent re-reads a file (same exact path + line/byte range) already in context:
       - Unchanged -> replaces tool result with 1-line `<PATCH ... status="unchanged"/>`
       - Changed   -> replaces tool result with compact unified `<PATCH>` diff
     Self-whitelists its own snapshot/cache directories and resets tracked state automatically
     whenever `/compact` runs (so the model never gets `<PATCH>` for a compacted-away file!).
  2. `PostToolUse` (`run_command`, `grep_search`, `find_by_name`):
     If the step's output exceeds `CMD_SWAP_MIN_TOKENS` (2,400 tokens),
     archives the full log to `<artifactDir>/scratch/context_proxy_hooks/logs/` (or reuses
     Antigravity's `steps/<stepIdx>/output.txt`) and trims to head + tail + deterministic pointer stub.
  3. `PreInvocation` (gated to `invocationNum == 0`, debounced):
     Computes dead-weight ratio strictly against the real full prompt token total
     (`dead_tokens / last_total_tokens`) and renders a zero-token inline `user_markdown`
     banner recommending `/compact` at >=40% dead weight or >5m idle TTL.

All handlers are strictly protojson-compliant on stdout and fail-open on any error.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .stage2 import _build_unchanged_stub, _build_unified_patch, _file_key, _norm_path
from .tokenizer import count_tokens

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf",
    ".mp4", ".mov", ".avi", ".mp3", ".wav", ".zip", ".tar", ".gz",
    ".whl", ".so", ".dylib", ".dll", ".exe", ".bin", ".pyc", ".db", ".sqlite",
}
_PATH_KEYS_LOWER = {
    "path", "file_path", "filepath", "targetfile", "target_file", "absolutepath", "file",
}
MAX_STUB_STEP_DISTANCE = 60
CMD_SWAP_MIN_TOKENS = 2400
_EDIT_FAILURE_RE = re.compile(
    r"(target not found|target string not found|could not find|did not match|"
    r"no matching|not found in (?:the )?file|failed to edit|failed to apply|"
    r"edit failed|unable to apply|error editing|target appears multiple times|"
    r"exact target .* not found|mismatch)",
    re.IGNORECASE,
)


def _is_edit_failure(hook_input: dict[str, Any]) -> bool:
    """Return True if a PostToolUse payload for edit_file indicates failure/error/mismatch."""
    if hook_input.get("error"):
        return True
    if str(hook_input.get("status") or "").lower() in ("error", "failed", "failure"):
        return True
    tc = hook_input.get("toolCall") if isinstance(hook_input.get("toolCall"), dict) else {}
    for candidate in (
        hook_input.get("result"),
        hook_input.get("toolResult"),
        hook_input.get("output"),
        tc.get("result"),
    ):
        if isinstance(candidate, dict):
            if candidate.get("error") or candidate.get("isError") or candidate.get("is_error"):
                return True
            if str(candidate.get("status") or "").lower() in ("error", "failed", "failure"):
                return True
            text = " ".join(
                str(candidate.get(k) or "")
                for k in ("content", "message", "error", "output", "text")
            )
            if text and _EDIT_FAILURE_RE.search(text):
                return True
        elif isinstance(candidate, str) and candidate:
            if _EDIT_FAILURE_RE.search(candidate):
                return True
    return False


def _safe_name(text: str) -> str:
    return _SAFE_RE.sub("_", text)[:64] or "item"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _state_dir(hook_input: dict[str, Any]) -> Path:
    art_dir = hook_input.get("artifactDirectoryPath")
    if isinstance(art_dir, str) and art_dir.strip():
        d = Path(art_dir) / "scratch" / "context_proxy_hooks"
    else:
        cid = _safe_name(str(hook_input.get("conversationId") or "default"))
        d = Path.home() / ".cache" / "context_proxy_hooks" / cid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _default_state() -> dict[str, Any]:
    return {
        "files": {},
        "alerts_sent": [],
        "tokens_saved_total": 0,
        "active_saved_in_context": 0,
        "last_reported_saved_total": 0,
        "pending_step_events": [],
        "patches_total": 0,
        "stubs_total": 0,
        "cmd_trims_total": 0,
        "last_total_tokens": 0,
        "last_compact_step": -1,
        "compact_resets": 0,
        "events": [],
    }


def _load_state(sdir: Path) -> dict[str, Any]:
    sp = sdir / "state.json"
    base = _default_state()
    if not sp.exists():
        return base
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base.update(data)
            return base
    except Exception:
        pass
    return base


def _save_state(sdir: Path, state: dict[str, Any]) -> None:
    sp = sdir / "state.json"
    tmp = sdir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(sp)


def _log_telemetry(event: dict[str, Any]) -> None:
    log_path = os.getenv(
        "CONTEXT_PROXY_HOOK_LOG",
        str(Path.home() / ".gemini/antigravity/scratch/context-proxy/logs/hook_telemetry.jsonl"),
    )
    try:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception:
        pass


def _extract_file_path(args: dict[str, Any]) -> str | None:
    for k, v in args.items():
        if k.lower() in _PATH_KEYS_LOWER and isinstance(v, str) and v.strip():
            return _norm_path(v)
    return None


def _is_whitelisted_fallback_path(fpath: str, sdir: Path) -> bool:
    """Never intercept reads of our own snapshot/log archives or `.cache/` swap files."""
    norm = _norm_path(fpath)
    sdir_norm = _norm_path(str(sdir))
    if norm == sdir_norm or norm.startswith(sdir_norm + os.sep):
        return True
    parts = set(Path(norm).parts)
    if "context_proxy_hooks" in parts or ".cache" in parts or ".system_generated" in parts:
        return True
    return False


def _read_text_slice(path_str: str, args: dict[str, Any]) -> str | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    if p.suffix.lower() in _BINARY_EXTS:
        return None
    try:
        if p.stat().st_size > 1_000_000:
            return None
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            return None
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        return None

    start_line = args.get("StartLine") or args.get("start_line")
    end_line = args.get("EndLine") or args.get("end_line")
    if isinstance(start_line, int) or isinstance(end_line, int):
        lines = text.splitlines(keepends=True)
        s_idx = max(0, (int(start_line) - 1) if isinstance(start_line, int) else 0)
        e_idx = int(end_line) if isinstance(end_line, int) else len(lines)
        text = "".join(lines[s_idx:e_idx])

    byte_offset = args.get("ByteOffset") or args.get("byte_offset")
    if isinstance(byte_offset, int) and byte_offset > 0:
        text = text.encode("utf-8")[byte_offset:].decode("utf-8", errors="replace")

    return text


def _archive_snapshot(sdir: Path, fpath: str, rev: int, rtag: str, text: str) -> Path:
    parts = [p for p in Path(fpath.lstrip("/")).parts if p not in ("", ".", "..", "/")][-3:]
    rel = Path(*(_safe_name(p) for p in parts)) if parts else Path("file")
    dest = sdir / "snapshots" / rel / f"v{rev}_{_safe_name(rtag)}.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return dest


def _check_and_reset_on_compaction(
    hook_input: dict[str, Any],
    state: dict[str, Any],
    latest_total_tokens: int | None = None,
    latest_compact_step: int | None = None,
) -> bool:
    """Detect Antigravity `/compact` and clear tracked `v1` file state to prevent amnesia.

    Triggers when either:
      1. `latest_total_tokens` dropped by >35% (and >= 10K tokens) vs `state["last_total_tokens"]`, OR
      2. A new compaction step index appeared in the transcript since `state["last_compact_step"]`.
    """
    prev_tok = int(state.get("last_total_tokens") or 0)
    prev_compact_step = int(state.get("last_compact_step") or -1)
    reason = ""

    if (
        latest_total_tokens is not None
        and prev_tok >= 20_000
        and latest_total_tokens > 0
        and latest_total_tokens < int(prev_tok * 0.65)
        and (prev_tok - latest_total_tokens) >= 10_000
    ):
        reason = f"prompt_token_drop ({prev_tok:,} -> {latest_total_tokens:,})"

    if (
        latest_compact_step is not None
        and latest_compact_step > prev_compact_step
    ):
        reason = reason or f"compaction_step_{latest_compact_step}"
        state["last_compact_step"] = latest_compact_step

    if latest_total_tokens is not None and latest_total_tokens > 0:
        state["last_total_tokens"] = latest_total_tokens

    if not reason:
        return False

    cleared_count = len(state.get("files") or {})
    state["files"] = {}
    state["alerts_sent"] = []
    state["active_saved_in_context"] = 0
    state["compact_resets"] = int(state.get("compact_resets") or 0) + 1
    _log_telemetry(
        {
            "hook": "CompactionReset",
            "action": "clear_tracked_files",
            "conversation_id": str(hook_input.get("conversationId", "unknown")),
            "reason": reason,
            "files_cleared": cleared_count,
        }
    )
    return True


def _quick_tail_compaction_check(hook_input: dict[str, Any], state: dict[str, Any]) -> bool:
    """Fast O(1) tail scan of `transcript.jsonl` inside `PostToolUse` to catch `/compact` immediately."""
    tpath = hook_input.get("transcriptPath")
    if not isinstance(tpath, str) or not tpath.strip():
        return False
    p = Path(tpath)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        with p.open("rb") as fh:
            if size > 65_536:
                fh.seek(size - 65_536)
                fh.readline()  # discard partial first line
            tail_lines = fh.read().decode("utf-8", errors="ignore").splitlines()
    except Exception:
        return False

    latest_tok: int | None = None
    latest_compact_step: int | None = None
    for line in tail_lines:
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        rtype = str(row.get("type") or "")
        sidx = int(row.get("step_index", -1))
        if "COMPACT" in rtype.upper() or "CHECKPOINT" in rtype.upper():
            latest_compact_step = max(latest_compact_step or -1, sidx)
        elif rtype == "PLANNER_RESPONSE" and row.get("status") != "CANCELED":
            tot = int(row.get("input_tokens") or 0) + int(row.get("cache_read_tokens") or 0)
            if tot > 0:
                latest_tok = tot

    return _check_and_reset_on_compaction(
        hook_input,
        state,
        latest_total_tokens=latest_tok,
        latest_compact_step=latest_compact_step,
    )


def _find_flushed_step_content(transcript_path: str, step_idx: int) -> str | None:
    """Read up to the last 512KB of `transcript_full.jsonl` to find a flushed step's content."""
    base = Path(transcript_path)
    candidates = [base.parent / "transcript_full.jsonl", base]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
            with path.open("rb") as fh:
                if size > 524_288:
                    fh.seek(size - 524_288)
                    fh.readline()  # align to next full JSONL line
                lines = fh.read().decode("utf-8", errors="ignore").splitlines()
            for line in reversed(lines):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if obj.get("step_index") == step_idx and isinstance(obj.get("content"), str):
                    return obj["content"]
        except Exception:
            continue
    return None


def _record_saving(
    state: dict[str, Any],
    step_idx: int | None,
    action: str,
    label: str,
    raw_tokens: int,
    rewritten_tokens: int,
    tokens_saved: int,
) -> None:
    state["tokens_saved_total"] = int(state.get("tokens_saved_total") or 0) + tokens_saved
    state["active_saved_in_context"] = int(state.get("active_saved_in_context") or 0) + tokens_saved
    ev = {
        "step_idx": step_idx,
        "action": action,
        "label": label,
        "raw_tokens": raw_tokens,
        "rewritten_tokens": rewritten_tokens,
        "tokens_saved": tokens_saved,
    }
    pending = list(state.get("pending_step_events") or [])
    pending.append(ev)
    state["pending_step_events"] = pending[-20:]
    events = list(state.get("events") or [])
    events.append(ev)
    state["events"] = events[-500:]


def handle_post_tool_use(hook_input: dict[str, Any]) -> dict[str, Any]:
    """Handle Antigravity `PostToolUse` hook. Returns `{}` or `{"overwriteResult": "..."}`."""
    tc = hook_input.get("toolCall")
    if not isinstance(tc, dict):
        return {}

    tname = str(tc.get("name", "")).lower()
    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    curr_step = hook_input.get("stepIdx") if isinstance(hook_input.get("stepIdx"), int) else None
    is_edit = any(k in tname for k in ("edit_file", "replace_file_content"))

    # Auto-evict tracked file on failed edit_file so the next read_file returns full contents
    if is_edit and _is_edit_failure(hook_input):
        sdir = _state_dir(hook_input)
        state = _load_state(sdir)
        cid = str(hook_input.get("conversationId", "unknown"))
        fpath = _extract_file_path(args)
        if fpath:
            to_remove = [
                k
                for k, v in state["files"].items()
                if k == fpath
                or k.startswith(f"{fpath}::")
                or (isinstance(v, dict) and v.get("path") == fpath)
            ]
            if to_remove:
                for k in to_remove:
                    del state["files"][k]
                _save_state(sdir, state)
                _log_telemetry(
                    {
                        "hook": "PostToolUse",
                        "action": "edit_failure_evict",
                        "conversation_id": cid,
                        "tool": tname,
                        "file": fpath,
                        "evicted_keys": len(to_remove),
                    }
                )
        return {}

    if hook_input.get("error"):
        return {}

    sdir = _state_dir(hook_input)
    state = _load_state(sdir)
    cid = str(hook_input.get("conversationId", "unknown"))

    # Guard against post-/compact amnesia BEFORE evaluating any file cache hits
    did_reset = _quick_tail_compaction_check(hook_input, state)
    if did_reset:
        _save_state(sdir, state)

    # 1. File write / edit -> silently record latest version in cache so subsequent reads diff cleanly!
    if any(k in tname for k in ("write_file", "write_to_file", "edit_file", "replace_file_content")):
        fpath = _extract_file_path(args)
        if not fpath or _is_whitelisted_fallback_path(fpath, sdir):
            return {}
        text = _read_text_slice(fpath, {})
        if text is None:
            return {}
        raw_tok = count_tokens(text)
        if raw_tok < 80:
            return {}
        key_str = f"{fpath}::full"
        existing = state["files"].get(key_str)
        new_rev = (existing["rev"] + 1) if existing else 1
        snap_path = _archive_snapshot(sdir, fpath, new_rev, "full", text)
        state["files"][key_str] = {
            "path": fpath,
            "range": "full",
            "rev": new_rev,
            "sha256": _sha256(text),
            "tokens": raw_tok,
            "snapshot_path": str(snap_path),
            "in_context": True,
            "last_full_step": curr_step,
        }
        _save_state(sdir, state)
        return {}

    # 2. File read -> Stage 2 `<PATCH>` or `status="unchanged"` compression (scoped by exact range!)
    if any(k in tname for k in ("read_file", "view_file")):
        fpath = _extract_file_path(args)
        if not fpath or _is_whitelisted_fallback_path(fpath, sdir):
            return {}
        text = _read_text_slice(fpath, args)
        if text is None:
            return {}
        raw_tok = count_tokens(text)
        if raw_tok < 80:
            return {}

        _, rtag = _file_key(fpath, args)
        key_str = f"{fpath}::{rtag}"
        existing = state["files"].get(key_str)

        if existing is None:
            snap_path = _archive_snapshot(sdir, fpath, 1, rtag, text)
            state["files"][key_str] = {
                "path": fpath,
                "range": rtag,
                "rev": 1,
                "sha256": _sha256(text),
                "tokens": raw_tok,
                "snapshot_path": str(snap_path),
                "in_context": True,
                "last_full_step": curr_step,
            }
            _save_state(sdir, state)
            return {}

        prev_rev = int(existing.get("rev", 1))
        prev_sha = str(existing.get("sha256", ""))
        prev_full_step = existing.get("last_full_step")
        curr_sha = _sha256(text)

        # Case A: Byte-identical re-read of the exact same range -> 1-line unchanged stub
        # unless the last full read is too far back (attention-refresh expiry).
        if curr_sha == prev_sha:
            if (
                curr_step is not None
                and isinstance(prev_full_step, int)
                and (curr_step - prev_full_step) > MAX_STUB_STEP_DISTANCE
            ):
                existing["last_full_step"] = curr_step
                _save_state(sdir, state)
                _log_telemetry(
                    {
                        "hook": "PostToolUse",
                        "action": "attention_refresh",
                        "conversation_id": cid,
                        "file": fpath,
                        "range": rtag,
                        "prev_full_step": prev_full_step,
                        "curr_step": curr_step,
                        "step_distance": curr_step - prev_full_step,
                    }
                )
                return {}

            snap_path = existing.get("snapshot_path", fpath)
            stub = (
                f"{_build_unchanged_stub(fpath, prev_rev)}\n"
                f"[context-proxy saved ~{raw_tok:,} tok; file unchanged since v{prev_rev} (range={rtag}), "
                f"snapshot at {snap_path}]\n"
                f"If exact line context is needed or an edit fails, read {snap_path} for the full file."
            )
            stub_tok = count_tokens(stub)
            saved = max(0, raw_tok - stub_tok)
            _record_saving(state, hook_input.get("stepIdx"), "unchanged_stub", Path(fpath).name, raw_tok, stub_tok, saved)
            state["stubs_total"] += 1
            _save_state(sdir, state)
            _log_telemetry(
                {
                    "hook": "PostToolUse",
                    "action": "unchanged_stub",
                    "conversation_id": cid,
                    "file": fpath,
                    "range": rtag,
                    "raw_tokens": raw_tok,
                    "rewritten_tokens": stub_tok,
                    "tokens_saved": saved,
                }
            )
            return {"overwriteResult": stub}

        # Case B: File changed -> compute compact unified diff vs previous snapshot of same range!
        prev_snap_path = Path(str(existing.get("snapshot_path", "")))
        prev_text = prev_snap_path.read_text(encoding="utf-8") if prev_snap_path.is_file() else None
        next_rev = prev_rev + 1
        new_snap_path = _archive_snapshot(sdir, fpath, next_rev, rtag, text)
        state["files"][key_str] = {
            "path": fpath,
            "range": rtag,
            "rev": next_rev,
            "sha256": curr_sha,
            "tokens": raw_tok,
            "snapshot_path": str(new_snap_path),
            "in_context": True,
            "last_full_step": prev_full_step,
        }

        if prev_text is not None:
            patch_body = _build_unified_patch(
                file_path=fpath,
                old_text=prev_text,
                new_text=text,
                base_rev=prev_rev,
                new_rev=next_rev,
            )
            if patch_body is not None:
                result_str = (
                    f"{patch_body}\n"
                    f"[context-proxy compressed {raw_tok:,} tok re-read into diff (range={rtag}); "
                    f"full v{next_rev} at {new_snap_path}]"
                )
                patch_tok = count_tokens(result_str)
                if patch_tok < raw_tok * 0.72:
                    saved = raw_tok - patch_tok
                    _record_saving(state, hook_input.get("stepIdx"), "patch_diff", Path(fpath).name, raw_tok, patch_tok, saved)
                    state["patches_total"] += 1
                    _save_state(sdir, state)
                    _log_telemetry(
                        {
                            "hook": "PostToolUse",
                            "action": "patch_diff",
                            "conversation_id": cid,
                            "file": fpath,
                            "range": rtag,
                            "base_rev": prev_rev,
                            "new_rev": next_rev,
                            "raw_tokens": raw_tok,
                            "rewritten_tokens": patch_tok,
                            "tokens_saved": saved,
                        }
                    )
                    return {"overwriteResult": result_str}

        state["files"][key_str]["last_full_step"] = curr_step
        _save_state(sdir, state)
        return {}

    # 3. Bulky command / search output -> archive/trim to compact head+tail + pointer stub
    if any(k in tname for k in ("run_command", "grep_search", "find_by_name")):
        tpath = hook_input.get("transcriptPath")
        step_idx = hook_input.get("stepIdx")
        art_dir = hook_input.get("artifactDirectoryPath")
        out_text: str | None = None
        existing_archive_path: Path | None = None

        # Antigravity writes bulky step outputs to `<artifactDir>/.system_generated/steps/<stepIdx>/output.txt`
        # BEFORE PostToolUse runs (while keeping a ~10KB/2.6K-token preview in context).
        if isinstance(art_dir, str) and isinstance(step_idx, int):
            step_out = Path(art_dir) / ".system_generated" / "steps" / str(step_idx) / "output.txt"
            if step_out.is_file():
                try:
                    out_text = step_out.read_text(encoding="utf-8", errors="replace")
                    existing_archive_path = step_out
                except Exception:
                    out_text = None

        if out_text is None and isinstance(tpath, str) and isinstance(step_idx, int):
            out_text = _find_flushed_step_content(tpath, step_idx)

        if out_text is not None:
            toks = count_tokens(out_text)
            if toks >= CMD_SWAP_MIN_TOKENS:
                if existing_archive_path is not None:
                    log_dest = existing_archive_path
                else:
                    log_dest = sdir / "logs" / f"{_safe_name(tname)}_step_{step_idx}.txt"
                    log_dest.parent.mkdir(parents=True, exist_ok=True)
                    log_dest.write_text(out_text, encoding="utf-8")
                lines = out_text.splitlines()
                if len(lines) > 35:
                    head = "\n".join(lines[:15])
                    tail = "\n".join(lines[-15:])
                    trimmed = (
                        f"{head}\n\n"
                        f"[SWAPPED: {len(lines) - 30} middle lines ({toks:,} tok total) "
                        f"archived at {log_dest} — read this path if full output needed]\n\n"
                        f"{tail}\n"
                        f"Middle lines omitted. If the exact error, stack trace, or failing assertion is not visible above, read {log_dest} before editing—do not guess."
                    )
                else:
                    trimmed = (
                        f"{out_text[:800]}\n\n"
                        f"[SWAPPED: bulky output ({toks:,} tok total) archived at {log_dest} "
                        f"— read this path if full output needed]\n\n"
                        f"{out_text[-800:]}\n"
                        f"Middle lines omitted. If the exact error, stack trace, or failing assertion is not visible above, read {log_dest} before editing—do not guess."
                    )
                trimmed_tok = count_tokens(trimmed)
                # Against Antigravity's ~2.6K-tok built-in preview cap, still ensure real savings
                effective_raw_tok = min(toks, 2600) if existing_archive_path is not None else toks
                if trimmed_tok < effective_raw_tok * 0.70:
                    saved = effective_raw_tok - trimmed_tok
                    _record_saving(state, step_idx, "swap_command_output", tname, effective_raw_tok, trimmed_tok, saved)
                    state["cmd_trims_total"] = int(state.get("cmd_trims_total") or 0) + 1
                    _save_state(sdir, state)
                    _log_telemetry(
                        {
                            "hook": "PostToolUse",
                            "action": "swap_command_output",
                            "conversation_id": cid,
                            "tool": tname,
                            "step_idx": step_idx,
                            "raw_tokens": effective_raw_tok,
                            "full_output_tokens": toks,
                            "rewritten_tokens": trimmed_tok,
                            "tokens_saved": saved,
                            "archive_path": str(log_dest),
                        }
                    )
                    return {"overwriteResult": trimmed}

    return {}


def _analyze_transcript_bloat(transcript_path: Path) -> dict[str, Any] | None:
    """Fast scan of Antigravity transcript JSONL for token total, TTL, compaction, and dead weight."""
    full_path = transcript_path.parent / "transcript_full.jsonl"
    target = full_path if full_path.is_file() else transcript_path
    if not target.is_file():
        return None

    last_total_tokens = 0
    last_cache_read = 0
    last_planner_ts: float | None = None
    last_compact_step: int | None = None
    planner_turns = 0

    file_writes: dict[str, list[tuple[int, int]]] = {}
    file_edits: dict[str, list[int]] = {}
    cmd_outputs: list[tuple[int, int]] = []
    total_msg_chars = 0
    step_count = 0

    try:
        with target.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                step_count += 1
                rtype = str(row.get("type") or "")
                sidx = int(row.get("step_index", step_count))

                if "COMPACT" in rtype.upper() or "CHECKPOINT" in rtype.upper():
                    last_compact_step = sidx
                    # Reset accumulated pre-compaction dead-weight counters
                    file_writes.clear()
                    file_edits.clear()
                    cmd_outputs.clear()
                    total_msg_chars = 0
                    continue

                if rtype == "PLANNER_RESPONSE" and row.get("status") != "CANCELED":
                    planner_turns += 1
                    in_t = int(row.get("input_tokens") or 0)
                    cr_t = int(row.get("cache_read_tokens") or 0)
                    if in_t + cr_t > 0:
                        last_total_tokens = in_t + cr_t
                        last_cache_read = cr_t
                    ts_str = row.get("created_at")
                    if isinstance(ts_str, str):
                        try:
                            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                            last_planner_ts = dt.timestamp()
                        except ValueError:
                            pass
                    for tc in row.get("tool_calls") or []:
                        tname = str(tc.get("name", "")).lower()
                        args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                        raw_len = len(json.dumps(args, ensure_ascii=False))
                        total_msg_chars += raw_len
                        fpath = _extract_file_path(args)
                        if fpath and ("write" in tname or "create" in tname):
                            file_writes.setdefault(fpath, []).append((sidx, raw_len))
                            file_edits.setdefault(fpath, []).append(sidx)
                        elif fpath and ("edit" in tname or "replace" in tname):
                            file_edits.setdefault(fpath, []).append(sidx)
                elif rtype == "GENERIC":
                    content = str(row.get("content", ""))
                    clen = len(content)
                    total_msg_chars += clen
                    if clen >= 1200:
                        cmd_outputs.append((sidx, clen))
                elif rtype in ("USER_INPUT", "SYSTEM_MESSAGE"):
                    total_msg_chars += len(str(row.get("content", "")))
    except Exception:
        return None

    dead_chars = 0
    for fpath, writes in file_writes.items():
        latest_edit = max(file_edits.get(fpath, [0]))
        for sidx, wlen in writes:
            if sidx < latest_edit:
                dead_chars += wlen
    for sidx, clen in cmd_outputs:
        if step_count - sidx >= 12:
            dead_chars += clen

    dead_tokens_est = dead_chars // 4
    # Denominator MUST match the real total prompt tokens displayed in the banner!
    denom_tokens = max(last_total_tokens, total_msg_chars // 4)
    dead_ratio = (dead_tokens_est / denom_tokens) if denom_tokens > 0 else 0.0
    idle_seconds = (
        max(0.0, datetime.now(timezone.utc).timestamp() - last_planner_ts)
        if last_planner_ts is not None
        else 0.0
    )

    return {
        "turns": planner_turns,
        "last_total_tokens": last_total_tokens,
        "last_cache_read": last_cache_read,
        "last_compact_step": last_compact_step,
        "dead_tokens_est": dead_tokens_est,
        "dead_ratio": dead_ratio,
        "idle_seconds": idle_seconds,
    }


def handle_pre_invocation(hook_input: dict[str, Any]) -> dict[str, Any]:
    """Handle Antigravity `PreInvocation` hook.

    Gated to `invocationNum == 0` (once per user turn) and debounced so it never spams.
    Uses `metadata.user_markdown` with empty `systemMessage` so alerts cost ZERO model tokens!
    """
    if int(hook_input.get("invocationNum") or 0) != 0:
        return {}

    tpath = hook_input.get("transcriptPath")
    if not isinstance(tpath, str) or not tpath.strip():
        return {}

    stats = _analyze_transcript_bloat(Path(tpath))
    if not stats:
        return {}

    sdir = _state_dir(hook_input)
    state = _load_state(sdir)

    # Always run compaction detection & persist last_total_tokens (even on short turns!)
    did_reset = _check_and_reset_on_compaction(
        hook_input,
        state,
        latest_total_tokens=stats["last_total_tokens"],
        latest_compact_step=stats["last_compact_step"],
    )
    if did_reset:
        _save_state(sdir, state)
        return {}

    if stats["turns"] < 6:
        _save_state(sdir, state)
        return {}

    alerts_sent: list[str] = list(state.get("alerts_sent") or [])
    total_tok = stats["last_total_tokens"]
    dead_ratio = stats["dead_ratio"]
    dead_tok = stats["dead_tokens_est"]
    idle_s = stats["idle_seconds"]
    saved_so_far = int(state.get("tokens_saved_total", 0))

    bucket: str | None = None
    reason = ""

    if idle_s > 300.0 and total_tok >= 40_000 and dead_tok >= 6_000:
        bucket = f"ttl_{stats['turns'] // 10}"
        reason = (
            f"Cache TTL expired ({idle_s / 60:.1f}m idle) with **{total_tok:,} tok** prompt "
            f"(~{dead_tok:,} tok / {dead_ratio:.0%} dead weight) — **free `/compact` opportunity** right now!"
        )
    elif total_tok >= 35_000 and dead_ratio >= 0.40:
        pct_bucket = 70 if dead_ratio >= 0.70 else (55 if dead_ratio >= 0.55 else 40)
        bucket = f"dead_{pct_bucket}"
        reason = (
            f"Context reached **{total_tok:,} tok** with ~**{dead_tok:,} tok ({dead_ratio:.0%})** "
            f"dead weight — run `/compact` to cut upcoming turn costs."
        )

    if not bucket or bucket in alerts_sent:
        _save_state(sdir, state)
        return {}

    alerts_sent.append(bucket)
    state["alerts_sent"] = alerts_sent[-20:]
    _save_state(sdir, state)

    saved_note = (
        f" *(Hooks have saved ~{saved_so_far:,} tok this session.)*"
        if saved_so_far > 0
        else ""
    )
    banner = f"> **Context Proxy Alert:** {reason}{saved_note}"

    _log_telemetry(
        {
            "hook": "PreInvocation",
            "action": "compact_alert",
            "conversation_id": str(hook_input.get("conversationId", "unknown")),
            "bucket": bucket,
            "last_total_tokens": total_tok,
            "dead_tokens_est": dead_tok,
            "dead_ratio": round(dead_ratio, 4),
            "idle_seconds": round(idle_s, 1),
        }
    )

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": banner,
                    },
                }
            }
        ],
        "terminationBehavior": "",
    }


def handle_post_invocation(hook_input: dict[str, Any]) -> dict[str, Any]:
    """Emit a zero-token inline `user_markdown` scorecard whenever hooks saved tokens this step."""
    sdir = _state_dir(hook_input)
    state = _load_state(sdir)
    pending = list(state.get("pending_step_events") or [])
    if not pending:
        return {}

    step_supposed = sum(int(e.get("raw_tokens") or 0) for e in pending)
    step_read = sum(int(e.get("rewritten_tokens") or 0) for e in pending)
    step_saved = sum(int(e.get("tokens_saved") or 0) for e in pending)
    if step_saved <= 0:
        state["pending_step_events"] = []
        _save_state(sdir, state)
        return {}

    # Clear pending so each saving is displayed exactly once
    state["pending_step_events"] = []
    state["last_reported_saved_total"] = int(state.get("tokens_saved_total") or 0)
    _save_state(sdir, state)

    step_pct = (step_saved / step_supposed * 100.0) if step_supposed > 0 else 0.0
    total_saved = int(state.get("tokens_saved_total") or 0)
    active_saved = int(state.get("active_saved_in_context") or 0)
    last_prompt_tok = int(state.get("last_total_tokens") or 0)

    items_desc = ", ".join(f"`{e.get('label', 'item')}`" for e in pending[:3])
    if len(pending) > 3:
        items_desc += f" +{len(pending) - 3}"

    ctx_part = ""
    if last_prompt_tok > 0 and active_saved > 0:
        est_supposed_prompt = last_prompt_tok + active_saved
        ctx_pct = active_saved / est_supposed_prompt * 100.0
        ctx_part = (
            f" | Prompt now: **{est_supposed_prompt:,} → {last_prompt_tok:,} tok** "
            f"(-{ctx_pct:.1f}%)"
        )

    banner = (
        f"> **Context Proxy:** {items_desc} — "
        f"Supposed to read **{step_supposed:,} tok** → Actually read **{step_read:,} tok** "
        f"(**-{step_saved:,} tok / -{step_pct:.1f}%**){ctx_part} "
        f"| Session saved: **{total_saved:,} tok**"
    )

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": banner,
                    },
                }
            }
        ],
        "terminationBehavior": "",
    }


def run_hook_cli(event: str) -> None:
    """Read hook JSON payload from stdin, dispatch handler, and print strict JSON to stdout."""
    try:
        raw = sys.stdin.read()
        hook_input = json.loads(raw) if raw.strip() else {}
        if not isinstance(hook_input, dict):
            hook_input = {}
    except Exception:
        print("{}")
        return

    try:
        ev = event.lower()
        if ev in ("posttooluse", "post_tool_use", "post-tool-use"):
            result = handle_post_tool_use(hook_input)
        elif ev in ("preinvocation", "pre_invocation", "pre-invocation"):
            result = handle_pre_invocation(hook_input)
        elif ev in ("postinvocation", "post_invocation", "post-invocation"):
            result = handle_post_invocation(hook_input)
        else:
            result = {}
        print(json.dumps(result, ensure_ascii=False))
    except Exception:
        print("{}")
