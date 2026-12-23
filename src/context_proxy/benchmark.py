"""Stage 1 vs Stage 2 A/B benchmark harness.

Replays identical multi-turn sessions through BOTH:
  - Stage 1 (raw zero-mutation passthrough baseline), and
  - Stage 2 (Stability Layout + Append-Only `<PATCH>` patching)
through the real FastAPI proxy and measures exact prompt tokens, cache breaks,
effective billed token-equivalents (1.0x uncached + 0.1x cached), and `% cut`.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from .app import create_app
from .config import ProxyConfig
from .demo import AUTH_PY_V1, AUTH_PY_V2, PYTEST_TRACEBACK, SERVER_PY, create_mock_upstream
from .models import ProviderFormat, Stage3Trigger, TurnReport
from .observer import ContextObserver
from .replay import extract_turns_from_transcript
from .reporter import TelemetryReporter

AUTH_PY_PATCHED_V2 = AUTH_PY_V1.replace(
    "if claims.expires_at <= int(time.time()):\n        return False  # BUG: off-by-one skew check on scope 1\n",
    "if claims.expires_at + 30 < int(time.time()):\n        return False  # Fixed 30s clock-skew grace on scope 1\n",
)

AUTH_PY_PATCHED_V3 = AUTH_PY_PATCHED_V2 + (
    "\ndef verify_refresh_token(claims: TokenClaims, grace_s: int = 30) -> bool:\n"
    "    return claims.expires_at + grace_s >= int(time.time())\n"
)

SERVER_PY_PATCHED_V2 = SERVER_PY.replace(
    "async def get_resource_12(user: str = 'anon'):",
    "async def get_resource_12(user: str = 'verified'):",
)


@dataclass
class RunMetrics:
    name: str
    stage: int
    turns: int
    total_prompt_tokens: int
    final_turn_tokens: int
    peak_turn_tokens: int
    effective_cost_tokens: float
    cache_breaks: int
    total_miss_penalty: float
    patches_emitted: int
    stubs_emitted: int
    mutations_shielded: int
    compactions: int
    ttl_compactions: int
    threshold_compactions: int
    items_swapped: int
    tokens_reclaimed: int
    reports: list[TurnReport]


async def _run_sequence(
    name: str,
    stage: int,
    provider: ProviderFormat,
    payloads: list[dict[str, Any]],
    timestamps: list[float] | None = None,
    show_progress: bool = False,
    keep_recent: int = 12,
) -> RunMetrics:
    cfg = ProxyConfig(
        stage=stage,
        print_terminal=False,
        stage3_keep_recent_messages=keep_recent,
        stage3_persist_swap_files=False,
    )
    reporter = TelemetryReporter(log_path=None, print_terminal=False)
    observer = ContextObserver(config=cfg, reporter=reporter)

    endpoint = "/v1/messages" if provider == ProviderFormat.ANTHROPIC else "/v1/chat/completions"
    session_id = f"bench-s{stage}"
    total_turns = len(payloads)
    t_start = time.perf_counter()
    progress_every = max(1, min(40, total_turns // 4)) if total_turns > 10 else total_turns

    for i, payload in enumerate(payloads):
        ts = timestamps[i] if timestamps else (1000.0 + i * 15.0)
        pending = observer.begin_turn(
            provider=provider,
            payload=payload,
            endpoint=endpoint,
            explicit_session_id=session_id,
            now_monotonic=ts,
        )
        observer.finish_turn(pending, http_status=200, now_monotonic=ts)
        if show_progress and ((i + 1) % progress_every == 0 or (i + 1) == total_turns):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [Stage {stage}] {name}: turn {i + 1}/{total_turns} ({elapsed:.2f}s)",
                flush=True,
            )

    sess = observer.sessions.get_session(session_id)
    assert sess is not None
    reports = sess.history

    return RunMetrics(
        name=name,
        stage=stage,
        turns=len(reports),
        total_prompt_tokens=sum(r.total_prompt_tokens for r in reports),
        final_turn_tokens=reports[-1].total_prompt_tokens if reports else 0,
        peak_turn_tokens=max((r.total_prompt_tokens for r in reports), default=0),
        effective_cost_tokens=round(sum(r.prefix.effective_cost_tokens for r in reports), 1),
        cache_breaks=sess.cache_breaks,
        total_miss_penalty=round(sess.total_miss_penalty_tokens, 1),
        patches_emitted=sum((r.stage2.patches_emitted if r.stage2 else 0) for r in reports),
        stubs_emitted=sum((r.stage2.unchanged_stubs_emitted if r.stage2 else 0) for r in reports),
        mutations_shielded=sum((r.stage2.in_place_mutations_shielded if r.stage2 else 0) for r in reports),
        compactions=sum(1 for r in reports if r.stage3 and r.stage3.compacted_this_turn),
        ttl_compactions=sum(
            1
            for r in reports
            if r.stage3
            and r.stage3.compacted_this_turn
            and r.stage3.trigger in (Stage3Trigger.TTL_EXPIRED, Stage3Trigger.TTL_EXPIRING)
        ),
        threshold_compactions=sum(
            1
            for r in reports
            if r.stage3
            and r.stage3.compacted_this_turn
            and r.stage3.trigger == Stage3Trigger.DEAD_WEIGHT_THRESHOLD
        ),
        items_swapped=sum((r.stage3.items_swapped if r.stage3 else 0) for r in reports),
        tokens_reclaimed=sum((r.stage3.tokens_reclaimed if r.stage3 else 0) for r in reports),
        reports=reports,
    )


def _build_in_place_mutation_workload() -> list[dict[str, Any]]:
    """Aider / Cursor / IDE-style workload where pinned files in msg[0] get mutated in-place."""
    system = "You are an expert Python engineer. Work cleanly from the pinned repository files."

    def _pinned_msg(auth_src: str, server_src: str) -> dict[str, Any]:
        return {
            "role": "user",
            "content": (
                f'Repository context:\n\n'
                f'<file path="src/auth.py">\n{auth_src}\n</file>\n\n'
                f'<file path="src/server.py">\n{server_src}\n</file>\n\n'
                f"Task: Fix the JWT clock-skew bug, harden server endpoints, and add refresh verification."
            ),
        }

    # Grow conversation across 7 turns while mutating msg[0] on Turns 3, 5, and 7!
    a1 = {"role": "assistant", "content": "I see the clock-skew check in `src/auth.py` uses `<=` with no grace period."}
    u2 = {"role": "user", "content": f"Here is the failing pytest output:\n\n{PYTEST_TRACEBACK}"}
    a2 = {"role": "assistant", "content": "Applying the 30-second clock-skew tolerance to all scopes in `src/auth.py`."}
    u3 = {"role": "user", "content": "Done — `src/auth.py` is updated on disk. Now check `src/server.py` auth defaults."}
    a3 = {"role": "assistant", "content": "In `src/server.py`, every route defaults `user` to `'anon'`. Let's change to `'verified'`."}
    u4 = {"role": "user", "content": "Wait, double check route 12 before we edit `src/server.py`."}
    a4 = {"role": "assistant", "content": "Route 12 has the same `'anon'` default. Ready to update `src/server.py`."}
    u5 = {"role": "user", "content": "Updated `src/server.py` on disk. Next add `verify_refresh_token` to `src/auth.py`."}
    a5 = {"role": "assistant", "content": "Adding `verify_refresh_token(claims, grace_s=30)` to `src/auth.py`."}
    u6 = {"role": "user", "content": "Tests are running... give me a quick summary of what we changed."}
    a6 = {"role": "assistant", "content": "We fixed skew checks in `auth.py`, hardened `server.py`, and queued refresh verification."}
    u7 = {"role": "user", "content": "Added `verify_refresh_token` to `src/auth.py` on disk. Please do a final review."}

    turns_msgs = [
        [_pinned_msg(AUTH_PY_V1, SERVER_PY)],
        [_pinned_msg(AUTH_PY_V1, SERVER_PY), a1, u2],
        [_pinned_msg(AUTH_PY_PATCHED_V2, SERVER_PY), a1, u2, a2, u3],  # Mutation #1!
        [_pinned_msg(AUTH_PY_PATCHED_V2, SERVER_PY), a1, u2, a2, u3, a3, u4],
        [_pinned_msg(AUTH_PY_PATCHED_V2, SERVER_PY_PATCHED_V2), a1, u2, a2, u3, a3, u4, a4, u5],  # Mutation #2!
        [_pinned_msg(AUTH_PY_PATCHED_V2, SERVER_PY_PATCHED_V2), a1, u2, a2, u3, a3, u4, a4, u5, a5, u6],
        [_pinned_msg(AUTH_PY_PATCHED_V3, SERVER_PY_PATCHED_V2), a1, u2, a2, u3, a3, u4, a4, u5, a5, u6, a6, u7],  # Mutation #3!
    ]
    return [
        {"model": "claude-sonnet-4-5", "max_tokens": 1024, "system": system, "messages": msgs}
        for msgs in turns_msgs
    ]


def _build_reread_loop_workload() -> list[dict[str, Any]]:
    """Tool-calling coding-agent loop that repeatedly reads files after edits & checks."""
    tools = [
        {"name": "read_file", "input_schema": {"type": "object"}},
        {"name": "edit_file", "input_schema": {"type": "object"}},
        {"name": "bash", "input_schema": {"type": "object"}},
    ]
    system = "You are a coding agent."

    msgs: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []

    def _snap():
        turns.append(
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "tools": tools,
                "system": system,
                "messages": copy.deepcopy(msgs),
            }
        )

    # Turn 1: Read auth.py + server.py
    msgs.extend(
        [
            {"role": "user", "content": "Fix auth skew bug and harden server defaults."},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"file_path": "src/auth.py"}},
                    {"type": "tool_use", "id": "t2", "name": "read_file", "input": {"file_path": "src/server.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": AUTH_PY_V1},
                    {"type": "tool_result", "tool_use_id": "t2", "content": SERVER_PY},
                ],
            },
        ]
    )
    _snap()

    # Turn 2: Edit auth.py, then re-read auth.py (v2) to verify
    msgs.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t3", "name": "edit_file", "input": {"file_path": "src/auth.py"}},
                    {"type": "tool_use", "id": "t4", "name": "read_file", "input": {"file_path": "src/auth.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t3", "content": "Edited src/auth.py"},
                    {"type": "tool_result", "tool_use_id": "t4", "content": AUTH_PY_PATCHED_V2},
                ],
            },
        ]
    )
    _snap()

    # Turn 3: Re-read server.py (unchanged!) before editing it
    msgs.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t5", "name": "read_file", "input": {"file_path": "src/server.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t5", "content": SERVER_PY},
                ],
            },
        ]
    )
    _snap()

    # Turn 4: Edit server.py and re-read server.py (v2)
    msgs.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t6", "name": "edit_file", "input": {"file_path": "src/server.py"}},
                    {"type": "tool_use", "id": "t7", "name": "read_file", "input": {"file_path": "src/server.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t6", "content": "Edited src/server.py"},
                    {"type": "tool_result", "tool_use_id": "t7", "content": SERVER_PY_PATCHED_V2},
                ],
            },
        ]
    )
    _snap()

    # Turn 5: Edit auth.py again (v3) and re-read BOTH auth.py (v3) and server.py (unchanged v2!)
    msgs.extend(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t8", "name": "edit_file", "input": {"file_path": "src/auth.py"}},
                    {"type": "tool_use", "id": "t9", "name": "read_file", "input": {"file_path": "src/auth.py"}},
                    {"type": "tool_use", "id": "t10", "name": "read_file", "input": {"file_path": "src/server.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t8", "content": "Added verify_refresh_token"},
                    {"type": "tool_result", "tool_use_id": "t9", "content": AUTH_PY_PATCHED_V3},
                    {"type": "tool_result", "tool_use_id": "t10", "content": SERVER_PY_PATCHED_V2},
                ],
            },
        ]
    )
    _snap()

    # Turn 6: Final verification turn (100% cache hit on the much smaller Stage 2 prefix!)
    msgs.extend(
        [
            {"role": "assistant", "content": "All edits applied. Running final check."},
            {"role": "user", "content": "Looks great, summarize the changes."},
        ]
    )
    _snap()

    return turns


def _pct_cut(base: float, opt: float) -> str:
    if base <= 0:
        return "0.0%"
    diff = (base - opt) / base
    sign = "-" if diff >= 0 else "+"
    return f"{sign}{abs(diff):.1%}"


async def run_benchmark_async(
    transcript_paths: list[Path] | None = None,
    include_synthetic: bool = True,
    stages: list[int] | None = None,
    keep_recent: int = 12,
    console: Console | None = None,
) -> list[dict[int, RunMetrics]]:
    out = console or Console()
    stage_list = stages or [1, 2, 3]
    results: list[dict[int, RunMetrics]] = []

    workloads: list[tuple[str, ProviderFormat, list[dict[str, Any]], list[float] | None]] = []

    if include_synthetic:
        workloads.append(
            (
                "A. In-Place File Mutation (7t, IDE/Aider-style)",
                ProviderFormat.ANTHROPIC,
                _build_in_place_mutation_workload(),
                None,
            )
        )
        workloads.append(
            (
                "B. Tool Re-Read & Edit Loop (6t, Claude/Codex-style)",
                ProviderFormat.ANTHROPIC,
                _build_reread_loop_workload(),
                None,
            )
        )

    for tp in transcript_paths or []:
        specs = extract_turns_from_transcript(tp)
        if not specs:
            continue
        label = f"Transcript: {tp.parent.parent.parent.name[:8]} ({len(specs)}t)"
        workloads.append(
            (
                label,
                ProviderFormat.ANTHROPIC,
                [s.payload for s in specs],
                [s.timestamp_sec for s in specs],
            )
        )

    for label, prov, payloads, timestamps in workloads:
        row: dict[int, RunMetrics] = {}
        for st in stage_list:
            row[st] = await _run_sequence(
                label,
                stage=st,
                provider=prov,
                payloads=payloads,
                timestamps=timestamps,
                show_progress=True,
                keep_recent=keep_recent,
            )
        results.append(row)

    table = Table(
        title=f"Context Proxy Benchmark: Stages {' vs '.join(f'S{s}' for s in stage_list)} (keep_recent={keep_recent} msgs)",
        show_lines=True,
    )
    table.add_column("Workload", style="cyan")
    table.add_column("Stage", justify="center")
    table.add_column("Peak / Final Tok", justify="right")
    table.add_column("Total Prompt Tok", justify="right")
    table.add_column("Billed Cost (tok-eq)", justify="right", style="bold green")
    table.add_column("Breaks", justify="right")
    table.add_column("Actions (Patches / Compactions)", justify="left")

    for row in results:
        base = row.get(1) or row[stage_list[0]]
        for idx_s, st in enumerate(stage_list):
            m = row[st]
            wl_name = m.name if idx_s == 0 else ""
            if st == 1:
                cost_str = f"{m.effective_cost_tokens:,.0f}"
                tot_str = f"{m.total_prompt_tokens:,}"
                pf_str = f"{m.peak_turn_tokens:,} / {m.final_turn_tokens:,}"
                act_str = "baseline (zero-mutation)"
            else:
                cost_str = f"{m.effective_cost_tokens:,.0f} ({_pct_cut(base.effective_cost_tokens, m.effective_cost_tokens)})"
                tot_str = f"{m.total_prompt_tokens:,} ({_pct_cut(base.total_prompt_tokens, m.total_prompt_tokens)})"
                pf_str = f"{m.peak_turn_tokens:,} / {m.final_turn_tokens:,} ({_pct_cut(base.final_turn_tokens, m.final_turn_tokens)})"
                parts = []
                if m.patches_emitted or m.stubs_emitted or m.mutations_shielded:
                    parts.append(f"p={m.patches_emitted}, stub={m.stubs_emitted}, shld={m.mutations_shielded}")
                if st >= 3:
                    parts.append(
                        f"compact={m.compactions} (ttl={m.ttl_compactions}, thr={m.threshold_compactions}), "
                        f"swapped={m.items_swapped}"
                    )
                act_str = " | ".join(parts) if parts else "no rewrites triggered"

            table.add_row(
                wl_name,
                f"S{st}",
                pf_str,
                tot_str,
                cost_str,
                str(m.cache_breaks),
                act_str,
            )

    out.print(table)
    return results


def run_benchmark(
    transcript_paths: list[Path] | None = None,
    include_synthetic: bool = True,
    stages: list[int] | None = None,
    keep_recent: int = 12,
) -> list[dict[int, RunMetrics]]:
    return asyncio.run(
        run_benchmark_async(
            transcript_paths=transcript_paths,
            include_synthetic=include_synthetic,
            stages=stages,
            keep_recent=keep_recent,
        )
    )
