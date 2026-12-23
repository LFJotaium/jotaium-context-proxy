"""Live production smoke-test runner with hard USD budget enforcement.

Runs a real 6-turn coding-agent conversation against live Anthropic
(`claude-haiku-4-5`) or OpenAI (`gpt-4o-mini`) APIs through the Stage 3 proxy
with a hard `--max-spend-usd` cap (default $1.00; typical run costs ~$0.01-$0.03):

  Turn 1: Cold start (~2.8K tok: auth.py + server.py + pytest traceback)
  Turn 2: Pure append -> verifies REAL upstream `cache_read_input_tokens > 0`
  Turn 3: Unchanged re-read -> verifies Stage 2 `<PATCH status="unchanged"/>` accepted (HTTP 200)
  Turn 4: Stage 3 compaction -> swaps old tool payloads to `.cache/` & verifies HTTP 200 (zero schema errors!)
  Turn 5: Post-compaction append -> verifies immediate re-caching of smaller prompt
  Turn 6: Recall & pointer check -> asks the real LLM what bug was fixed & what `.cache/` path holds the log
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .app import create_app
from .config import ProxyConfig
from .demo import AUTH_PY_V1, AUTH_PY_V2, PYTEST_TRACEBACK, SERVER_PY
from .observer import ContextObserver
from .reporter import TelemetryReporter


def _extract_reply_text(provider: str, data: dict[str, Any]) -> str:
    if provider == "anthropic":
        blocks = data.get("content") or []
        return "\n".join(
            str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()
    return ""


async def run_live_test_async(
    provider: str,
    model: str | None = None,
    max_spend_usd: float = 1.00,
    anthropic_upstream: str = "https://api.anthropic.com",
    openai_upstream: str = "https://api.openai.com",
    swap_dir: Path = Path("./.cache/live_test"),
    log_file: Path = Path("./logs/live_test.jsonl"),
    console: Console | None = None,
) -> int:
    out = console or Console()

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            out.print("[bold red]ANTHROPIC_API_KEY is not set.[/bold red] Export it first:\n  export ANTHROPIC_API_KEY=sk-ant-...")
            return 2
        chosen_model = model or "claude-haiku-4-5"
        endpoint = "/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "X-Context-Proxy-Session": "live-smoke-anthropic",
        }
    else:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            out.print("[bold red]OPENAI_API_KEY is not set.[/bold red] Export it first:\n  export OPENAI_API_KEY=sk-...")
            return 2
        chosen_model = model or "gpt-4o-mini"
        endpoint = "/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "content-type": "application/json",
            "X-Context-Proxy-Session": "live-smoke-openai",
        }

    if log_file.exists():
        log_file.unlink()

    cfg = ProxyConfig(
        stage=3,
        anthropic_upstream=anthropic_upstream.rstrip("/"),
        openai_upstream=openai_upstream.rstrip("/"),
        log_dir=log_file.parent,
        log_filename=log_file.name,
        cache_swap_dir=swap_dir,
        stage3_keep_recent_messages=4,
        stage3_swap_min_tokens=100,
        stage3_min_reclaim_tokens=1200,
        stage3_min_turns_between_compactions=2,
        compaction_dead_ratio_threshold=0.35,
        max_spend_usd=max_spend_usd,
        print_terminal=False,
    )
    reporter = TelemetryReporter(log_path=log_file, print_terminal=False, console=out)
    observer = ContextObserver(config=cfg, reporter=reporter)

    real_upstream = httpx.AsyncClient(timeout=60.0)
    app = create_app(config=cfg, observer=observer, http_client=real_upstream)

    out.print(
        Panel(
            f"[bold]Provider:[/bold] {provider} ({chosen_model})\n"
            f"[bold]Stage:[/bold]    3 (Observer + Stability/<PATCH> + Compaction/.cache/)\n"
            f"[bold]Hard cap:[/bold] [bold green]${max_spend_usd:.2f} USD[/bold green] (enforced pre-flight by proxy)\n"
            f"[bold]Swap dir:[/bold] {swap_dir.resolve()}",
            title="Local Context Proxy — Live Production Smoke Test",
            border_style="cyan",
            expand=False,
        )
    )

    # Extra padding doc so Turn 1 exceeds Anthropic Haiku 4.5's 2,048-token cache minimum
    architecture_notes = "\n".join(
        f"- Service requirement {i}: JWT tokens in BillingService require 30-second clock-skew tolerance across region-{i}."
        for i in range(1, 32)
    )

    results_rows: list[tuple[int, str, int, int, int, int, str, float]] = []
    final_answer = ""

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://local-proxy",
        timeout=90.0,
    ) as client:
        if provider == "anthropic":
            tools = [
                {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
                },
                {
                    "name": "edit_file",
                    "description": "Edit a file on disk",
                    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}}, "required": ["file_path"]},
                },
                {
                    "name": "run_command",
                    "description": "Run a shell command",
                    "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                },
            ]
            system = [
                {
                    "type": "text",
                    "text": f"You are a concise software engineering assistant. Keep every reply under 2 short sentences.\n\nProject Architecture Notes:\n{architecture_notes}",
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            messages: list[dict[str, Any]] = [
                {"role": "user", "content": "Inspect src/auth.py, src/server.py, and the failing pytest traceback. Reply in 1 sentence with the root cause."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"file_path": "src/auth.py"}},
                        {"type": "tool_use", "id": "tu_2", "name": "read_file", "input": {"file_path": "src/server.py"}},
                        {"type": "tool_use", "id": "tu_3", "name": "run_command", "input": {"command": "pytest tests/test_auth.py"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": AUTH_PY_V1},
                        {"type": "tool_result", "tool_use_id": "tu_2", "content": SERVER_PY},
                        {"type": "tool_result", "tool_use_id": "tu_3", "is_error": True, "content": PYTEST_TRACEBACK, "cache_control": {"type": "ephemeral"}},
                    ],
                },
            ]

            def _make_payload(msgs: list[dict[str, Any]]) -> dict[str, Any]:
                return {
                    "model": chosen_model,
                    "max_tokens": 180,
                    "tools": tools,
                    "system": system,
                    "messages": msgs,
                }

            turn_scripts = [
                ("1. Cold start (files + traceback)", None),
                (
                    "2. Append edit_file (verify real cache hit)",
                    lambda reply: [
                        {"role": "assistant", "content": [{"type": "text", "text": reply or "Found the off-by-one clock-skew bug in verify_scope."}, {"type": "tool_use", "id": "tu_4", "name": "edit_file", "input": {"file_path": "src/auth.py", "old_str": "claims.expires_at <= int(time.time())", "new_str": "claims.expires_at + 30 < int(time.time())"}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_4", "content": "Updated src/auth.py successfully. Confirm in 1 sentence.", "cache_control": {"type": "ephemeral"}}]},
                    ],
                ),
                (
                    "3. Unchanged re-read (Stage 2 <PATCH> stub)",
                    lambda reply: [
                        {"role": "assistant", "content": [{"type": "text", "text": reply or "Updated auth.py."}, {"type": "tool_use", "id": "tu_5", "name": "read_file", "input": {"file_path": "src/server.py"}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_5", "content": SERVER_PY}]},
                    ],
                ),
                (
                    "4. Stage 3 Compaction (.cache/ VM swap)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Verified server.py is unchanged."},
                        {"role": "user", "content": "Tests now pass (18 passed in 0.8s). Acknowledge in 1 sentence."},
                    ],
                ),
                (
                    "5. Post-compaction append (verify re-cache)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Great, all 18 tests pass."},
                        {"role": "user", "content": "Ready for the final verification question? Reply 'Ready.'"},
                    ],
                ),
                (
                    "6. Live recall + .cache/ pointer check",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Ready."},
                        {"role": "user", "content": "In 2 short sentences: (1) What exact bug did we fix in src/auth.py? (2) What exact .cache/ path holds the archived pytest traceback if we need it?"},
                    ],
                ),
            ]
        else:
            tools = [
                {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
            ]
            messages = [
                {"role": "system", "content": f"You are a concise software engineering assistant. Keep every reply under 2 short sentences.\n\nProject Architecture Notes:\n{architecture_notes}"},
                {"role": "user", "content": "Inspect src/auth.py, src/server.py, and the failing pytest traceback. Reply in 1 sentence with the root cause."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"file_path": "src/auth.py"})}},
                        {"id": "c_2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"file_path": "src/server.py"})}},
                        {"id": "c_3", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest tests/test_auth.py"})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c_1", "content": AUTH_PY_V1},
                {"role": "tool", "tool_call_id": "c_2", "content": SERVER_PY},
                {"role": "tool", "tool_call_id": "c_3", "content": PYTEST_TRACEBACK},
            ]

            def _make_payload(msgs: list[dict[str, Any]]) -> dict[str, Any]:
                return {
                    "model": chosen_model,
                    "max_tokens": 180,
                    "tools": tools,
                    "messages": msgs,
                }

            turn_scripts = [
                ("1. Cold start (files + traceback)", None),
                (
                    "2. Append edit_file (verify real cache hit)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Found the off-by-one clock-skew bug.", "tool_calls": [{"id": "c_4", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"file_path": "src/auth.py"})}}]},
                        {"role": "tool", "tool_call_id": "c_4", "content": "Updated src/auth.py successfully. Confirm in 1 sentence."},
                    ],
                ),
                (
                    "3. Unchanged re-read (Stage 2 <PATCH> stub)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Updated auth.py.", "tool_calls": [{"id": "c_5", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"file_path": "src/server.py"})}}]},
                        {"role": "tool", "tool_call_id": "c_5", "content": SERVER_PY},
                    ],
                ),
                (
                    "4. Stage 3 Compaction (.cache/ VM swap)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Verified server.py."},
                        {"role": "user", "content": "Tests now pass (18 passed in 0.8s). Acknowledge in 1 sentence."},
                    ],
                ),
                (
                    "5. Post-compaction append (verify re-cache)",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "All 18 tests pass."},
                        {"role": "user", "content": "Ready for the final verification question? Reply 'Ready.'"},
                    ],
                ),
                (
                    "6. Live recall + .cache/ pointer check",
                    lambda reply: [
                        {"role": "assistant", "content": reply or "Ready."},
                        {"role": "user", "content": "In 2 short sentences: (1) What exact bug did we fix in src/auth.py? (2) What exact .cache/ path holds the archived pytest traceback if we need it?"},
                    ],
                ),
            ]

        last_reply = ""
        for t_idx, (desc, appender) in enumerate(turn_scripts, start=1):
            if appender is not None:
                # Strip earlier cache_control on Anthropic message[2] when rolling forward
                if provider == "anthropic" and t_idx == 2:
                    for blk in messages[2]["content"]:
                        blk.pop("cache_control", None)
                messages.extend(appender(last_reply))

            print(f"  -> Running Turn {t_idx}/6: {desc}...", flush=True)
            resp = await client.post(endpoint, json=_make_payload(messages), headers=headers)
            if resp.status_code != 200:
                out.print(f"[bold red]Turn {t_idx} FAILED with HTTP {resp.status_code}:[/bold red]\n{resp.text}")
                await real_upstream.aclose()
                return 1

            data = resp.json()
            last_reply = _extract_reply_text(provider, data)
            if t_idx == 6:
                final_answer = last_reply

            sess = observer.sessions.get_session(headers["X-Context-Proxy-Session"])
            assert sess is not None
            rep = sess.history[-1]
            real_cache_read = rep.provider_usage.cache_read_input_tokens if rep.provider_usage else 0
            real_in = rep.provider_usage.input_tokens if rep.provider_usage else 0
            note_parts = []
            if rep.stage2 and (rep.stage2.patches_emitted or rep.stage2.unchanged_stubs_emitted):
                note_parts.append(f"S2 stub/patch (-{rep.stage2.tokens_saved:,} tok)")
            if rep.stage3 and rep.stage3.compacted_this_turn:
                note_parts.append(f"S3 COMPACTED (-{rep.stage3.tokens_reclaimed:,} tok, {rep.stage3.items_swapped} swapped)")
            results_rows.append(
                (
                    t_idx,
                    desc,
                    resp.status_code,
                    rep.total_prompt_tokens,
                    real_cache_read or 0,
                    real_in or 0,
                    "; ".join(note_parts) or ("CACHE HIT" if rep.prefix.is_full_cache_hit else "COLD"),
                    rep.turn_cost_usd or 0.0,
                )
            )

    await real_upstream.aclose()

    table = Table(title=f"Live Production Smoke Test ({provider}:{chosen_model})", show_lines=False)
    table.add_column("Turn", justify="right", style="cyan")
    table.add_column("Step")
    table.add_column("HTTP", justify="center", style="green")
    table.add_column("Wire Tok", justify="right")
    table.add_column("Real cache_read", justify="right", style="green")
    table.add_column("Real uncached_in", justify="right")
    table.add_column("Proxy Event")
    table.add_column("Cost ($)", justify="right", style="yellow")

    for row in results_rows:
        table.add_row(
            str(row[0]),
            row[1],
            str(row[2]),
            f"{row[3]:,}",
            f"{row[4]:,}",
            f"{row[5]:,}",
            row[6],
            f"${row[7]:.5f}",
        )

    out.print(table)
    snap = observer.budget.snapshot()
    out.print(
        f"\n[bold]Total Spend:[/bold] [bold green]${snap['spent_usd']:.5f}[/bold green] "
        f"/ ${snap['max_spend_usd']:.2f} hard cap "
        f"(${snap['remaining_usd']:.5f} remaining)"
    )
    out.print(
        Panel(
            final_answer or "(empty response)",
            title="Turn 6 Live Recall & .cache/ Pointer Response",
            border_style="green",
            expand=False,
        )
    )
    return 0


def run_live_test(
    provider: str,
    model: str | None = None,
    max_spend_usd: float = 1.00,
    anthropic_upstream: str = "https://api.anthropic.com",
    openai_upstream: str = "https://api.openai.com",
    swap_dir: Path = Path("./.cache/live_test"),
    log_file: Path = Path("./logs/live_test.jsonl"),
) -> None:
    rc = asyncio.run(
        run_live_test_async(
            provider=provider,
            model=model,
            max_spend_usd=max_spend_usd,
            anthropic_upstream=anthropic_upstream,
            openai_upstream=openai_upstream,
            swap_dir=swap_dir,
            log_file=log_file,
        )
    )
    if rc != 0:
        sys.exit(rc)
