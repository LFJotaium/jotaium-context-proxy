"""Replay a real Antigravity conversation transcript through the live Stage 1 proxy.

Reconstructs the cumulative `messages` JSON array for every `PLANNER_RESPONSE`
turn in `transcript_full.jsonl` (or `transcript.jsonl`), preserves real
inter-turn timestamps for TTL math, and proxies each turn through the live
FastAPI Stage 1 proxy while feeding back Antigravity's actual recorded
`input_tokens`, `cache_read_tokens`, and `output_tokens`.
"""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .app import create_app
from .config import ProxyConfig
from .models import ProviderFormat
from .observer import ContextObserver
from .reporter import TelemetryReporter


@dataclass
class ReplayedTurnSpec:
    step_index: int
    timestamp_sec: float
    created_at: str
    model: str
    payload: dict[str, Any]
    real_input_tokens: int
    real_cache_read_tokens: int
    real_output_tokens: int


def _parse_iso_ts(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def extract_turns_from_transcript(transcript_path: Path) -> list[ReplayedTurnSpec]:
    """Convert an Antigravity transcript JSONL file into cumulative Anthropic-format API turns."""
    rows: list[dict[str, Any]] = []
    with transcript_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    messages: list[dict[str, Any]] = []
    turns: list[ReplayedTurnSpec] = []
    pending_tool_ids: list[str] = []
    pending_tool_results: list[dict[str, Any]] = []
    call_counter = 0

    def _flush_tool_results() -> None:
        nonlocal pending_tool_results, pending_tool_ids
        if pending_tool_results:
            messages.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results = []
            pending_tool_ids = []

    for row in rows:
        rtype = row.get("type")
        status = row.get("status")

        if rtype == "USER_INPUT":
            _flush_tool_results()
            content = str(row.get("content", ""))
            if content:
                messages.append({"role": "user", "content": content})

        elif rtype == "SYSTEM_MESSAGE":
            _flush_tool_results()
            content = str(row.get("content", ""))
            if content:
                messages.append({"role": "user", "content": f"<SYSTEM_MESSAGE>\n{content}\n</SYSTEM_MESSAGE>"})

        elif rtype == "GENERIC":
            # Tool result belonging to the preceding PLANNER_RESPONSE's tool_calls
            content = str(row.get("content", ""))
            tc_id = pending_tool_ids.pop(0) if pending_tool_ids else f"tc_orphan_{row.get('step_index')}"
            exit_code = row.get("exit_code")
            is_err = isinstance(exit_code, int) and exit_code != 0
            pending_tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tc_id,
                    "is_error": is_err,
                    "content": content,
                }
            )

        elif rtype == "PLANNER_RESPONSE":
            _flush_tool_results()
            if status == "CANCELED":
                continue

            model = str(row.get("model", "unknown-model"))
            payload = {
                "model": model,
                "max_tokens": 8192,
                "stream": False,
                "system": "Antigravity system prompt + tool definitions (static prefix omitted from transcript)",
                "messages": copy.deepcopy(messages),
            }
            turns.append(
                ReplayedTurnSpec(
                    step_index=int(row.get("step_index", 0)),
                    timestamp_sec=_parse_iso_ts(row.get("created_at")),
                    created_at=str(row.get("created_at", "")),
                    model=model,
                    payload=payload,
                    real_input_tokens=int(row.get("input_tokens") or 0),
                    real_cache_read_tokens=int(row.get("cache_read_tokens") or 0),
                    real_output_tokens=int(row.get("output_tokens") or 0),
                )
            )

            # Now append this assistant turn's output (thinking + text + tool_calls) for subsequent turns
            assistant_blocks: list[dict[str, Any]] = []
            if row.get("content"):
                assistant_blocks.append({"type": "text", "text": str(row["content"])})
            tool_calls = row.get("tool_calls") or []
            pending_tool_ids = []
            for tc in tool_calls:
                call_counter += 1
                tc_id = f"tc_{row.get('step_index')}_{call_counter}"
                pending_tool_ids.append(tc_id)
                assistant_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc_id,
                        "name": str(tc.get("name", "unknown")),
                        "input": tc.get("args") if isinstance(tc.get("args"), dict) else {},
                    }
                )
            if assistant_blocks:
                messages.append({"role": "assistant", "content": assistant_blocks})

    return turns


async def replay_transcript_async(
    transcript_path: Path,
    log_path: Path = Path("logs/transcript_replay.jsonl"),
    console: Console | None = None,
    verbose_panels: bool = False,
) -> Path:
    """Replay every turn from `transcript_path` through the real Stage 1 FastAPI proxy."""
    out = console or Console()
    turns = extract_turns_from_transcript(transcript_path)
    if not turns:
        out.print(f"[red]No completed PLANNER_RESPONSE turns found in {transcript_path}[/red]")
        return log_path

    if log_path.exists():
        log_path.unlink()

    # Upstream echoes the real recorded Antigravity provider usage for each turn
    turn_iter = iter(turns)
    replay_upstream = FastAPI()

    @replay_upstream.post("/v1/messages")
    async def mock_recorded_upstream(request: Request):
        _ = await request.body()
        spec = next(turn_iter)
        return JSONResponse(
            {
                "id": f"replay_step_{spec.step_index}",
                "type": "message",
                "role": "assistant",
                "model": spec.model,
                "content": [{"type": "text", "text": "replayed"}],
                "usage": {
                    "input_tokens": spec.real_input_tokens,
                    "cache_read_input_tokens": spec.real_cache_read_tokens,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": spec.real_output_tokens,
                },
            }
        )

    upstream_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=replay_upstream),
        base_url="http://recorded-upstream",
    )

    cfg = ProxyConfig(
        anthropic_upstream="http://recorded-upstream",
        openai_upstream="http://recorded-upstream",
        log_dir=log_path.parent,
        log_filename=log_path.name,
        print_terminal=verbose_panels,
    )
    reporter = TelemetryReporter(log_path=log_path, print_terminal=verbose_panels, console=out)
    observer = ContextObserver(config=cfg, reporter=reporter)

    # Patch observer clock to replay real inter-turn elapsed seconds (for real TTL measurement!)
    current_sim_time = [turns[0].timestamp_sec]
    orig_begin = observer.begin_turn
    orig_finish = observer.finish_turn

    def _begin_with_sim_clock(*args, **kwargs):
        kwargs["now_monotonic"] = current_sim_time[0]
        return orig_begin(*args, **kwargs)

    def _finish_with_sim_clock(*args, **kwargs):
        kwargs["now_monotonic"] = current_sim_time[0]
        return orig_finish(*args, **kwargs)

    observer.begin_turn = _begin_with_sim_clock  # type: ignore[method-assign]
    observer.finish_turn = _finish_with_sim_clock  # type: ignore[method-assign]

    proxy_app = create_app(config=cfg, observer=observer, http_client=upstream_client)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_app),
        base_url="http://local-proxy",
    ) as client:
        for spec in turns:
            current_sim_time[0] = spec.timestamp_sec
            resp = await client.post(
                "/v1/messages",
                json=spec.payload,
                headers={
                    "x-api-key": "replay-mode",
                    "anthropic-version": "2023-06-01",
                    "X-Context-Proxy-Session": f"antigravity-{transcript_path.parent.parent.parent.name[:8]}",
                },
            )
            assert resp.status_code == 200

    await upstream_client.aclose()

    # Render rich Ground-Truth vs Stage 1 Observer comparison table
    sess = observer.sessions.list_sessions()[0]
    state = observer.sessions.get_session(sess["session_id"])
    assert state is not None

    table = Table(
        title=f"Stage 1 Live Replay vs Antigravity Ground Truth ({len(turns)} turns, {turns[0].model})",
        show_lines=False,
    )
    table.add_column("Turn", justify="right", style="cyan")
    table.add_column("Step", justify="right", style="dim")
    table.add_column("Δt", justify="right", style="dim")
    table.add_column("Msg Tok (Proxy)", justify="right")
    table.add_column("Proxy Prefix")
    table.add_column("Real API Total", justify="right")
    table.add_column("Real Cache Hit", justify="right", style="green")
    table.add_column("Dead Weight (Proxy)", justify="right", style="yellow")
    table.add_column("Top Dead-Weight Finding")

    total_real_in = 0
    total_real_cached = 0
    total_dead_rent = 0.0

    for spec, rep in zip(turns, state.history):
        p = rep.prefix
        dw = rep.dead_weight
        real_total = spec.real_input_tokens + spec.real_cache_read_tokens
        total_real_in += real_total
        total_real_cached += spec.real_cache_read_tokens
        total_dead_rent += dw.ongoing_rent_per_turn_tokens

        real_hit_pct = (spec.real_cache_read_tokens / real_total) if real_total else 0.0
        dt = f"{p.seconds_since_prev_turn:.0f}s" if p.seconds_since_prev_turn is not None else "-"

        if p.is_cold_start:
            p_status = Text("COLD", style="cyan")
        elif p.is_full_cache_hit:
            p_status = Text("HIT 100%", style="bold green")
        else:
            p_status = Text(f"BREAK:{p.break_reason.value}", style="bold red")

        top_note = ""
        if dw.findings:
            top = max(dw.findings, key=lambda f: f.tokens)
            fname = Path(top.file_path).name if top.file_path else top.label
            top_note = f"{top.category.value}: {fname} ({top.tokens:,} tok)"

        table.add_row(
            str(rep.turn_number),
            str(spec.step_index),
            dt,
            f"{rep.total_prompt_tokens:,}",
            p_status,
            f"{real_total:,}",
            f"{spec.real_cache_read_tokens:,} ({real_hit_pct:.0%})",
            f"{dw.dead_weight_tokens:,} ({dw.dead_weight_ratio:.0%})",
            Text(top_note[:46]),
        )

    out.print(table)

    overall_real_hit = (total_real_cached / total_real_in) if total_real_in else 0.0
    last_dw = state.history[-1].dead_weight
    out.print(
        f"\n[bold]Session Totals ({len(turns)} turns):[/bold]\n"
        f"  • Real Antigravity API input:  [bold]{total_real_in:,}[/bold] total tok "
        f"([green]{total_real_cached:,} cached = {overall_real_hit:.1%} hit rate[/green], "
        f"{total_real_in - total_real_cached:,} uncached)\n"
        f"  • Proxy prefix integrity:      [green]{state.full_cache_hits}/{len(turns)-1} follow-up turns byte-exact append[/green] "
        f"({state.cache_breaks} prefix breaks)\n"
        f"  • Final-turn dead weight:      [yellow]{last_dw.dead_weight_tokens:,} tok ({last_dw.dead_weight_ratio:.1%} of conversation messages)[/yellow] "
        f"| Cumulative 0.1x rent: [yellow]{total_dead_rent:,.1f} tok-eq[/yellow]"
    )

    if last_dw.findings:
        out.print("\n[bold]Dead-Weight Breakdown on Latest Turn:[/bold]")
        for f in sorted(last_dw.findings, key=lambda x: x.tokens, reverse=True):
            target = Path(f.file_path).name if f.file_path else f.label
            out.print(
                f"  • [magenta]{f.category.value:20s}[/magenta] "
                f"{f.tokens:6,d} tok  |  {target}  —  [dim]{f.reason}[/dim]"
            )

    return log_path


def replay_transcript(
    transcript_path: Path,
    log_path: Path = Path("logs/transcript_replay.jsonl"),
    verbose_panels: bool = False,
) -> Path:
    return asyncio.run(
        replay_transcript_async(
            transcript_path=transcript_path,
            log_path=log_path,
            verbose_panels=verbose_panels,
        )
    )
