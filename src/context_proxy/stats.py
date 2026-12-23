"""Per-prompt 'Supposed to Read vs Actually Read' token ledger & HTML dashboard.

Reads Antigravity's real `transcript_full.jsonl` plus Context Proxy's hook
telemetry (`state.json` + `hook_telemetry.jsonl`) and computes for EVERY prompt:
  - What tokens the model was **supposed to read** (without hooks)
  - What tokens the model **actually read** (real API `input + cache_read`)
  - Exact tokens saved (both per-prompt context delta and cumulative across turns)
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

_SAVED_PATCH_RE = re.compile(r"context-proxy saved ~([\d,]+) tok")
_SAVED_DIFF_RE = re.compile(r"context-proxy compressed ([\d,]+) tok re-read")
_SAVED_CMD_RE = re.compile(r"\[SWAPPED:.*?\(([\d,]+) tok total\)")


@dataclass
class PromptLedgerRow:
    prompt_num: int
    user_preview: str
    model_calls: int
    supposed_to_read: int
    actually_read: int
    saved_tokens: int
    saved_pct: float
    cache_read_tokens: int
    output_tokens: int
    hook_saved_tokens: int = 0
    compact_saved_tokens: int = 0
    hook_events: list[str] = field(default_factory=list)


@dataclass
class ConversationLedger:
    conversation_id: str
    model: str
    rows: list[PromptLedgerRow]
    total_supposed: int
    total_actually_read: int
    total_saved: int
    total_saved_pct: float
    total_output: int
    total_hook_saved: int = 0
    total_compact_saved: int = 0


def _extract_user_preview(content: str, limit: int = 48) -> str:
    m = re.search(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", content, re.DOTALL)
    text = m.group(1) if m else content
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def _load_step_savings_map(conv_dir: Path) -> dict[int, tuple[int, str]]:
    """Map `step_index -> (tokens_saved, label)` from state.json and hook_telemetry.jsonl."""
    out: dict[int, tuple[int, str]] = {}
    cid = conv_dir.name

    # 1. Per-conversation hook state.json
    st_path = conv_dir / "scratch" / "context_proxy_hooks" / "state.json"
    if st_path.is_file():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
            for ev in st.get("events") or []:
                sidx = ev.get("step_idx")
                if isinstance(sidx, int):
                    out[sidx] = (
                        int(ev.get("tokens_saved") or 0),
                        f"{ev.get('action')}:{ev.get('label')}",
                    )
        except Exception:
            pass

    # 2. Global hook_telemetry.jsonl (for conversations recorded before `events` list existed)
    tele = Path.home() / ".gemini/antigravity/scratch/context-proxy/logs/hook_telemetry.jsonl"
    if tele.is_file():
        try:
            for line in tele.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("conversation_id") != cid:
                    continue
                sidx = ev.get("step_idx")
                if isinstance(sidx, int) and sidx not in out:
                    lbl = Path(str(ev.get("file") or ev.get("tool") or "item")).name
                    out[sidx] = (int(ev.get("tokens_saved") or 0), f"{ev.get('action')}:{lbl}")
        except Exception:
            pass

    return out


def _infer_step_saving_from_content(content: str) -> tuple[int, str] | None:
    """Fallback parser if a step was rewritten by hooks before state.json recorded step_idx."""
    m = _SAVED_PATCH_RE.search(content)
    if m:
        raw = int(m.group(1).replace(",", ""))
        # Stub is ~220 tok
        return max(0, raw - 220), "unchanged_stub"
    m2 = _SAVED_DIFF_RE.search(content)
    if m2:
        raw = int(m2.group(1).replace(",", ""))
        actual = max(1, len(content) // 4)
        return max(0, raw - actual), "patch_diff"
    m3 = _SAVED_CMD_RE.search(content)
    if m3:
        raw_full = int(m3.group(1).replace(",", ""))
        preview_cap = min(raw_full, 2600)
        actual = max(1, len(content) // 4)
        return max(0, preview_cap - actual), "swap_command_output"
    return None


def analyze_conversation_ledger(conv_dir: Path) -> ConversationLedger | None:
    """Build a per-user-prompt 'Supposed to Read vs Actually Read' ledger for one conversation."""
    logs_dir = conv_dir / ".system_generated" / "logs"
    tp = logs_dir / "transcript_full.jsonl"
    if not tp.is_file():
        tp = logs_dir / "transcript.jsonl"
    if not tp.is_file():
        return None

    step_savings = _load_step_savings_map(conv_dir)
    rows_raw = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]

    ledger_rows: list[PromptLedgerRow] = []
    model_name = "unknown"

    # Active cumulative savings currently sitting in the prompt prefix:
    # - active_prefix_saved: PostToolUse file stubs / diffs / command trims (resets on /compact)
    # - active_compact_saved: Prompt tokens permanently shed by `/compact` checkpoints
    active_prefix_saved = 0
    active_compact_saved = 0
    pending_compact_pre_tok = 0
    prev_prompt_tok = 0

    cur_prompt_num = 0
    cur_preview = ""
    cur_calls = 0
    cur_actual = 0
    cur_supposed = 0
    cur_hook_saved = 0
    cur_compact_saved = 0
    cur_cache = 0
    cur_out = 0
    cur_events: list[str] = []

    def _flush_prompt() -> None:
        if cur_prompt_num == 0 or cur_calls == 0:
            return
        saved = max(0, cur_supposed - cur_actual)
        pct = (saved / cur_supposed * 100.0) if cur_supposed > 0 else 0.0
        ledger_rows.append(
            PromptLedgerRow(
                prompt_num=cur_prompt_num,
                user_preview=cur_preview,
                model_calls=cur_calls,
                supposed_to_read=cur_supposed,
                actually_read=cur_actual,
                saved_tokens=saved,
                saved_pct=round(pct, 1),
                cache_read_tokens=cur_cache,
                output_tokens=cur_out,
                hook_saved_tokens=cur_hook_saved,
                compact_saved_tokens=cur_compact_saved,
                hook_events=list(cur_events),
            )
        )

    for row in rows_raw:
        rtype = str(row.get("type") or "")
        sidx = int(row.get("step_index") or -1)

        if "COMPACT" in rtype.upper() or "CHECKPOINT" in rtype.upper():
            cp_total = int(row.get("input_tokens") or 0) + int(row.get("cache_read_tokens") or 0)
            pre_tok = max(cp_total, prev_prompt_tok)
            if pre_tok > 0:
                pending_compact_pre_tok = pre_tok
            active_prefix_saved = 0
            continue

        if rtype == "USER_INPUT":
            _flush_prompt()
            cur_prompt_num += 1
            cur_preview = _extract_user_preview(str(row.get("content", "")))
            cur_calls = 0
            cur_actual = 0
            cur_supposed = 0
            cur_hook_saved = 0
            cur_compact_saved = 0
            cur_cache = 0
            cur_out = 0
            cur_events = []

        elif rtype == "PLANNER_RESPONSE" and row.get("status") != "CANCELED":
            if row.get("model"):
                model_name = str(row["model"])
            in_t = int(row.get("input_tokens") or 0)
            cr_t = int(row.get("cache_read_tokens") or 0)
            out_t = int(row.get("output_tokens") or 0)
            call_total = in_t + cr_t

            # Measure exact tokens shed by an explicit CHECKPOINT/COMPACT step
            if pending_compact_pre_tok > 0 and call_total > 0:
                shed = max(0, pending_compact_pre_tok - call_total)
                if shed >= 10_000:
                    active_compact_saved += shed
                    cur_events.append(f"-{shed:,}/call (/compact)")
                pending_compact_pre_tok = 0
            # Fallback: detect compaction via >35% (>=10K) sharp drop in prompt size
            elif (
                prev_prompt_tok >= 20_000
                and call_total > 0
                and call_total < int(prev_prompt_tok * 0.65)
                and (prev_prompt_tok - call_total) >= 10_000
            ):
                shed = prev_prompt_tok - call_total
                active_prefix_saved = 0
                active_compact_saved += shed
                cur_events.append(f"-{shed:,}/call (/compact)")

            if call_total > 0:
                prev_prompt_tok = call_total

            cur_calls += 1
            cur_actual += call_total
            cur_hook_saved += active_prefix_saved
            cur_compact_saved += active_compact_saved
            cur_supposed += call_total + active_prefix_saved + active_compact_saved
            cur_cache += cr_t
            cur_out += out_t

        elif rtype == "GENERIC":
            saving = step_savings.get(sidx)
            if saving is None:
                saving = _infer_step_saving_from_content(str(row.get("content", "")))
            if saving is not None and saving[0] > 0:
                active_prefix_saved += saving[0]
                cur_events.append(f"-{saving[0]:,} ({saving[1]})")

    _flush_prompt()

    if not ledger_rows:
        return None

    tot_sup = sum(r.supposed_to_read for r in ledger_rows)
    tot_act = sum(r.actually_read for r in ledger_rows)
    tot_sav = max(0, tot_sup - tot_act)
    tot_pct = (tot_sav / tot_sup * 100.0) if tot_sup > 0 else 0.0
    tot_out = sum(r.output_tokens for r in ledger_rows)
    tot_hook_sav = sum(r.hook_saved_tokens for r in ledger_rows)
    tot_compact_sav = sum(r.compact_saved_tokens for r in ledger_rows)

    return ConversationLedger(
        conversation_id=conv_dir.name,
        model=model_name,
        rows=ledger_rows,
        total_supposed=tot_sup,
        total_actually_read=tot_act,
        total_saved=tot_sav,
        total_saved_pct=round(tot_pct, 1),
        total_output=tot_out,
        total_hook_saved=tot_hook_sav,
        total_compact_saved=tot_compact_sav,
    )


def find_conversations(brain_dir: Path, prefix: str | None = None, limit: int = 5) -> list[Path]:
    if not brain_dir.is_dir():
        return []
    candidates = [
        d for d in brain_dir.iterdir()
        if d.is_dir() and (d / ".system_generated" / "logs").is_dir()
    ]
    if prefix:
        candidates = [d for d in candidates if d.name.startswith(prefix)]
    candidates.sort(
        key=lambda d: (d / ".system_generated" / "logs").stat().st_mtime,
        reverse=True,
    )
    return candidates[:limit]


def render_ledger_terminal(ledger: ConversationLedger, console: Console | None = None) -> None:
    out = console or Console()
    table = Table(
        title=f"Token Ledger: {ledger.conversation_id[:8]} ({ledger.model})",
        show_lines=False,
    )
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Prompt")
    table.add_column("Calls", justify="right", style="dim")
    table.add_column("Supposed to Read", justify="right")
    table.add_column("Actually Read", justify="right", style="bold green")
    table.add_column("Saved", justify="right", style="bold yellow")
    table.add_column("Saved %", justify="right", style="yellow")
    table.add_column("Hook Actions")

    for r in ledger.rows:
        table.add_row(
            str(r.prompt_num),
            r.user_preview,
            str(r.model_calls),
            f"{r.supposed_to_read:,}",
            f"{r.actually_read:,}",
            f"-{r.saved_tokens:,}" if r.saved_tokens else "0",
            f"-{r.saved_pct:.1f}%" if r.saved_tokens else "0.0%",
            ", ".join(r.hook_events[:2])[:42],
        )

    out.print(table)
    breakdown = ""
    if ledger.total_compact_saved > 0 or ledger.total_hook_saved > 0:
        breakdown = f" [dim](hooks: {ledger.total_hook_saved:,} | /compact: {ledger.total_compact_saved:,})[/dim]"
    out.print(
        f"  [bold]Total ({len(ledger.rows)} prompts):[/bold] "
        f"Supposed to read [bold]{ledger.total_supposed:,}[/bold] tok → "
        f"Actually read [bold green]{ledger.total_actually_read:,}[/bold green] tok  |  "
        f"Saved [bold yellow]{ledger.total_saved:,} tok (-{ledger.total_saved_pct:.1f}%)[/bold yellow]{breakdown}  |  "
        f"Output: {ledger.total_output:,} tok\n"
    )


def write_html_dashboard(ledgers: list[ConversationLedger], output_path: Path) -> Path:
    """Write a standalone dark-mode HTML dashboard showing per-prompt supposed vs actual tokens."""
    grand_sup = sum(l.total_supposed for l in ledgers)
    grand_act = sum(l.total_actually_read for l in ledgers)
    grand_sav = max(0, grand_sup - grand_act)
    grand_pct = (grand_sav / grand_sup * 100.0) if grand_sup > 0 else 0.0
    grand_hook = sum(l.total_hook_saved for l in ledgers)
    grand_compact = sum(l.total_compact_saved for l in ledgers)

    sections: list[str] = []
    for l in ledgers:
        tr_list: list[str] = []
        for r in l.rows:
            bar_w = int(min(100, (r.actually_read / r.supposed_to_read * 100))) if r.supposed_to_read else 100
            tr_list.append(
                f"<tr>"
                f"<td class='num'>{r.prompt_num}</td>"
                f"<td>{html.escape(r.user_preview)}</td>"
                f"<td class='num'>{r.model_calls}</td>"
                f"<td class='num'>{r.supposed_to_read:,}</td>"
                f"<td class='num green'>{r.actually_read:,}</td>"
                f"<td class='num yellow'>-{r.saved_tokens:,} ({r.saved_pct:.1f}%)</td>"
                f"<td><div class='bar'><div class='fill' style='width:{bar_w}%'></div></div></td>"
                f"<td class='dim'>{html.escape(', '.join(r.hook_events))}</td>"
                f"</tr>"
            )
        sections.append(
            f"<section>"
            f"<h2>Session <code>{html.escape(l.conversation_id[:12])}</code> "
            f"<span class='badge'>{html.escape(l.model)}</span> "
            f"<span class='saved-badge'>-{l.total_saved:,} tok (-{l.total_saved_pct:.1f}%)</span></h2>"
            f"<table><thead><tr>"
            f"<th>#</th><th>Prompt</th><th>Calls</th><th>Supposed to Read</th>"
            f"<th>Actually Read</th><th>Saved</th><th>Read Ratio</th><th>Hook Events</th>"
            f"</tr></thead><tbody>{''.join(tr_list)}</tbody></table>"
            f"</section>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Context Proxy — Token Scorecard</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 28px; }}
  h1 {{ margin: 0 0 18px; font-size: 22px; }}
  h2 {{ font-size: 16px; margin: 26px 0 10px; display: flex; align-items: center; gap: 10px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; }}
  .card .k {{ font-size: 12px; color: #8b949e; text-transform: uppercase; letter-spacing: .04em; }}
  .card .v {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .green {{ color: #3fb950; }} .yellow {{ color: #d29922; }} .dim {{ color: #8b949e; font-size: 12px; }}
  .badge {{ background: #21262d; padding: 2px 8px; border-radius: 99px; font-size: 12px; color: #8b949e; }}
  .saved-badge {{ background: #2d2000; color: #e3b341; padding: 2px 10px; border-radius: 99px; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #21262d; text-align: left; }}
  th {{ background: #1c2128; color: #8b949e; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bar {{ width: 90px; height: 8px; background: #30363d; border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; background: #3fb950; }}
</style></head><body>
  <h1>Context Proxy — Supposed to Read vs Actually Read</h1>
  <div class="cards">
    <div class="card"><div class="k">Supposed to Read</div><div class="v">{grand_sup:,}</div></div>
    <div class="card"><div class="k">Actually Read</div><div class="v green">{grand_act:,}</div></div>
    <div class="card"><div class="k">Tokens Saved</div><div class="v yellow">-{grand_sav:,}</div><div class="dim">hooks: {grand_hook:,} &middot; /compact: {grand_compact:,}</div></div>
    <div class="card"><div class="k">Reduction</div><div class="v yellow">-{grand_pct:.1f}%</div></div>
  </div>
  {''.join(sections)}
</body></html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def run_stats_cli(
    conversation_prefix: str | None = None,
    limit: int = 1,
    html_out: Path | None = None,
    brain_dir: Path | None = None,
) -> list[ConversationLedger]:
    console = Console()
    bdir = brain_dir or (Path.home() / ".gemini" / "antigravity" / "brain")
    dirs = find_conversations(bdir, prefix=conversation_prefix, limit=limit)
    ledgers: list[ConversationLedger] = []
    for d in dirs:
        lg = analyze_conversation_ledger(d)
        if lg is not None:
            ledgers.append(lg)
            render_ledger_terminal(lg, console=console)

    if not ledgers:
        console.print("[yellow]No matching conversations found.[/yellow]")
        return []

    if html_out is not None:
        out_path = write_html_dashboard(ledgers, html_out)
        console.print(f"[bold cyan]HTML dashboard written to:[/bold cyan] {out_path.resolve()}")
    return ledgers
