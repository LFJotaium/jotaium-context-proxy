"""Terminal live renderer, JSONL telemetry writer, and offline log inspector."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .models import BreakReason, TurnReport


class TelemetryReporter:
    """Writes every TurnReport to JSONL and prints concise live panels to the terminal."""

    def __init__(
        self,
        log_path: Path | None = None,
        print_terminal: bool = True,
        console: Console | None = None,
    ) -> None:
        self.log_path = log_path
        self.print_terminal = print_terminal
        self.console = console or Console()
        self._lock = threading.Lock()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, report: TurnReport) -> None:
        with self._lock:
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(report.model_dump_json() + "\n")
            if self.print_terminal:
                self.render_turn(report)

    def render_turn(self, report: TurnReport) -> None:
        p = report.prefix
        dw = report.dead_weight

        if p.is_cold_start:
            status_badge = "[bold cyan]COLD START[/bold cyan]"
            border = "cyan"
        elif p.is_full_cache_hit:
            status_badge = f"[bold green]CACHE HIT ({p.cache_hit_ratio:.0%})[/bold green]"
            border = "green"
        elif p.break_reason == BreakReason.TTL_EXPIRED:
            status_badge = "[bold yellow]TTL EXPIRED[/bold yellow]"
            border = "yellow"
        else:
            status_badge = (
                f"[bold red]CACHE BREAK ({p.break_reason.value.upper()})[/bold red]"
            )
            border = "red"

        lines: list[str] = []
        lines.append(
            f"Status: {status_badge}  |  "
            f"Prompt: [bold]{report.total_prompt_tokens:,}[/bold] tok "
            f"({report.message_count} msgs, {report.total_prompt_bytes:,} B)"
        )

        # Prefix breakdown
        if p.is_cold_start:
            lines.append(
                f"Prefix: building cache with {report.total_prompt_tokens:,} tok "
                f"(cost: {p.effective_cost_tokens:,.1f} tok-eq)"
            )
        else:
            ttl_str = (
                f", TTL left: {p.ttl_remaining_seconds:.0f}s"
                if p.ttl_remaining_seconds is not None
                else ""
            )
            lines.append(
                f"Prefix: [green]{p.cached_prefix_tokens:,} cached (0.1x)[/green] | "
                f"[red]{p.invalidated_prev_tokens:,} invalidated (1.0x)[/red] | "
                f"[cyan]{p.new_append_tokens:,} new (1.0x)[/cyan]{ttl_str}"
            )
            if p.cache_miss_penalty_tokens > 0:
                lines.append(
                    f"Break:  [bold red]{escape(p.break_detail or '')}[/bold red]  "
                    f"(penalty: [bold red]+{p.cache_miss_penalty_tokens:,.1f} tok-eq[/bold red])"
                )
            elif p.break_detail:
                lines.append(f"Detail: [dim]{escape(p.break_detail)}[/dim]")

        # Provider ground-truth usage (if available)
        if report.provider_usage is not None:
            u = report.provider_usage
            prov_parts: list[str] = []
            if u.cache_read_input_tokens is not None:
                prov_parts.append(f"cache_read={u.cache_read_input_tokens:,}")
            if u.cache_creation_input_tokens:
                prov_parts.append(f"cache_write={u.cache_creation_input_tokens:,}")
            if u.input_tokens is not None:
                prov_parts.append(f"uncached_in={u.input_tokens:,}")
            if u.output_tokens is not None:
                prov_parts.append(f"out={u.output_tokens:,}")
            if prov_parts:
                lat = f" ({report.latency_ms:.0f}ms)" if report.latency_ms is not None else ""
                cost_part = (
                    f"  |  turn=${report.turn_cost_usd:.5f}, total=${report.cumulative_spend_usd or 0.0:.5f}"
                    if report.turn_cost_usd is not None
                    else ""
                )
                lines.append(f"API:    [dim]{', '.join(prov_parts)}{lat}{cost_part}[/dim]")

        # Dead weight section
        if dw.dead_weight_tokens > 0:
            ratio_style = "bold red" if dw.dead_weight_ratio >= 0.40 else "yellow"
            lines.append(
                f"Waste:  [{ratio_style}]{dw.dead_weight_tokens:,} dead tok "
                f"({dw.dead_weight_ratio:.1%} of prompt)[/{ratio_style}]  |  "
                f"0.1x rent: {dw.ongoing_rent_per_turn_tokens:,.1f} tok-eq/turn"
            )
            for finding in dw.findings[:4]:
                lines.append(
                    f"        • [magenta]{escape(finding.category.value)}[/magenta] "
                    f"@ {escape(finding.label)} ({finding.tokens:,} tok) — {escape(finding.reason)}"
                )
            if len(dw.findings) > 4:
                lines.append(f"        … +{len(dw.findings) - 4} more findings")
        else:
            lines.append("Waste:  [green]0 dead tokens detected[/green]")

        # Stage 2 rewrite telemetry (when active)
        if report.stage2 is not None and report.stage2.enabled:
            s2 = report.stage2
            delta_str = (
                f"[bold green]-{s2.tokens_saved:,} tok saved[/bold green]"
                if s2.tokens_saved > 0
                else f"[dim]{s2.tokens_saved:+,} tok[/dim]"
            )
            lines.append(
                f"Stage2: raw {s2.raw_prompt_tokens:,} → wire {s2.rewritten_prompt_tokens:,} ({delta_str})  |  "
                f"patches={s2.patches_emitted}, stubs={s2.unchanged_stubs_emitted}, "
                f"shielded={s2.in_place_mutations_shielded}, tracked={s2.files_tracked}"
            )
            for act in s2.actions[:3]:
                if act.kind.value != "pinned_file":
                    lines.append(f"        ↳ [cyan]{escape(act.kind.value)}[/cyan]: {escape(act.detail)}")

        # Stage 3 compaction telemetry (when active)
        if report.stage3 is not None and report.stage3.enabled:
            s3 = report.stage3
            if s3.compacted_this_turn:
                lines.append(
                    f"Stage3: [bold green]COMPACTED #{s3.compaction_number} ({s3.trigger.value})[/bold green] — "
                    f"{s3.pre_compaction_tokens:,} → {s3.post_compaction_tokens:,} tok "
                    f"([bold green]-{s3.tokens_reclaimed:,} reclaimed[/bold green], "
                    f"{s3.items_swapped} swapped to .cache/, {s3.files_baked} baked, "
                    f"last {s3.protected_tail_messages} msgs untouched)"
                )
            else:
                lines.append(
                    f"Stage3: [dim]monitoring ({s3.reclaimable_candidate_tokens:,} tok / "
                    f"{s3.reclaimable_ratio:.0%} reclaimable outside last {s3.protected_tail_messages} msgs)[/dim]"
                )
        elif dw.compaction_recommended:
            lines.append(
                f"Stage3: [bold yellow]COMPACTION PAYOFF READY[/bold yellow] — "
                f"{escape('; '.join(dw.compaction_reasons))}"
            )

        title = (
            f"Turn #{report.turn_number}  •  {report.session_id}  •  "
            f"{report.provider.value}:{report.model}"
            f"{' (stream)' if report.stream else ''}"
        )
        self.console.print(Panel("\n".join(lines), title=title, border_style=border, expand=False))


def inspect_jsonl_log(log_path: Path, console: Console | None = None) -> list[TurnReport]:
    """Read a JSONL observer log and render a complete multi-session audit table."""
    out = console or Console()
    if not log_path.exists():
        out.print(f"[bold red]Log file not found:[/bold red] {log_path}")
        return []

    reports: list[TurnReport] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                reports.append(TurnReport.model_validate_json(stripped))
            except Exception as exc:
                out.print(f"[yellow]Skipping malformed line {lineno}: {exc}[/yellow]")

    if not reports:
        out.print(f"[yellow]No turn records found in {log_path}[/yellow]")
        return []

    by_session: dict[str, list[TurnReport]] = defaultdict(list)
    for r in reports:
        by_session[r.session_id].append(r)

    for sid, turns in by_session.items():
        table = Table(
            title=f"Session Audit: {sid} ({turns[0].provider.value}:{turns[0].model})",
            show_lines=False,
        )
        table.add_column("Turn", justify="right", style="cyan")
        table.add_column("Prompt Tok", justify="right")
        table.add_column("Prefix Status")
        table.add_column("Cached", justify="right", style="green")
        table.add_column("Invalidated", justify="right", style="red")
        table.add_column("Miss Penalty", justify="right", style="red")
        table.add_column("Dead Weight", justify="right", style="yellow")
        table.add_column("Break / Top Finding")

        total_penalty = 0.0
        total_rent = 0.0
        breaks = 0

        for r in turns:
            p = r.prefix
            dw = r.dead_weight
            total_penalty += p.cache_miss_penalty_tokens
            total_rent += dw.ongoing_rent_per_turn_tokens

            if p.is_cold_start:
                status = Text("COLD START", style="cyan")
            elif p.is_full_cache_hit:
                status = Text("HIT 100%", style="bold green")
            else:
                breaks += 1
                status = Text(f"BREAK ({p.break_reason.value})", style="bold red")

            note = ""
            if not p.is_cold_start and not p.is_full_cache_hit and p.break_detail:
                note = p.break_detail
            elif dw.compaction_recommended:
                note = f"COMPACT: {dw.compaction_reasons[0]}"
            elif dw.findings:
                top = max(dw.findings, key=lambda f: f.tokens)
                note = f"{top.category.value}: {top.label} ({top.tokens:,} tok)"

            table.add_row(
                str(r.turn_number),
                f"{r.total_prompt_tokens:,}",
                status,
                f"{p.cached_prefix_tokens:,}",
                f"{p.invalidated_prev_tokens:,}",
                f"+{p.cache_miss_penalty_tokens:,.1f}" if p.cache_miss_penalty_tokens else "-",
                f"{dw.dead_weight_tokens:,} ({dw.dead_weight_ratio:.0%})",
                Text(note[:80]),
            )

        out.print(table)
        out.print(
            f"  [bold]Summary[/bold]: {len(turns)} turns | "
            f"[red]{breaks} cache break(s)[/red] | "
            f"Total miss penalty: [bold red]+{total_penalty:,.1f} tok-eq[/bold red] | "
            f"Cumulative 0.1x dead-weight rent: [yellow]{total_rent:,.1f} tok-eq[/yellow]\n"
        )

    return reports
