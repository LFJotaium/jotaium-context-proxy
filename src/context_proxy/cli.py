"""Command-line interface for the Local Context Proxy (Stage 1 Observer)."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.panel import Panel

from .app import create_app
from .benchmark import run_benchmark
from .config import ProxyConfig
from .demo import run_demo
from .hooks import run_hook_cli
from .live_test import run_live_test
from .replay import replay_transcript
from .reporter import inspect_jsonl_log
from .stats import run_stats_cli
from .tokenizer import tokenizer_backend


def _cmd_serve(args: argparse.Namespace) -> None:
    cfg = ProxyConfig(
        stage=args.stage,
        host=args.host,
        port=args.port,
        anthropic_upstream=args.anthropic_upstream.rstrip("/"),
        openai_upstream=args.openai_upstream.rstrip("/"),
        log_dir=Path(args.log_dir),
        log_filename=args.log_file,
        print_terminal=not args.quiet,
        cache_ttl_seconds=args.ttl,
        compaction_dead_ratio_threshold=args.compaction_threshold,
        cache_swap_dir=Path(args.swap_dir),
        stage3_keep_recent_messages=args.keep_recent,
        max_spend_usd=args.max_spend_usd,
    )
    app = create_app(config=cfg)

    stage_labels = {
        1: ("Stage 1: The Observer (Zero-Mutation)", "cyan"),
        2: ("Stage 2: Stability Layout + Append-Only <PATCH>", "green"),
        3: ("Stage 3: Compaction + Virtual Memory Swap (.cache/)", "magenta"),
    }
    stage_label, border_style = stage_labels.get(cfg.stage, (f"Stage {cfg.stage}", "cyan"))
    console = Console()
    console.print(
        Panel(
            "\n".join(
                [
                    f"[bold]Mode:[/bold]                {stage_label}",
                    f"[bold]Listening:[/bold]           http://{cfg.host}:{cfg.port}",
                    f"[bold]Anthropic upstream:[/bold]  {cfg.anthropic_upstream}  ([cyan]POST /v1/messages[/cyan])",
                    f"[bold]OpenAI upstream:[/bold]     {cfg.openai_upstream}  ([cyan]POST /v1/chat/completions[/cyan])",
                    f"[bold]Tokenizer backend:[/bold]   {tokenizer_backend()}",
                    f"[bold]JSONL telemetry log:[/bold] {cfg.log_path.resolve()}",
                    f"[bold]VM Swap directory:[/bold]   {cfg.cache_swap_dir.resolve()} (keep last {cfg.stage3_keep_recent_messages} msgs)",
                    f"[bold]Hard spend cap:[/bold]      {f'${cfg.max_spend_usd:.2f} USD' if cfg.max_spend_usd is not None else 'unlimited'}",
                    f"[bold]Observer API:[/bold]        http://{cfg.host}:{cfg.port}/_observer/sessions",
                    "",
                    "[dim]Point your coding agent at this proxy:[/dim]",
                    f"  [green]export ANTHROPIC_BASE_URL=http://{cfg.host}:{cfg.port}[/green]",
                    f"  [green]export OPENAI_BASE_URL=http://{cfg.host}:{cfg.port}/v1[/green]",
                ]
            ),
            title=f"Local Context Proxy — {stage_label}",
            border_style=border_style,
            expand=False,
        )
    )

    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


def _cmd_inspect(args: argparse.Namespace) -> None:
    inspect_jsonl_log(Path(args.log_path))


def _cmd_demo(args: argparse.Namespace) -> None:
    run_demo(provider=args.provider, log_path=Path(args.log_file))


def _cmd_replay(args: argparse.Namespace) -> None:
    replay_transcript(
        transcript_path=Path(args.transcript_path),
        log_path=Path(args.log_file),
        verbose_panels=args.verbose,
    )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    transcripts = [Path(p) for p in (args.transcript or [])]
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    run_benchmark(
        transcript_paths=transcripts,
        include_synthetic=not args.no_synthetic,
        stages=stages,
        keep_recent=args.keep_recent,
    )


def _cmd_live_test(args: argparse.Namespace) -> None:
    run_live_test(
        provider=args.provider,
        model=args.model,
        max_spend_usd=args.max_spend_usd,
        anthropic_upstream=args.anthropic_upstream,
        openai_upstream=args.openai_upstream,
        swap_dir=Path(args.swap_dir),
        log_file=Path(args.log_file),
    )


def _cmd_hook(args: argparse.Namespace) -> None:
    run_hook_cli(args.event)


def _cmd_stats(args: argparse.Namespace) -> None:
    run_stats_cli(
        conversation_prefix=args.conversation,
        limit=args.last,
        html_out=Path(args.html) if args.html else None,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-proxy",
        description="Local Context Proxy — Stage 1 Observer for LLM prompt caching & dead-weight telemetry",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the local HTTP proxy (Stage 1, 2, or 3)")
    p_serve.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="1 = Observer, 2 = Stability + <PATCH>, 3 = Compaction + .cache/ VM Swap",
    )
    p_serve.add_argument(
        "--swap-dir",
        default="./.cache",
        help="Directory for Stage 3 deterministic virtual memory swap files (default: ./.cache)",
    )
    p_serve.add_argument(
        "--keep-recent",
        type=int,
        default=12,
        help="Number of most recent messages protected from Stage 3 compaction (default: 12)",
    )
    p_serve.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help="Hard cumulative USD spend cap (blocks upstream calls with HTTP 429 before exceeding)",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_serve.add_argument(
        "--anthropic-upstream",
        default="https://api.anthropic.com",
        help="Anthropic API upstream base URL",
    )
    p_serve.add_argument(
        "--openai-upstream",
        default="https://api.openai.com",
        help="OpenAI API upstream base URL",
    )
    p_serve.add_argument("--log-dir", default="./logs", help="Directory for JSONL turn logs")
    p_serve.add_argument("--log-file", default="turns.jsonl", help="JSONL filename")
    p_serve.add_argument("--ttl", type=float, default=300.0, help="Provider cache TTL in seconds (default: 300)")
    p_serve.add_argument(
        "--compaction-threshold",
        type=float,
        default=0.40,
        help="Dead-weight ratio threshold for Stage 3 compaction alert (default: 0.40)",
    )
    p_serve.add_argument("--quiet", action="store_true", help="Disable live terminal turn panels")
    p_serve.set_defaults(func=_cmd_serve)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect and summarize a recorded JSONL turn log")
    p_inspect.add_argument(
        "log_path",
        nargs="?",
        default="./logs/turns.jsonl",
        help="Path to JSONL turn log (default: ./logs/turns.jsonl)",
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run a self-contained multi-turn coding-agent simulation through the Stage 1 proxy",
    )
    p_demo.add_argument(
        "--provider",
        choices=["anthropic", "openai", "both"],
        default="both",
        help="Which protocol(s) to simulate (default: both)",
    )
    p_demo.add_argument(
        "--log-file",
        default="./logs/demo_turns.jsonl",
        help="Where to write the demo JSONL log",
    )
    p_demo.set_defaults(func=_cmd_demo)

    # replay-transcript
    p_replay = sub.add_parser(
        "replay-transcript",
        help="Replay a real Antigravity transcript_full.jsonl through the live Stage 1 proxy",
    )
    p_replay.add_argument("transcript_path", help="Path to transcript_full.jsonl")
    p_replay.add_argument(
        "--log-file",
        default="./logs/transcript_replay.jsonl",
        help="Where to write the replay JSONL telemetry",
    )
    p_replay.add_argument(
        "--verbose",
        action="store_true",
        help="Also print individual per-turn panels during replay",
    )
    p_replay.set_defaults(func=_cmd_replay)

    # benchmark
    p_bench = sub.add_parser(
        "benchmark",
        help="A/B/C benchmark Stage 1 vs Stage 2 vs Stage 3 across workloads & real transcripts",
    )
    p_bench.add_argument(
        "--transcript",
        action="append",
        help="Path to a real Antigravity transcript_full.jsonl (repeatable)",
    )
    p_bench.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Skip synthetic workloads and benchmark only provided --transcript files",
    )
    p_bench.add_argument(
        "--stages",
        default="1,2,3",
        help="Comma-separated stages to compare (default: 1,2,3)",
    )
    p_bench.add_argument(
        "--keep-recent",
        type=int,
        default=12,
        help="Protected recent message count for Stage 3 (default: 12)",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    # live-test
    p_live = sub.add_parser(
        "live-test",
        help="Run a real 6-turn production smoke test against Anthropic or OpenAI with a hard USD cap",
    )
    p_live.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        required=True,
        help="Live API provider to test (uses ANTHROPIC_API_KEY or OPENAI_API_KEY)",
    )
    p_live.add_argument(
        "--model",
        default=None,
        help="Model override (default: claude-haiku-4-5 for Anthropic, gpt-4o-mini for OpenAI)",
    )
    p_live.add_argument(
        "--max-spend-usd",
        type=float,
        default=1.00,
        help="Hard dollar cap enforced pre-flight by the proxy (default: 1.00)",
    )
    p_live.add_argument("--anthropic-upstream", default="https://api.anthropic.com")
    p_live.add_argument("--openai-upstream", default="https://api.openai.com")
    p_live.add_argument("--swap-dir", default="./.cache/live_test")
    p_live.add_argument("--log-file", default="./logs/live_test.jsonl")
    p_live.set_defaults(func=_cmd_live_test)

    # hook (Antigravity lifecycle hook entrypoint)
    p_hook = sub.add_parser(
        "hook",
        help="Antigravity lifecycle hook handler (reads stdin JSON, prints strict protojson stdout)",
    )
    p_hook.add_argument(
        "event",
        choices=["post-tool-use", "pre-invocation", "post-invocation"],
        help="Hook event type",
    )
    p_hook.set_defaults(func=_cmd_hook)

    # stats (per-prompt Supposed to Read vs Actually Read scorecard + HTML dashboard)
    p_stats = sub.add_parser(
        "stats",
        help="Show per-prompt 'Supposed to Read vs Actually Read' token scorecard and optional HTML dashboard",
    )
    p_stats.add_argument(
        "--conversation",
        default=None,
        help="Conversation ID prefix (default: latest)",
    )
    p_stats.add_argument(
        "--last",
        type=int,
        default=1,
        help="Number of recent conversations to show (default: 1)",
    )
    p_stats.add_argument(
        "--html",
        default=None,
        help="Write a dark-mode HTML dashboard to this path (e.g. logs/token_report.html)",
    )
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
