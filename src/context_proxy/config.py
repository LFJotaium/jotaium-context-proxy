"""Configuration for the Local Context Proxy."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class ProxyConfig:
    """Runtime settings for Stage 1 Observer & future stages."""

    host: str = field(default_factory=lambda: os.getenv("CONTEXT_PROXY_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("CONTEXT_PROXY_PORT", 8787))

    anthropic_upstream: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_UPSTREAM", "https://api.anthropic.com").rstrip("/")
    )
    openai_upstream: str = field(
        default_factory=lambda: os.getenv("OPENAI_UPSTREAM", "https://api.openai.com").rstrip("/")
    )

    log_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CONTEXT_PROXY_LOG_DIR", "./logs"))
    )
    log_filename: str = field(
        default_factory=lambda: os.getenv("CONTEXT_PROXY_LOG_FILE", "turns.jsonl")
    )
    print_terminal: bool = True

    # Stage control (1 = Observer, 2 = Stability + <PATCH>, 3 = Compaction + Virtual Memory Swap)
    stage: int = field(default_factory=lambda: _env_int("CONTEXT_PROXY_STAGE", 1))
    stage2_patch_max_ratio: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_PATCH_MAX_RATIO", 0.72)
    )
    stage2_min_file_tokens: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_MIN_FILE_TOKENS", 80)
    )
    stage2_patch_write_calls: bool = True
    stage2_inject_protocol_hint: bool = True

    # Stage 3 Compaction + Virtual Memory Swap settings
    cache_swap_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CONTEXT_PROXY_SWAP_DIR", ".cache"))
    )
    stage3_keep_recent_messages: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_KEEP_RECENT_MSGS", 12)
    )
    stage3_swap_min_tokens: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_SWAP_MIN_TOKENS", 120)
    )
    stage3_min_reclaim_tokens: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_MIN_RECLAIM_TOKENS", 2500)
    )
    stage3_ttl_min_reclaim_tokens: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_TTL_MIN_RECLAIM_TOKENS", 600)
    )
    stage3_min_turns_between_compactions: int = field(
        default_factory=lambda: _env_int("CONTEXT_PROXY_COMPACT_COOLDOWN_TURNS", 8)
    )
    stage3_persist_swap_files: bool = True

    # Prompt cache economics & TTL parameters
    cache_ttl_seconds: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_CACHE_TTL_SECONDS", 300.0)
    )
    cache_discount_multiplier: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_CACHE_DISCOUNT", 0.10)
    )
    compaction_dead_ratio_threshold: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_COMPACTION_THRESHOLD", 0.40)
    )
    ttl_warning_remaining_seconds: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_TTL_WARNING_SECONDS", 45.0)
    )

    # Dead-weight detection tuning
    stale_error_min_tokens: int = 120
    stale_error_min_age_turns: int = 2
    stale_tool_min_tokens: int = 350
    stale_tool_min_age_turns: int = 3
    duplicate_min_tokens: int = 100

    # Upstream HTTP timeout (seconds) & optional hard dollar spend cap
    upstream_timeout_seconds: float = field(
        default_factory=lambda: _env_float("CONTEXT_PROXY_UPSTREAM_TIMEOUT", 300.0)
    )
    max_spend_usd: float | None = field(
        default_factory=lambda: (
            _env_float("CONTEXT_PROXY_MAX_SPEND_USD", 0.0)
            if os.getenv("CONTEXT_PROXY_MAX_SPEND_USD")
            else None
        )
    )

    @property
    def log_path(self) -> Path:
        return self.log_dir / self.log_filename
