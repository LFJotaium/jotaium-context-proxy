"""Observer + Stage 2 + Stage 3 coordinator.

Pipeline per intercepted turn:
  1. Resolve session against incoming request
  2. Stage 2 (if stage >= 2): Stability Layout + Append-Only `<PATCH>` diffs
  3. Stage 3 (if stage >= 3): TTL-piggyback & dead-weight Compaction + `.cache/` VM Swap
  4. Prefix hash diffing & dead-weight analysis on the final wire payload
  5. Telemetry persistence + terminal rendering
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .budget import BudgetGuard
from .config import ProxyConfig
from .dead_weight import analyze_dead_weight
from .models import (
    CanonicalRequest,
    DeadWeightSummary,
    PrefixAnalysis,
    ProviderFormat,
    ProviderUsage,
    Stage2Summary,
    Stage3Summary,
    TurnReport,
    UnitKind,
)
from .parsers import parse_request
from .prefix import analyze_prefix
from .reporter import TelemetryReporter
from .session import SessionState, SessionTracker
from .stage2 import StabilityPatchEngine
from .stage3 import CompactionEngine


@dataclass
class PendingTurn:
    """In-flight turn state created before forwarding to the upstream LLM."""

    session: SessionState
    request: CanonicalRequest
    turn_number: int
    prefix: PrefixAnalysis
    dead_weight: DeadWeightSummary
    started_monotonic: float
    stage2: Stage2Summary | None = None
    stage3: Stage3Summary | None = None
    wire_payload: dict[str, Any] | None = None
    wire_body_bytes: bytes | None = None


class ContextObserver:
    """Orchestrates Stage 1 observation and optional Stage 2 / Stage 3 rewriting."""

    def __init__(
        self,
        config: ProxyConfig | None = None,
        reporter: TelemetryReporter | None = None,
        sessions: SessionTracker | None = None,
        stage2_engine: StabilityPatchEngine | None = None,
        stage3_engine: CompactionEngine | None = None,
        budget_guard: BudgetGuard | None = None,
    ) -> None:
        self.config = config or ProxyConfig()
        self.sessions = sessions or SessionTracker()
        self.reporter = reporter or TelemetryReporter(
            log_path=self.config.log_path,
            print_terminal=self.config.print_terminal,
        )
        self.stage2_engine = stage2_engine or StabilityPatchEngine(self.config)
        self.stage3_engine = stage3_engine or CompactionEngine(self.config)
        self.budget = budget_guard or BudgetGuard(max_spend_usd=self.config.max_spend_usd)

    def begin_turn(
        self,
        provider: ProviderFormat,
        payload: dict[str, Any],
        endpoint: str,
        explicit_session_id: str | None = None,
        now_monotonic: float | None = None,
    ) -> PendingTurn:
        """Analyze (and in Stages 2/3, rewrite) an incoming request before forwarding upstream."""
        now = time.monotonic() if now_monotonic is None else now_monotonic

        raw_canonical = parse_request(
            provider=provider,
            payload=payload,
            endpoint=endpoint,
            explicit_session_id=explicit_session_id,
        )
        session = self.sessions.resolve_session(raw_canonical)
        next_turn_number = session.turn_count + 1
        seconds_since_prev = (
            now - session.last_turn_monotonic
            if session.last_turn_monotonic is not None
            else None
        )

        stage2_summary: Stage2Summary | None = None
        stage3_summary: Stage3Summary | None = None
        wire_payload: dict[str, Any] | None = None
        wire_body_bytes: bytes | None = None

        if self.config.stage >= 2:
            wire_payload, stage2_summary = self.stage2_engine.rewrite(
                session_id=session.session_id,
                provider=provider,
                payload=payload,
                raw_prompt_tokens=raw_canonical.total_tokens,
            )
            canonical = parse_request(
                provider=provider,
                payload=wire_payload,
                endpoint=endpoint,
                explicit_session_id=explicit_session_id,
            )
            stage2_summary.rewritten_prompt_tokens = canonical.total_tokens
            stage2_summary.tokens_saved = raw_canonical.total_tokens - canonical.total_tokens

            if self.config.stage >= 3:
                layout = self.stage2_engine.get_layout(session.session_id)
                if layout is not None:
                    compacted_payload, stage3_summary = self.stage3_engine.maybe_compact(
                        session_id=session.session_id,
                        turn_number=next_turn_number,
                        provider=provider,
                        wire_payload=wire_payload,
                        layout=layout,
                        current_prompt_tokens=canonical.total_tokens,
                        seconds_since_prev=seconds_since_prev,
                    )
                    if stage3_summary.compacted_this_turn:
                        wire_payload = compacted_payload
                        canonical = parse_request(
                            provider=provider,
                            payload=wire_payload,
                            endpoint=endpoint,
                            explicit_session_id=explicit_session_id,
                        )
                        stage3_summary.post_compaction_tokens = canonical.total_tokens
                        stage3_summary.tokens_reclaimed = max(
                            0,
                            stage3_summary.pre_compaction_tokens - canonical.total_tokens,
                        )

            wire_body_bytes = json.dumps(
                wire_payload, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        else:
            canonical = raw_canonical

        prefix = analyze_prefix(
            prev=session.last_request,
            curr=canonical,
            seconds_since_prev=seconds_since_prev,
            config=self.config,
        )
        dead_weight = analyze_dead_weight(
            req=canonical,
            prefix=prefix,
            config=self.config,
        )
        return PendingTurn(
            session=session,
            request=canonical,
            turn_number=next_turn_number,
            prefix=prefix,
            dead_weight=dead_weight,
            started_monotonic=now,
            stage2=stage2_summary,
            stage3=stage3_summary,
            wire_payload=wire_payload,
            wire_body_bytes=wire_body_bytes,
        )

    def finish_turn(
        self,
        pending: PendingTurn,
        provider_usage: ProviderUsage | None = None,
        http_status: int | None = None,
        now_monotonic: float | None = None,
    ) -> TurnReport:
        """Finalize the turn with upstream response stats, persist state, and emit telemetry."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        latency_ms = max(0.0, (now - pending.started_monotonic) * 1000.0)
        msg_count = sum(1 for u in pending.request.units if u.kind == UnitKind.MESSAGE)

        turn_cost_usd: float | None = None
        if http_status is not None and 200 <= http_status < 300:
            turn_cost_usd = self.budget.record_turn_cost(
                model=pending.request.model,
                usage=provider_usage,
                fallback_prompt_tokens=pending.request.total_tokens,
            )

        report = TurnReport(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            session_id=pending.session.session_id,
            turn_number=pending.turn_number,
            provider=pending.request.provider,
            endpoint=pending.request.endpoint,
            model=pending.request.model,
            stream=pending.request.stream,
            stage=self.config.stage,
            total_prompt_tokens=pending.request.total_tokens,
            total_prompt_bytes=pending.request.total_bytes,
            unit_count=len(pending.request.units),
            message_count=msg_count,
            cache_control_breakpoints=pending.request.cache_control_breakpoints,
            prefix=pending.prefix,
            dead_weight=pending.dead_weight,
            stage2=pending.stage2,
            stage3=pending.stage3,
            provider_usage=provider_usage,
            turn_cost_usd=round(turn_cost_usd, 6) if turn_cost_usd is not None else None,
            cumulative_spend_usd=round(self.budget.spent_usd, 6),
            http_status=http_status,
            latency_ms=round(latency_ms, 1),
        )

        self.sessions.record_turn(
            session=pending.session,
            req=pending.request,
            report=report,
            now_monotonic=now,
        )
        self.reporter.emit(report)
        return report
