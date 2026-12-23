"""In-memory session tracker for correlating multi-turn LLM conversations."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from .models import CanonicalRequest, TurnReport


@dataclass
class SessionState:
    """Rolling state for one observed coding-agent session."""

    session_id: str
    provider: str
    model: str
    turn_count: int = 0
    last_request: CanonicalRequest | None = None
    last_turn_monotonic: float | None = None
    history: list[TurnReport] = field(default_factory=list)

    # Cumulative economics
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    total_invalidated_tokens: int = 0
    total_miss_penalty_tokens: float = 0.0
    total_dead_weight_rent_tokens: float = 0.0
    cache_breaks: int = 0
    full_cache_hits: int = 0

    def summary_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "provider": self.provider,
            "model": self.model,
            "turn_count": self.turn_count,
            "full_cache_hits": self.full_cache_hits,
            "cache_breaks": self.cache_breaks,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_invalidated_tokens": self.total_invalidated_tokens,
            "total_miss_penalty_tokens": round(self.total_miss_penalty_tokens, 1),
            "total_dead_weight_rent_tokens": round(self.total_dead_weight_rent_tokens, 1),
            "last_dead_weight_ratio": (
                self.history[-1].dead_weight.dead_weight_ratio if self.history else 0.0
            ),
        }


class SessionTracker:
    """Matches incoming requests to sessions and maintains per-session turn history."""

    def __init__(self, max_history_per_session: int = 200) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._max_history = max_history_per_session

    def resolve_session(self, req: CanonicalRequest) -> SessionState:
        """Find or create the session for `req`.

        Matching priority:
          1. Explicit `X-Context-Proxy-Session` header
          2. Active session with matching `first_user_hash` (so system-prompt edits
             still correlate to the same session and get caught as cache breaks!)
          3. Active session sharing >= 2 message block hashes with `req`
          4. Create a new session keyed deterministically by first user / system hash
        """
        if req.explicit_session_id:
            sid = req.explicit_session_id
            if sid not in self._sessions:
                self._sessions[sid] = SessionState(
                    session_id=sid, provider=req.provider.value, model=req.model
                )
            return self._sessions[sid]

        # Match by first_user_hash on the same provider
        if req.first_user_hash:
            candidates = [
                s
                for s in self._sessions.values()
                if s.provider == req.provider.value
                and s.last_request is not None
                and s.last_request.first_user_hash == req.first_user_hash
            ]
            if candidates:
                candidates.sort(key=lambda s: s.last_turn_monotonic or 0.0, reverse=True)
                return candidates[0]

        # Fallback: check block overlap (catches cases where msg[0] user message was edited/trimmed)
        req_hashes = {u.block_hash for u in req.units}
        best_session: SessionState | None = None
        best_overlap = 1  # need at least 2 shared units to correlate
        for s in self._sessions.values():
            if s.provider != req.provider.value or s.last_request is None:
                continue
            prev_hashes = {u.block_hash for u in s.last_request.units}
            overlap = len(req_hashes & prev_hashes)
            if overlap > best_overlap:
                best_overlap = overlap
                best_session = s
        if best_session is not None:
            return best_session

        # Second fallback: Turn 2 in-place mutation of msg[0] when system prompt matches and turn grew
        if req.system_hash:
            sys_candidates = [
                s
                for s in self._sessions.values()
                if s.provider == req.provider.value
                and s.model == req.model
                and s.last_request is not None
                and s.last_request.system_hash == req.system_hash
                and len(req.units) > len(s.last_request.units)
            ]
            if sys_candidates:
                sys_candidates.sort(key=lambda s: s.last_turn_monotonic or 0.0, reverse=True)
                return sys_candidates[0]

        # Create deterministic short session ID
        seed = f"{req.provider.value}:{req.model}:{req.first_user_hash or req.system_hash or time.monotonic_ns()}"
        short_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10]
        sid = f"{req.provider.value[:3]}-{short_id}"
        # Disambiguate if collision
        base_sid = sid
        suffix = 1
        while sid in self._sessions:
            suffix += 1
            sid = f"{base_sid}-{suffix}"
        self._sessions[sid] = SessionState(
            session_id=sid, provider=req.provider.value, model=req.model
        )
        return self._sessions[sid]

    def record_turn(
        self,
        session: SessionState,
        req: CanonicalRequest,
        report: TurnReport,
        now_monotonic: float | None = None,
    ) -> None:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        session.turn_count = report.turn_number
        session.model = req.model
        session.last_request = req
        session.last_turn_monotonic = now

        session.total_prompt_tokens += report.total_prompt_tokens
        session.total_cached_tokens += report.prefix.cached_prefix_tokens
        session.total_invalidated_tokens += report.prefix.invalidated_prev_tokens
        session.total_miss_penalty_tokens += report.prefix.cache_miss_penalty_tokens
        session.total_dead_weight_rent_tokens += report.dead_weight.ongoing_rent_per_turn_tokens

        if not report.prefix.is_cold_start:
            if report.prefix.is_full_cache_hit:
                session.full_cache_hits += 1
            else:
                session.cache_breaks += 1

        session.history.append(report)
        if len(session.history) > self._max_history:
            session.history = session.history[-self._max_history :]

    def list_sessions(self) -> list[dict]:
        return [s.summary_dict() for s in self._sessions.values()]

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def recent_turns(self, limit: int = 20) -> list[TurnReport]:
        all_turns: list[TurnReport] = []
        for s in self._sessions.values():
            all_turns.extend(s.history)
        all_turns.sort(key=lambda r: r.timestamp_utc, reverse=True)
        return all_turns[:limit]
