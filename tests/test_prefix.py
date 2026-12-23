"""Tests for byte-exact prefix diffing, break pinpointing, and cache cost math."""

from __future__ import annotations

from context_proxy.config import ProxyConfig
from context_proxy.models import BreakReason
from context_proxy.parsers import parse_anthropic_request
from context_proxy.prefix import analyze_prefix


def _req(messages: list[dict], system: str = "System prompt."):
    return parse_anthropic_request(
        {"model": "claude-sonnet-4-5", "system": system, "messages": messages}
    )


def _assert_accounting_invariant(analysis, total_tokens: int) -> None:
    assert (
        analysis.cached_prefix_tokens
        + analysis.invalidated_prev_tokens
        + analysis.new_append_tokens
        == total_tokens
    )
    assert (
        analysis.cached_prefix_tokens + analysis.uncached_tokens == total_tokens
    )


def test_cold_start_and_pure_append_hit():
    cfg = ProxyConfig()
    r1 = _req([{"role": "user", "content": "Hello " * 40}])
    p1 = analyze_prefix(None, r1, None, cfg)
    assert p1.is_cold_start is True
    assert p1.break_reason == BreakReason.COLD_START
    assert p1.cache_miss_penalty_tokens == 0.0
    _assert_accounting_invariant(p1, r1.total_tokens)

    r2 = _req(
        [
            {"role": "user", "content": "Hello " * 40},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Next question"},
        ]
    )
    p2 = analyze_prefix(r1, r2, seconds_since_prev=12.0, config=cfg)
    assert p2.is_full_cache_hit is True
    assert p2.break_reason == BreakReason.NONE
    assert p2.cached_prefix_tokens == r1.total_tokens
    assert p2.invalidated_prev_tokens == 0
    assert p2.cache_miss_penalty_tokens == 0.0
    assert p2.cache_hit_ratio == 1.0
    _assert_accounting_invariant(p2, r2.total_tokens)


def test_mid_prompt_modification_pinpoints_exact_unit_and_penalty():
    cfg = ProxyConfig()
    msgs_t1 = [
        {"role": "user", "content": "Turn 1 user prompt " * 20},
        {"role": "assistant", "content": "Turn 1 reply " * 20},
        {"role": "user", "content": "Turn 2 error log " * 30},
        {"role": "assistant", "content": "Turn 2 analysis " * 40},
    ]
    r1 = _req(msgs_t1)

    # Mutate msg[2] in-place (simulating naive log trimming) and append msg[4]
    msgs_t2 = [
        msgs_t1[0],
        msgs_t1[1],
        {"role": "user", "content": "[trimmed error]"},
        msgs_t1[3],
        {"role": "user", "content": "Continue fixing."},
    ]
    r2 = _req(msgs_t2)

    p2 = analyze_prefix(r1, r2, seconds_since_prev=8.0, config=cfg)
    assert p2.is_full_cache_hit is False
    assert p2.break_reason == BreakReason.MODIFIED
    # Unit 0 is system, Unit 1 is msg[0], Unit 2 is msg[1], Unit 3 is msg[2]!
    assert p2.break_unit_index == 3
    assert p2.break_message_index == 2
    assert p2.invalidated_prev_tokens > 0
    assert p2.cache_miss_penalty_tokens == round(0.9 * p2.invalidated_prev_tokens, 1)
    _assert_accounting_invariant(p2, r2.total_tokens)


def test_deletion_and_insertion_classification():
    cfg = ProxyConfig()
    m0 = {"role": "user", "content": "A " * 30}
    m1 = {"role": "assistant", "content": "B " * 30}
    m2 = {"role": "user", "content": "C " * 30}
    m3 = {"role": "assistant", "content": "D " * 30}

    r1 = _req([m0, m1, m2, m3])

    # Deletion of m1
    r_del = _req([m0, m2, m3])
    p_del = analyze_prefix(r1, r_del, seconds_since_prev=5.0, config=cfg)
    assert p_del.break_reason == BreakReason.DELETED
    assert p_del.break_message_index == 1
    _assert_accounting_invariant(p_del, r_del.total_tokens)

    # Insertion before m1
    m_ins = {"role": "user", "content": "Injected note " * 15}
    r_ins = _req([m0, m_ins, m1, m2, m3])
    p_ins = analyze_prefix(r1, r_ins, seconds_since_prev=5.0, config=cfg)
    assert p_ins.break_reason == BreakReason.INSERTED
    assert p_ins.break_message_index == 1
    _assert_accounting_invariant(p_ins, r_ins.total_tokens)


def test_ttl_expiration_invalidates_entire_cached_prefix():
    cfg = ProxyConfig(cache_ttl_seconds=300.0)
    r1 = _req([{"role": "user", "content": "Stable context " * 50}])
    r2 = _req(
        [
            {"role": "user", "content": "Stable context " * 50},
            {"role": "assistant", "content": "Reply"},
        ]
    )
    p2 = analyze_prefix(r1, r2, seconds_since_prev=360.0, config=cfg)
    assert p2.ttl_expired is True
    assert p2.is_full_cache_hit is False
    assert p2.break_reason == BreakReason.TTL_EXPIRED
    assert p2.cached_prefix_tokens == 0
    assert p2.invalidated_prev_tokens == r1.total_tokens
    _assert_accounting_invariant(p2, r2.total_tokens)
