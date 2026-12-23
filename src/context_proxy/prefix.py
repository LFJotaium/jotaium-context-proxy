"""Byte-exact prefix hash comparator and prompt-cache cost analyzer."""

from __future__ import annotations

from .config import ProxyConfig
from .models import BreakReason, CanonicalRequest, PrefixAnalysis, PrefixUnit


def _classify_divergence(
    prev_units: list[PrefixUnit],
    curr_units: list[PrefixUnit],
    break_idx: int,
) -> tuple[BreakReason, str]:
    """Identify whether a prefix break was a deletion, insertion, truncation, or in-place mutation."""
    prev_len = len(prev_units)
    curr_len = len(curr_units)

    if break_idx == curr_len and curr_len < prev_len:
        dropped = prev_len - curr_len
        return (
            BreakReason.TRUNCATED,
            f"Prompt truncated: {dropped} trailing unit(s) removed starting at {prev_units[break_idx].label}",
        )

    prev_u = prev_units[break_idx]
    curr_u = curr_units[break_idx]

    # Deletion: current unit matches a later unit from the previous turn
    if break_idx + 1 < prev_len and curr_u.block_hash == prev_units[break_idx + 1].block_hash:
        return (
            BreakReason.DELETED,
            f"Deleted {prev_u.label} ({prev_u.tokens} tok); remaining suffix shifted left",
        )
    if any(curr_u.block_hash == u.block_hash for u in prev_units[break_idx + 1 :]):
        return (
            BreakReason.DELETED,
            f"Deleted 1+ unit(s) starting at {prev_u.label}; later units shifted left",
        )

    # Insertion: previous unit matches a later unit in the current turn
    if break_idx + 1 < curr_len and prev_u.block_hash == curr_units[break_idx + 1].block_hash:
        return (
            BreakReason.INSERTED,
            f"Inserted {curr_u.label} ({curr_u.tokens} tok) before {prev_u.label}",
        )
    if any(prev_u.block_hash == u.block_hash for u in curr_units[break_idx + 1 :]):
        return (
            BreakReason.INSERTED,
            f"Inserted 1+ unit(s) starting at {curr_u.label} before {prev_u.label}",
        )

    # In-place modification
    byte_delta = curr_u.canonical_bytes_len - prev_u.canonical_bytes_len
    tok_delta = curr_u.tokens - prev_u.tokens
    sign_b = "+" if byte_delta >= 0 else ""
    sign_t = "+" if tok_delta >= 0 else ""
    return (
        BreakReason.MODIFIED,
        f"Modified {curr_u.label} in-place ({sign_b}{byte_delta} bytes, {sign_t}{tok_delta} tok)",
    )


def analyze_prefix(
    prev: CanonicalRequest | None,
    curr: CanonicalRequest,
    seconds_since_prev: float | None,
    config: ProxyConfig,
) -> PrefixAnalysis:
    """Compare Turn N against Turn N-1 to pinpoint cache hits, misses, and token penalties."""
    discount = config.cache_discount_multiplier

    if prev is None:
        return PrefixAnalysis(
            is_cold_start=True,
            is_full_cache_hit=False,
            break_reason=BreakReason.COLD_START,
            break_detail="First turn in session — building initial prompt prefix cache",
            matched_prefix_units=0,
            prev_total_units=0,
            curr_total_units=len(curr.units),
            cached_prefix_tokens=0,
            invalidated_prev_tokens=0,
            new_append_tokens=curr.total_tokens,
            uncached_tokens=curr.total_tokens,
            cache_hit_ratio=0.0,
            effective_cost_tokens=float(curr.total_tokens),
            ideal_append_cost_tokens=float(curr.total_tokens),
            cache_miss_penalty_tokens=0.0,
        )

    ttl_expired = (
        seconds_since_prev is not None and seconds_since_prev > config.cache_ttl_seconds
    )
    ttl_remaining = (
        max(0.0, config.cache_ttl_seconds - seconds_since_prev)
        if seconds_since_prev is not None
        else None
    )

    # Walk unit-by-unit comparing cumulative byte-exact prefix hashes
    common_limit = min(len(prev.units), len(curr.units))
    matched_units = 0
    while matched_units < common_limit:
        if prev.units[matched_units].prefix_hash == curr.units[matched_units].prefix_hash:
            matched_units += 1
        else:
            break

    content_is_pure_append = matched_units == len(prev.units) and len(curr.units) >= len(prev.units)

    break_reason: BreakReason
    break_unit_index: int | None = None
    break_message_index: int | None = None
    break_unit_label: str | None = None
    prev_unit_label: str | None = None
    break_detail: str | None = None

    if content_is_pure_append:
        if ttl_expired:
            break_reason = BreakReason.TTL_EXPIRED
            break_detail = (
                f"Prefix bytes matched 100%, but idle time ({seconds_since_prev:.0f}s) "
                f"exceeded cache TTL ({config.cache_ttl_seconds:.0f}s)"
            )
        else:
            break_reason = BreakReason.NONE
            break_detail = "Pure append — 100% of previous prefix stayed byte-identical"
    else:
        content_reason, content_detail = _classify_divergence(prev.units, curr.units, matched_units)
        break_unit_index = matched_units
        if matched_units < len(curr.units):
            break_message_index = curr.units[matched_units].message_index
            break_unit_label = curr.units[matched_units].label
        if matched_units < len(prev.units):
            prev_unit_label = prev.units[matched_units].label

        if ttl_expired:
            break_reason = BreakReason.TTL_EXPIRED
            break_detail = (
                f"Cache TTL expired ({seconds_since_prev:.0f}s > {config.cache_ttl_seconds:.0f}s); "
                f"prefix also diverged at unit {matched_units}: {content_detail}"
            )
        else:
            break_reason = content_reason
            break_detail = content_detail

    # Exact token accounting (invariant: cached + invalidated + new_append == curr.total_tokens)
    reprocessed_boundary = min(len(curr.units), len(prev.units))

    if ttl_expired:
        cached_prefix_tokens = 0
        invalidated_prev_tokens = sum(u.tokens for u in curr.units[:reprocessed_boundary])
        new_append_tokens = sum(u.tokens for u in curr.units[reprocessed_boundary:])
    elif content_is_pure_append:
        cached_prefix_tokens = sum(u.tokens for u in curr.units[:matched_units])
        invalidated_prev_tokens = 0
        new_append_tokens = sum(u.tokens for u in curr.units[matched_units:])
    else:
        cached_prefix_tokens = sum(u.tokens for u in curr.units[:matched_units])
        invalidated_prev_tokens = sum(
            u.tokens for u in curr.units[matched_units:reprocessed_boundary]
        )
        new_append_tokens = sum(u.tokens for u in curr.units[reprocessed_boundary:])

    uncached_tokens = invalidated_prev_tokens + new_append_tokens
    cache_hit_ratio = (
        cached_prefix_tokens / prev.total_tokens if prev.total_tokens > 0 else 0.0
    )

    effective_cost = cached_prefix_tokens * discount + uncached_tokens * 1.0
    ideal_cost = (cached_prefix_tokens + invalidated_prev_tokens) * discount + new_append_tokens * 1.0
    penalty = max(0.0, effective_cost - ideal_cost)

    return PrefixAnalysis(
        is_cold_start=False,
        is_full_cache_hit=(content_is_pure_append and not ttl_expired),
        ttl_expired=ttl_expired,
        seconds_since_prev_turn=round(seconds_since_prev, 2) if seconds_since_prev is not None else None,
        ttl_remaining_seconds=round(ttl_remaining, 2) if ttl_remaining is not None else None,
        break_reason=break_reason,
        break_unit_index=break_unit_index,
        break_message_index=break_message_index,
        break_unit_label=break_unit_label,
        prev_unit_label=prev_unit_label,
        break_detail=break_detail,
        matched_prefix_units=matched_units,
        prev_total_units=len(prev.units),
        curr_total_units=len(curr.units),
        cached_prefix_tokens=cached_prefix_tokens,
        invalidated_prev_tokens=invalidated_prev_tokens,
        new_append_tokens=new_append_tokens,
        uncached_tokens=uncached_tokens,
        cache_hit_ratio=round(min(1.0, cache_hit_ratio), 4),
        effective_cost_tokens=round(effective_cost, 1),
        ideal_append_cost_tokens=round(ideal_cost, 1),
        cache_miss_penalty_tokens=round(penalty, 1),
    )
