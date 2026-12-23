"""Canonical data models for Stage 1 Observer telemetry and analysis."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ProviderFormat(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class UnitKind(str, Enum):
    TOOLS = "tools"
    SYSTEM = "system"
    MESSAGE = "message"


class ToolActivity(BaseModel):
    """Structured tool call or tool result extracted from a message."""

    tool_call_id: str | None = None
    tool_name: str | None = None
    direction: str  # "call" | "result"
    arguments_raw: str = ""
    arguments_parsed: dict[str, Any] = Field(default_factory=dict)
    content_text: str = ""
    is_error: bool = False
    file_path: str | None = None
    operation: str | None = None  # "read" | "write" | "edit" | "shell" | "search" | "other"


class PrefixUnit(BaseModel):
    """Single ordered unit in the LLM prompt prefix (tools, system, or one message)."""

    index: int
    kind: UnitKind
    role: str  # "tools" | "system" | "user" | "assistant" | "tool" | "developer"
    message_index: int | None = None  # index within `messages` array if kind == MESSAGE
    label: str  # human-readable summary, e.g. "msg[3] tool_result(read_file: src/auth.py)"
    canonical_bytes_len: int
    tokens: int
    block_hash: str  # SHA-256 of this unit's canonical JSON serialization
    prefix_hash: str  # Rolling SHA-256 from unit 0 through this unit
    has_cache_control: bool = False
    text_preview: str = ""
    tool_activities: list[ToolActivity] = Field(default_factory=list)
    raw_text_for_analysis: str = Field(default="", exclude=True)


class CanonicalRequest(BaseModel):
    """Provider-agnostic normalized representation of one LLM turn request."""

    provider: ProviderFormat
    endpoint: str
    model: str
    stream: bool = False
    units: list[PrefixUnit] = Field(default_factory=list)
    total_tokens: int = 0
    total_bytes: int = 0
    first_user_hash: str | None = None
    system_hash: str | None = None
    explicit_session_id: str | None = None
    cache_control_breakpoints: list[int] = Field(default_factory=list)


class BreakReason(str, Enum):
    COLD_START = "cold_start"
    NONE = "none"
    MODIFIED = "modified"
    DELETED = "deleted"
    INSERTED = "inserted"
    TRUNCATED = "truncated"
    TTL_EXPIRED = "ttl_expired"


class PrefixAnalysis(BaseModel):
    """Result of comparing Turn N's byte-exact prefix against Turn N-1."""

    is_cold_start: bool
    is_full_cache_hit: bool
    ttl_expired: bool = False
    seconds_since_prev_turn: float | None = None
    ttl_remaining_seconds: float | None = None

    break_reason: BreakReason = BreakReason.NONE
    break_unit_index: int | None = None
    break_message_index: int | None = None
    break_unit_label: str | None = None
    prev_unit_label: str | None = None
    break_detail: str | None = None

    matched_prefix_units: int = 0
    prev_total_units: int = 0
    curr_total_units: int = 0

    cached_prefix_tokens: int = 0
    invalidated_prev_tokens: int = 0  # previously sent tokens forced back to 1.0x
    new_append_tokens: int = 0  # genuinely new tokens appended after previous end
    uncached_tokens: int = 0  # total tokens billed at 1.0x (invalidated + new)
    cache_hit_ratio: float = 0.0  # cached_prefix_tokens / prev_total_tokens (or 0 on cold start)

    # Normalized token-equivalent cost units (1.0x uncached, 0.1x cached)
    effective_cost_tokens: float = 0.0
    ideal_append_cost_tokens: float = 0.0
    cache_miss_penalty_tokens: float = 0.0


class DeadWeightCategory(str, Enum):
    EDITED_FILE = "edited_file"
    SUPERSEDED_FILE_READ = "superseded_file_read"
    STALE_ERROR_LOG = "stale_error_log"
    STALE_TOOL_OUTPUT = "stale_tool_output"
    DUPLICATE_BLOCK = "duplicate_block"


class DeadWeightFinding(BaseModel):
    """A flagged dead-weight unit inside the current prompt."""

    category: DeadWeightCategory
    unit_index: int
    message_index: int | None = None
    label: str
    tokens: int
    age_messages: int = 0
    file_path: str | None = None
    superseded_by_unit_index: int | None = None
    reason: str


class DeadWeightSummary(BaseModel):
    """Aggregated dead-weight metrics and Stage 3 compaction readiness signal."""

    findings: list[DeadWeightFinding] = Field(default_factory=list)
    dead_weight_tokens: int = 0
    dead_weight_ratio: float = 0.0
    by_category_tokens: dict[str, int] = Field(default_factory=dict)
    ongoing_rent_per_turn_tokens: float = 0.0  # dead_weight_tokens * 0.1x
    compaction_recommended: bool = False
    compaction_reasons: list[str] = Field(default_factory=list)


class ProviderUsage(BaseModel):
    """Ground-truth token usage reported by the upstream LLM API."""

    input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    output_tokens: int | None = None
    raw_usage: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_input_tokens(self) -> int | None:
        if self.input_tokens is None:
            return None
        return (
            self.input_tokens
            + (self.cache_read_input_tokens or 0)
            + (self.cache_creation_input_tokens or 0)
        )


class Stage2ActionKind(str, Enum):
    PINNED_FILE = "pinned_file"
    SHIELDED_MUTATION = "shielded_mutation"
    PATCH_DIFF = "patch_diff"
    UNCHANGED_STUB = "unchanged_stub"
    SKIPPED_LARGE_DIFF = "skipped_large_diff"


class Stage2Action(BaseModel):
    """Single Stage 2 rewrite action taken during a turn."""

    kind: Stage2ActionKind
    file_path: str
    message_index: int | None = None
    base_rev: int | None = None
    new_rev: int | None = None
    raw_tokens: int = 0
    rewritten_tokens: int = 0
    tokens_saved: int = 0
    detail: str = ""


class Stage2Summary(BaseModel):
    """Telemetry for Stage 2 Stability Layout + Append-Only Patching on one turn."""

    enabled: bool = False
    raw_prompt_tokens: int = 0
    rewritten_prompt_tokens: int = 0
    tokens_saved: int = 0
    patches_emitted: int = 0
    unchanged_stubs_emitted: int = 0
    in_place_mutations_shielded: int = 0
    files_tracked: int = 0
    actions: list[Stage2Action] = Field(default_factory=list)


class Stage3Trigger(str, Enum):
    NONE = "none"
    TTL_EXPIRED = "ttl_expired"
    TTL_EXPIRING = "ttl_expiring"
    DEAD_WEIGHT_THRESHOLD = "dead_weight_threshold"


class SwappedItem(BaseModel):
    """Single item swapped out to `.cache/<filepath>/` during a Stage 3 compaction."""

    category: str  # "read_file" | "write_file" | "edit_file" | "tool_output" | "system_message"
    message_index: int
    file_path: str | None = None
    swap_path: str
    original_tokens: int
    stub_tokens: int
    tokens_reclaimed: int


class Stage3Summary(BaseModel):
    """Telemetry for Stage 3 Compaction + Virtual Memory Swap on one turn."""

    enabled: bool = False
    compacted_this_turn: bool = False
    trigger: Stage3Trigger = Stage3Trigger.NONE
    trigger_detail: str = ""
    compaction_number: int = 0
    reclaimable_candidate_tokens: int = 0
    reclaimable_ratio: float = 0.0
    pre_compaction_tokens: int = 0
    post_compaction_tokens: int = 0
    tokens_reclaimed: int = 0
    items_swapped: int = 0
    files_baked: int = 0
    protected_tail_messages: int = 0
    swapped_items: list[SwappedItem] = Field(default_factory=list)


class TurnReport(BaseModel):
    """Complete Observer + Stage 2 + Stage 3 record emitted for every proxied turn."""

    timestamp_utc: str
    session_id: str
    turn_number: int
    provider: ProviderFormat
    endpoint: str
    model: str
    stream: bool
    stage: int = 1

    total_prompt_tokens: int
    total_prompt_bytes: int
    unit_count: int
    message_count: int
    cache_control_breakpoints: list[int] = Field(default_factory=list)

    prefix: PrefixAnalysis
    dead_weight: DeadWeightSummary
    stage2: Stage2Summary | None = None
    stage3: Stage3Summary | None = None
    provider_usage: ProviderUsage | None = None
    turn_cost_usd: float | None = None
    cumulative_spend_usd: float | None = None
    http_status: int | None = None
    latency_ms: float | None = None
