"""Hard dollar budget cap & real-time spend tracker for live API safety.

Blocks any upstream request BEFORE forwarding (HTTP 429) if cumulative spend
plus the worst-case cost of the incoming turn would exceed `max_spend_usd`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .models import ProviderUsage


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1,000,000 tokens (strictly conservative rates)."""

    input_per_m: float
    cache_read_per_m: float
    cache_write_per_m: float
    output_per_m: float


# Prefix-matched model pricing table (most specific prefix first)
_MODEL_PRICING: list[tuple[str, ModelPricing]] = [
    # Anthropic Claude
    ("claude-opus-4", ModelPricing(15.0, 1.50, 18.75, 75.0)),
    ("claude-3-opus", ModelPricing(15.0, 1.50, 18.75, 75.0)),
    ("claude-sonnet-4", ModelPricing(3.0, 0.30, 3.75, 15.0)),
    ("claude-3-7-sonnet", ModelPricing(3.0, 0.30, 3.75, 15.0)),
    ("claude-3-5-sonnet", ModelPricing(3.0, 0.30, 3.75, 15.0)),
    ("claude-haiku-4", ModelPricing(1.0, 0.10, 1.25, 5.0)),
    ("claude-3-5-haiku", ModelPricing(0.80, 0.08, 1.00, 4.0)),
    ("claude-3-haiku", ModelPricing(0.25, 0.03, 0.30, 1.25)),
    # OpenAI
    ("gpt-4.1-nano", ModelPricing(0.10, 0.025, 0.10, 0.40)),
    ("gpt-4.1-mini", ModelPricing(0.40, 0.10, 0.40, 1.60)),
    ("gpt-4.1", ModelPricing(2.00, 0.50, 2.00, 8.00)),
    ("gpt-4o-mini", ModelPricing(0.15, 0.075, 0.15, 0.60)),
    ("gpt-4o", ModelPricing(2.50, 1.25, 2.50, 10.00)),
    ("o3-mini", ModelPricing(1.10, 0.55, 1.10, 4.40)),
    ("o4-mini", ModelPricing(1.10, 0.275, 1.10, 4.40)),
]

# Conservative fallback if an unknown model name is used
_FALLBACK_PRICING = ModelPricing(5.0, 0.50, 6.25, 20.0)


def pricing_for_model(model: str) -> ModelPricing:
    lower = model.strip().lower()
    for prefix, pricing in _MODEL_PRICING:
        if prefix in lower:
            return pricing
    return _FALLBACK_PRICING


@dataclass
class BudgetCheck:
    allowed: bool
    spent_usd: float
    estimated_worst_case_usd: float
    max_spend_usd: float | None
    remaining_usd: float | None
    reason: str = ""


class BudgetGuard:
    """Thread-safe cumulative USD spend tracker with pre-flight hard blocking."""

    def __init__(self, max_spend_usd: float | None = None) -> None:
        self.max_spend_usd = max_spend_usd
        self._lock = threading.Lock()
        self._spent_usd: float = 0.0
        self._turns_billed: int = 0
        self._blocked_requests: int = 0

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def remaining_usd(self) -> float | None:
        if self.max_spend_usd is None:
            return None
        with self._lock:
            return max(0.0, self.max_spend_usd - self._spent_usd)

    def estimate_worst_case_usd(
        self,
        model: str,
        prompt_tokens: int,
        max_output_tokens: int | None = None,
    ) -> float:
        """Conservative pre-flight upper bound assuming 0% cache hit and max_tokens output."""
        p = pricing_for_model(model)
        # Cap assumed output at 4096 if client omitted max_tokens
        out_cap = min(max_output_tokens, 16_384) if max_output_tokens else 4096
        in_cost = (prompt_tokens / 1_000_000.0) * p.cache_write_per_m
        out_cost = (out_cap / 1_000_000.0) * p.output_per_m
        return in_cost + out_cost

    def check_preflight(
        self,
        model: str,
        prompt_tokens: int,
        max_output_tokens: int | None = None,
    ) -> BudgetCheck:
        est = self.estimate_worst_case_usd(model, prompt_tokens, max_output_tokens)
        with self._lock:
            spent = self._spent_usd
            if self.max_spend_usd is None:
                return BudgetCheck(
                    allowed=True,
                    spent_usd=spent,
                    estimated_worst_case_usd=est,
                    max_spend_usd=None,
                    remaining_usd=None,
                )
            projected = spent + est
            if spent >= self.max_spend_usd or projected > self.max_spend_usd:
                self._blocked_requests += 1
                return BudgetCheck(
                    allowed=False,
                    spent_usd=spent,
                    estimated_worst_case_usd=est,
                    max_spend_usd=self.max_spend_usd,
                    remaining_usd=max(0.0, self.max_spend_usd - spent),
                    reason=(
                        f"Hard budget cap reached: spent ${spent:.4f} + est ${est:.4f} "
                        f"would exceed --max-spend-usd ${self.max_spend_usd:.2f}"
                    ),
                )
            return BudgetCheck(
                allowed=True,
                spent_usd=spent,
                estimated_worst_case_usd=est,
                max_spend_usd=self.max_spend_usd,
                remaining_usd=max(0.0, self.max_spend_usd - spent),
            )

    def record_turn_cost(
        self,
        model: str,
        usage: ProviderUsage | None,
        fallback_prompt_tokens: int,
    ) -> float:
        """Compute exact USD cost for a finished turn and add to cumulative spend."""
        p = pricing_for_model(model)
        if usage is not None and (
            usage.input_tokens is not None
            or usage.cache_read_input_tokens is not None
            or usage.output_tokens is not None
        ):
            in_tok = usage.input_tokens or 0
            cr_tok = usage.cache_read_input_tokens or 0
            cw_tok = usage.cache_creation_input_tokens or 0
            out_tok = usage.output_tokens or 0
            turn_usd = (
                (in_tok / 1_000_000.0) * p.input_per_m
                + (cr_tok / 1_000_000.0) * p.cache_read_per_m
                + (cw_tok / 1_000_000.0) * p.cache_write_per_m
                + (out_tok / 1_000_000.0) * p.output_per_m
            )
        else:
            turn_usd = (fallback_prompt_tokens / 1_000_000.0) * p.input_per_m

        with self._lock:
            self._spent_usd += turn_usd
            self._turns_billed += 1
        return turn_usd

    def snapshot(self) -> dict:
        with self._lock:
            rem = (
                max(0.0, self.max_spend_usd - self._spent_usd)
                if self.max_spend_usd is not None
                else None
            )
            return {
                "max_spend_usd": self.max_spend_usd,
                "spent_usd": round(self._spent_usd, 6),
                "remaining_usd": round(rem, 6) if rem is not None else None,
                "turns_billed": self._turns_billed,
                "blocked_requests": self._blocked_requests,
            }
