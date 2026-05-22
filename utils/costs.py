from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


# Pricing per 1M tokens (USD)
_PRICING: dict[str, dict[str, float]] = {
    "claude-sonnet-4-5-20241022": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "embed-v4.0": {"input": 0.10, "output": 0.0},
}

# Fallback pricing for unknown models
_DEFAULT_PRICING: dict[str, float] = {"input": 3.00, "output": 15.00}


@dataclass
class UsageEntry:
    step: str  # "summary", "strategy", "vision", "chunk_enrichment", "embedding"
    model: str
    input_tokens: int
    output_tokens: int  # 0 for embeddings
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@dataclass
class CostTracker:
    entries: list[UsageEntry] = field(default_factory=list)

    def add(
        self,
        *,
        step: str,
        model: str,
        input_tokens: int,
        output_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
        cache_read_input_tokens: int = 0,
    ) -> None:
        self.entries.append(
            UsageEntry(
                step=step,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_input_tokens=cache_creation_input_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
            )
        )

    def summarize(self) -> dict[str, Any]:
        total_input = 0
        total_output = 0
        total_cost = 0.0
        steps: dict[str, dict[str, Any]] = {}

        for entry in self.entries:
            pricing = _PRICING.get(entry.model, _DEFAULT_PRICING)
            entry_cost = (
                entry.input_tokens * pricing["input"] / 1_000_000
                + entry.output_tokens * pricing["output"] / 1_000_000
            )
            total_input += entry.input_tokens
            total_output += entry.output_tokens
            total_cost += entry_cost

            if entry.step in steps:
                steps[entry.step]["input_tokens"] += entry.input_tokens
                steps[entry.step]["output_tokens"] += entry.output_tokens
                steps[entry.step]["cache_creation_input_tokens"] += entry.cache_creation_input_tokens
                steps[entry.step]["cache_read_input_tokens"] += entry.cache_read_input_tokens
                steps[entry.step]["cost_usd"] += entry_cost
            else:
                steps[entry.step] = {
                    "input_tokens": entry.input_tokens,
                    "output_tokens": entry.output_tokens,
                    "cache_creation_input_tokens": entry.cache_creation_input_tokens,
                    "cache_read_input_tokens": entry.cache_read_input_tokens,
                    "model": entry.model,
                    "cost_usd": entry_cost,
                }

        # Round cost values for readability
        for step_data in steps.values():
            step_data["cost_usd"] = round(step_data["cost_usd"], 6)

        return {
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "estimated_cost_usd": round(total_cost, 6),
            "steps": steps,
        }


_cost_tracker_var: ContextVar[CostTracker | None] = ContextVar(
    "cost_tracker", default=None
)


def get_cost_tracker() -> CostTracker | None:
    return _cost_tracker_var.get()


def set_cost_tracker(tracker: CostTracker) -> None:
    _cost_tracker_var.set(tracker)
