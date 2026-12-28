"""Prompt caching helpers, token/cost estimation, and run telemetry models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from anthropic.types import CacheControlEphemeralParam, TextBlockParam, ToolParam
from pydantic import Field

from agent.schemas import StrictModel

EPHEMERAL_CACHE_CONTROL: CacheControlEphemeralParam = {"type": "ephemeral"}


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token pricing (USD) for an Anthropic Claude model."""

    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float
    cache_read_per_mtok: float


# Approximate published USD / 1M token rates (cache write = 1.25x, cache read = 0.10x input).
_HAIKU_PRICING = ModelPricing(
    input_per_mtok=1.00,
    output_per_mtok=5.00,
    cache_write_per_mtok=1.25,
    cache_read_per_mtok=0.10,
)
_SONNET_PRICING = ModelPricing(
    input_per_mtok=3.00,
    output_per_mtok=15.00,
    cache_write_per_mtok=3.75,
    cache_read_per_mtok=0.30,
)
_OPUS_PRICING = ModelPricing(
    input_per_mtok=15.00,
    output_per_mtok=75.00,
    cache_write_per_mtok=18.75,
    cache_read_per_mtok=1.50,
)

MODEL_PRICING_PREFIXES: tuple[tuple[str, ModelPricing], ...] = (
    ("claude-haiku-5-5", _HAIKU_PRICING),
    ("claude-haiku", _HAIKU_PRICING),
    ("claude-3-5-haiku", _HAIKU_PRICING),
    ("claude-sonnet-5-6", _SONNET_PRICING),
    ("claude-sonnet", _SONNET_PRICING),
    ("claude-3-5-sonnet", _SONNET_PRICING),
    ("claude-opus", _OPUS_PRICING),
)


def get_model_pricing(model: str) -> ModelPricing:
    """Resolve per-million-token pricing for a Claude model identifier."""
    normalized = model.strip().lower()
    for prefix, pricing in MODEL_PRICING_PREFIXES:
        if normalized.startswith(prefix):
            return pricing
    return _HAIKU_PRICING


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cache_creation_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate total USD cost for a run including Anthropic prompt caching."""
    pricing = get_model_pricing(model)
    cost = (
        (input_tokens / 1_000_000) * pricing.input_per_mtok
        + (cache_creation_tokens / 1_000_000) * pricing.cache_write_per_mtok
        + (cache_read_tokens / 1_000_000) * pricing.cache_read_per_mtok
        + (output_tokens / 1_000_000) * pricing.output_per_mtok
    )
    return round(cost, 6)


def build_cached_system_prompt(system_prompt: str) -> list[TextBlockParam]:
    """Wrap the static system prompt in an ephemeral Anthropic prompt-cache block."""
    return [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": dict(EPHEMERAL_CACHE_CONTROL),  # type: ignore[typeddict-item]
        }
    ]


def apply_tool_cache_control(tools: Sequence[ToolParam]) -> list[ToolParam]:
    """Attach ephemeral `cache_control` to the final tool definition to cache all tools."""
    copied: list[ToolParam] = [dict(tool) for tool in tools]  # type: ignore[misc]
    if copied:
        copied[-1]["cache_control"] = {"type": "ephemeral"}
    return copied


class UsageLike(Protocol):
    """Minimal structural protocol matching `anthropic.types.Usage`."""

    @property
    def input_tokens(self) -> int: ...

    @property
    def output_tokens(self) -> int: ...

    @property
    def cache_creation_input_tokens(self) -> int | None: ...

    @property
    def cache_read_input_tokens(self) -> int | None: ...


class ToolCallTrace(StrictModel):
    """Single MCP tool invocation recorded during an agent run."""

    turn: int = Field(ge=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    result_payload: dict[str, Any] | None = None
    is_error: bool = False
    latency_ms: float = Field(ge=0.0)


class RunTelemetry(StrictModel):
    """Aggregated token, prompt-cache, latency, and cost telemetry for one agent run."""

    model: str = Field(min_length=1)
    turns: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    cache_creation_tokens: int = Field(ge=0)
    cache_read_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)


class TelemetryAccumulator:
    """Mutable per-run accumulator producing an immutable `RunTelemetry` snapshot."""

    def __init__(self, model: str) -> None:
        self._model = model
        self._turns = 0
        self._tool_calls = 0
        self._input_tokens = 0
        self._cache_creation_tokens = 0
        self._cache_read_tokens = 0
        self._output_tokens = 0

    def record_turn(self, usage: UsageLike | None) -> None:
        """Record one LLM API turn and accumulate its token usage counters."""
        self._turns += 1
        if usage is None:
            return
        self._input_tokens += max(0, int(usage.input_tokens))
        self._output_tokens += max(0, int(usage.output_tokens))
        if usage.cache_creation_input_tokens is not None:
            self._cache_creation_tokens += max(0, int(usage.cache_creation_input_tokens))
        if usage.cache_read_input_tokens is not None:
            self._cache_read_tokens += max(0, int(usage.cache_read_input_tokens))

    def record_tool_call(self) -> None:
        """Increment the MCP tool invocation counter."""
        self._tool_calls += 1

    def finalize(self, latency_ms: float) -> RunTelemetry:
        """Build the final immutable `RunTelemetry` object."""
        rounded_latency = round(max(0.0, latency_ms), 2)
        estimated_cost = estimate_cost_usd(
            self._model,
            input_tokens=self._input_tokens,
            cache_creation_tokens=self._cache_creation_tokens,
            cache_read_tokens=self._cache_read_tokens,
            output_tokens=self._output_tokens,
        )
        return RunTelemetry(
            model=self._model,
            turns=self._turns,
            tool_calls=self._tool_calls,
            input_tokens=self._input_tokens,
            cache_creation_tokens=self._cache_creation_tokens,
            cache_read_tokens=self._cache_read_tokens,
            output_tokens=self._output_tokens,
            latency_ms=rounded_latency,
            estimated_cost_usd=estimated_cost,
        )
