from typing import List, Optional

from pydantic import BaseModel, Field


class UsageTotals(BaseModel):
    """Aggregated usage statistics for one period and model filter."""

    enabled: bool = Field(description="Whether persistent recording is enabled")
    period: str
    model: Optional[str] = Field(default=None, description="Model filter, or null for all models")
    period_start: float = Field(description="Epoch seconds of the period start")
    period_end: float = Field(description="Epoch seconds of the period end")
    requests: int = Field(description="Completed requests")
    failed: int = Field(description="Failed requests")
    aborted: int = Field(description="Aborted (cancelled) requests")
    input_tokens: int = Field(description="All input tokens, cached ones included")
    cached_vram: int = Field(description="Cached input served from VRAM")
    cached_ram: int = Field(description="Cached input served from system memory")
    cached_disk: int = Field(description="Cached input served from disk")
    cached_total: int = Field(description="All cached input")
    uncached: int = Field(description="Input tokens that had to be processed")
    output_tokens: int = Field(description="Generated tokens")
    recomputed_prefill: int = Field(
        default=0,
        description=(
            "Prefill tokens recomputed by requeue rounds after eviction; "
            "physical work beyond the logical input count"
        ),
    )
    total_tokens: int = Field(description="Input plus output tokens")
    prefill_seconds: float = Field(description="Time spent on uncached input")
    gen_seconds: float = Field(description="Time spent generating")
    busy_seconds: float = Field(
        default=0.0,
        description=(
            "Overlap-free busy time (union of active request intervals); "
            "never exceeds prefill_seconds + gen_seconds"
        ),
    )
    hit_rate: Optional[float] = Field(
        default=None,
        description="Cached input over all input, from cumulative counts",
    )
    prefill_tps: Optional[float] = Field(
        default=None, description="Uncached input per second, cumulative"
    )
    gen_tps: Optional[float] = Field(
        default=None, description="Output tokens per second, cumulative"
    )
    electricity_cost: Optional[float] = Field(
        default=None, description="Estimated electricity cost (estimate only)"
    )
    electricity_kwh: Optional[float] = Field(default=None, description="Estimated kWh used")
    api_cost: Optional[float] = Field(
        default=None,
        description="Hypothetical API cost at the configured prices (estimate only)",
    )


class UsageSeriesPoint(BaseModel):
    bucket_start: float
    requests: int
    failed: int
    aborted: int
    input_tokens: int
    cached_vram: int
    cached_ram: int
    cached_disk: int
    cached_total: int
    uncached: int
    output_tokens: int
    recomputed_prefill: int = 0
    total_tokens: int
    prefill_seconds: float
    gen_seconds: float
    busy_seconds: float = 0.0


class UsageStatsResponse(BaseModel):
    totals: UsageTotals
    series: List[UsageSeriesPoint] = Field(description="History, aggregated by granularity")
    granularity: Optional[str] = Field(
        default=None, description="Granularity the series was aggregated with"
    )
    cost_settings: Optional[dict] = Field(
        default=None,
        description=(
            "Cost configuration for client-side interval estimates: global "
            "prices plus per-model overrides, power draw and electricity price"
        ),
    )
    models: List[dict] = Field(description="Per-model lifetime summaries")
    first_record: Optional[float] = Field(
        default=None, description="Epoch seconds of the first recorded bucket"
    )


class UsageModelSummary(BaseModel):
    model: str
    loads: int = Field(description="Number of model loads")
    loaded_seconds: float = Field(description="Wall-clock time the model was loaded")
    inference_seconds: float = Field(
        description=(
            "Summed prefill + generation seconds over all requests in the "
            "period; parallel requests are counted multiple times"
        )
    )
    busy_seconds: float = Field(
        default=0.0,
        description=(
            "Overlap-free busy time (union of active request intervals); "
            "never exceeds inference_seconds"
        ),
    )
    requests: int
    failed: int
    aborted: int
    input_tokens: int
    cached_total: int
    output_tokens: int
    prefill_tps: Optional[float] = None
    gen_tps: Optional[float] = None
