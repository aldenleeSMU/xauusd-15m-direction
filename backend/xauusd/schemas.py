"""Public API contracts, shared by HTTP response validation and OpenAPI."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["live", "replay"]
Checkpoint = Literal[1, 3, 5, 10, 14]
Direction = Literal["Up", "Down"]


class Record(BaseModel):
    # Journal metadata and parity evidence remain available without narrowing
    # the established JSON payload. Timestamps retain their original UTC text.
    model_config = ConfigDict(extra="allow")


class Quote(Record):
    bid: float
    ask: float
    mid: float
    spread: float
    timestamp: str


class Candle(Record):
    time: str
    time_broker: str
    open: float
    mid: float | None
    elapsed_minutes: float
    remaining_seconds: float


class ChartCandle(Record):
    time: str
    open: float
    high: float
    low: float
    close: float
    complete: bool


class Forecast(Record):
    mode: Mode
    candle_time: str
    checkpoint: Checkpoint
    bundle_digest: str
    model_version: str
    source_time: str
    recorded_at: str
    p_up: float = Field(ge=0, le=1)
    p_down: float = Field(ge=0, le=1)
    p_brownian: float = Field(ge=0, le=1)
    p_raw: float = Field(ge=0, le=1)
    p_brownian_raw: float = Field(ge=0, le=1)
    direction: Direction
    actual: Direction | None
    correct: bool | None
    open_mid: float
    close_mid: float | None
    quality: str
    snapshot: dict[str, Any]


class CalibrationBin(Record):
    bin: int = Field(ge=0, le=9)
    count: int = Field(ge=1)
    mean_probability: float = Field(ge=0, le=1)
    observed_frequency: float = Field(ge=0, le=1)


class Metric(Record):
    checkpoint: Checkpoint
    n: int = Field(ge=0)
    accuracy: float | None = Field(ge=0, le=1)
    brier: float | None = Field(ge=0, le=1)
    logloss: float | None = Field(ge=0)
    brownian_brier: float | None = Field(ge=0, le=1)
    mode: Mode
    calibration: list[CalibrationBin]


class TimelineEntry(Record):
    checkpoint: Checkpoint
    primary: bool
    state: Literal["complete", "pending", "unavailable"]
    forecast: Forecast | None


class Parity(Record):
    status: str


class ModelInfo(Record):
    name: str
    version: str
    digest: str


class ClockInfo(Record):
    timezone: str
    verified: bool
    note: str


class ReplayState(Record):
    playing: bool
    speed: float
    time: str
    start: str | None
    end: str | None


class Snapshot(Record):
    mode: Mode
    asof: str
    status: str
    reason: str | None
    parity: Parity
    model: ModelInfo
    symbol: str
    quote: Quote | None
    candle: Candle | None
    chart: list[ChartCandle]
    timeline: list[TimelineEntry]
    latest: Forecast | None
    history: list[Forecast]
    metrics: list[Metric]
    research: list[dict[str, Any]]
    clock: ClockInfo
    replay: ReplayState


class Health(Record):
    status: str
    reason: str | None
    mode: Mode
    parity: Parity
    asof: str
