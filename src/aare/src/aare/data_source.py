from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

import pandas as pd

from aare.constants import ANYTIME, TIME
from aare.field_request import FieldRequest

Period = str | datetime | tuple[str | datetime, str | datetime]
"""Either (start, stop) or just a start, meaning 'from that point on'. The stop is exclusive."""

# Logical sources: they describe what kind of data a feature wants, not where it comes from.
# Every entry point (training, eval, inference, simulation) wires these names to concrete data sources.
MEASURED = "measured"
"""Observations only: targets and past covariates."""
FORECAST = "forecast"
"""Forecasts only, including earlier runs for the past."""
MEASURED_THEN_FORECAST = "measured_then_forecast"
"""Observations for the past, forecast for the future."""


class DataSource(Protocol):
    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame:
        """
        Get a dataframe with a TIME column plus one column per field.name.
        If as_of is set, only return what would have been known at that time, otherwise the latest available data.
        """
        ...


@dataclass(frozen=True)
class Input:
    """A field together with the name of the logical source it should be read from."""

    field: FieldRequest
    source: str


IngestionDelays = Mapping[tuple[str | None, str | None], timedelta]
"""
How long it takes until a measurement is available, by (measurement, field). Use (measurement, None) as default for
an entire measurement and (None, None) as default for the entire source. The most specific entry is used.
"""


def get_ingestion_delay(delays: IngestionDelays, field: FieldRequest) -> timedelta:
    for key in ((field.measurement, field.field), (field.measurement, None), (None, None)):
        if key in delays:
            return delays[key]

    return timedelta(0)


def to_utc(date: str | datetime) -> pd.Timestamp:
    """Parse a date into an aware UTC timestamp. Naive dates are interpreted as UTC (like influx does)."""
    ts = pd.Timestamp(0 if date == ANYTIME else date)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def period_bounds(period: Period) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Get start (inclusive) and stop (exclusive) of a period. Stop is None if the period is open-ended."""
    if isinstance(period, tuple):
        return to_utc(period[0]), to_utc(period[1])

    return to_utc(period), None


class SplicedSource:
    """DataSource that takes everything before split_at from one source and everything from there on from another."""

    def __init__(self, past: DataSource, future: DataSource, split_at: datetime):
        self._past = past
        self._future = future
        self._split_at = to_utc(split_at)

    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame:
        start, stop = period_bounds(period)
        split = self._split_at
        parts: list[pd.DataFrame] = []

        if start < split:
            past = self._past.query((start, split if stop is None else min(stop, split)), fields, as_of=as_of)
            # aggregated points can be labeled with the end of the period, those belong to the future source
            parts.append(past[past[TIME] < split])

        if stop is None or stop > split:
            future_start = max(start, split)
            future = self._future.query(future_start if stop is None else (future_start, stop), fields, as_of=as_of)
            parts.append(future[future[TIME] >= split])

        return pd.concat(parts, axis=0, ignore_index=True)
