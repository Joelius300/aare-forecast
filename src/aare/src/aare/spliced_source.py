from collections.abc import Sequence
from datetime import datetime

import pandas as pd

from aare.constants import TIME
from aare.data_source import DataSource, Period, period_bounds
from aare.field_request import FieldRequest
from aare.pd_utils import to_utc


class SplicedSource:
    """DataSource that takes everything before split_at from one source and everything from there on from another."""

    def __init__(self, past: DataSource, future: DataSource, split_at: datetime):
        self._past = past
        self._future = future
        self._split_at = to_utc(split_at)

    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame:
        start, stop = period_bounds(period)
        split = self._split_at
        if stop is not None and stop <= split:
            return self._past.query(period, fields, as_of=as_of)  # nothing to splice

        parts: list[pd.DataFrame] = []

        if start < split:
            past = self._past.query((start, split), fields, as_of=as_of)
            # aggregated points can be labeled with the end of the period, those belong to the future source
            parts.append(past[past[TIME] < split])

        future_start = max(start, split)
        future = self._future.query(future_start if stop is None else (future_start, stop), fields, as_of=as_of)
        parts.append(future[future[TIME] >= split])

        return pd.concat(parts, axis=0, ignore_index=True)
