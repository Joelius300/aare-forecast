from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

from aare.constants import TIME
from aare.data_source import IngestionDelays, Period, get_ingestion_delay, period_bounds
from aare.field_request import FieldRequest
from aare.pd_utils import to_utc


class MeasurementArchiveSource:
    """
    DataSource for archived raw measurements in a parquet file with the columns 'time', 'measurement', 'field',
    'location' (upstream id like FieldRequest.location, as string) and 'value'. The measurements must be in their
    original resolution, since as_of has to be applied before aggregating. Mirrors the aggregation of influx.
    """

    def __init__(self, path: str | Path, ingestion_delays: IngestionDelays | None = None):
        self._path = path
        self._ingestion_delays: IngestionDelays = ingestion_delays or {}

    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame:
        start, stop = period_bounds(period)
        stop = stop if stop is not None else pd.Timestamp.now("UTC")

        series = [self._query_field(field, start, stop, as_of) for field in fields]
        df = pd.concat(series, axis=1).sort_index()
        if df.empty:
            raise ValueError(f"No archived measurements available from {start} to {stop} (as of {as_of or 'now'})")

        return df.reset_index(names=TIME)

    def _query_field(
        self, field: FieldRequest, start: pd.Timestamp, stop: pd.Timestamp, as_of: datetime | None
    ) -> pd.Series:
        filters: list[tuple[str, str, object]] = [
            ("measurement", "==", field.measurement),
            ("field", "==", field.field),
            ("location", "==", field.location),
            ("time", ">=", start),
            ("time", "<", stop),
        ]
        if as_of is not None:
            filters.append(("time", "<=", to_utc(as_of) - get_ingestion_delay(self._ingestion_delays, field)))

        df = pd.read_parquet(self._path, columns=["time", "value"], filters=filters)
        values = df.set_index("time")["value"].sort_index().rename(field.name)
        if field.agg_fn == "raw":
            return values

        # like aggregateWindow in influx: buckets are [start, end[ and labeled with their end, except for 'first'.
        # The outermost buckets are cut off at the bounds of the period, and so are their labels.
        buckets = pd.DatetimeIndex(values.index).floor(field.freq)
        agg = values.groupby(buckets).agg(field.agg_fn)
        labels = agg.index if field.agg_fn == "first" else agg.index + pd.Timedelta(field.freq)
        agg.index = labels.to_series().clip(start, stop).array

        return agg
