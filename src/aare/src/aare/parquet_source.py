from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from aare.forecast_source import ForecastAgg, ForecastSource, latest_run


class ParquetSource(ForecastSource):
    """Archived forecasts in a parquet file with the same layout as the forecast tables in the database."""

    def __init__(
        self,
        path: str | Path,
        locations: Mapping[str, str],
        agg: ForecastAgg = latest_run,
        run_ts_tolerance: timedelta = timedelta(seconds=1),
    ):
        super().__init__(locations, agg, run_ts_tolerance)
        self._path = path

    def _load(
        self,
        start: datetime,
        stop: datetime | None,
        columns: Sequence[str],
        locations: Sequence[str],
        max_run_ts: datetime | None,
    ) -> pd.DataFrame:
        filters: list[tuple[str, str, object]] = [("time", ">=", start), ("location", "in", list(locations))]
        if stop is not None:
            filters.append(("time", "<", stop))
        if max_run_ts is not None:
            filters.append(("run_ts", "<=", max_run_ts))

        return pd.read_parquet(self._path, columns=["run_ts", "time", "location", *columns], filters=filters)
