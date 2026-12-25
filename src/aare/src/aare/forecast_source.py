from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from aare.constants import TIME
from aare.data_source import Period, period_bounds, to_utc
from aare.field_request import FieldRequest

ForecastAgg = Callable[[pd.DataFrame, datetime | None], pd.Series]
"""
Flattens overlapping forecast runs of a single variable. Takes a dataframe with 'run_ts', 'time' and 'value' (which
only contains runs known at as_of) together with as_of, and returns a series of values with unique times as index.
"""


def latest_run(long_df: pd.DataFrame, as_of: datetime | None) -> pd.Series:
    """For every point in time, take the value of the most recent run that contains it. Default ForecastAgg. Disregards as_of."""
    # don't use groupby().last(), that would skip nulls and silently mix in values from older runs
    return long_df.sort_values("run_ts").drop_duplicates("time", keep="last").set_index("time")["value"]


class ForecastSource(ABC):
    """
    DataSource for archived forecasts with potentially overlapping runs. Expects a 'run_ts', 'time' and 'location'
    column and a column per variable (named like FieldRequest.field). Values are returned in the resolution they were
    stored in, so freq and agg_fn of the requested fields are ignored.
    """

    def __init__(
        self,
        locations: Mapping[str, str],
        agg: ForecastAgg = latest_run,
        run_ts_tolerance: timedelta = timedelta(seconds=1),
    ):
        """
        :param locations: Mapping from our location alias (e.g. BRNZ) to the location name in the archive.
        :param agg: How to flatten overlapping forecast runs.
        :param run_ts_tolerance: Runs that are this much newer than as_of still count as known, so you can simulate a
          run without having to specify its run_ts down to the microsecond.
        """
        self._locations = locations
        self._agg = agg
        self._run_ts_tolerance = run_ts_tolerance

    @abstractmethod
    def _load(
        self,
        start: datetime,
        stop: datetime | None,
        columns: Sequence[str],
        locations: Sequence[str],
        max_run_ts: datetime | None,
    ) -> pd.DataFrame:
        """Load 'run_ts', 'time', 'location' and the specified columns for start <= time < stop, run_ts <= max_run_ts."""
        pass

    def _archive_location(self, field: FieldRequest) -> str:
        alias = str(field.location_orig).upper()
        if alias not in self._locations:
            raise ValueError(f"No forecasts for location '{field.location_orig}' (requested by '{field}')")

        return self._locations[alias]

    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame:
        start, stop = period_bounds(period)
        locations = {field: self._archive_location(field) for field in fields}
        columns = list(dict.fromkeys(field.field for field in fields))
        max_run_ts = to_utc(as_of) + self._run_ts_tolerance if as_of is not None else None

        df = self._load(start, stop, columns, list(dict.fromkeys(locations.values())), max_run_ts)
        if df.empty:
            raise ValueError(f"No forecasts available from {start} to {stop} (as of {as_of or 'now'})")

        series: list[pd.Series] = []
        for field, location in locations.items():
            long_df = df.loc[df["location"] == location, ["run_ts", "time", field.field]]
            series.append(self._agg(long_df.rename(columns={field.field: "value"}), as_of).rename(field.name))

        return pd.concat(series, axis=1).sort_index().reset_index(names=TIME)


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
