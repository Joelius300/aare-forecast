from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import override

import pandas as pd
import psycopg
from psycopg import sql

from aare.forecast_source import ForecastAgg, ForecastSource, latest_run


class ForecastTableSource(ForecastSource):
    """
    Forecasts from one of our timescale tables. Opens its own short-lived synchronous connection per query, because
    data sources are synchronous but the connection pool is not.
    """

    def __init__(
        self,
        connection_string: str,
        table_name: str,
        locations: Mapping[str, str],
        agg: ForecastAgg = latest_run,
        run_ts_tolerance: timedelta = timedelta(seconds=1),
    ):
        super().__init__(locations, agg, run_ts_tolerance)
        self._connection_string = connection_string
        self._table_name = table_name

    @override
    def _load(
        self,
        start: datetime,
        stop: datetime | None,
        columns: Sequence[str],
        locations: Sequence[str],
        max_run_ts: datetime | None,
    ) -> pd.DataFrame:
        conditions = [sql.SQL("time >= {}").format(start), sql.SQL("location = ANY({})").format(list(locations))]
        if stop is not None:
            conditions.append(sql.SQL("time < {}").format(stop))
        if max_run_ts is not None:
            conditions.append(sql.SQL("run_ts <= {}").format(max_run_ts))

        all_columns = ["run_ts", "time", "location", *columns]
        query = sql.SQL("SELECT {cols} FROM {table} WHERE {conditions}").format(
            cols=sql.SQL(", ").join(sql.Identifier(c) for c in all_columns),
            table=sql.Identifier(self._table_name),
            conditions=sql.SQL(" AND ").join(conditions),
        )

        with psycopg.connect(self._connection_string) as conn:
            df = pd.DataFrame(conn.execute(query).fetchall(), columns=all_columns)

        for col in ("run_ts", "time"):
            df[col] = pd.to_datetime(df[col], utc=True)

        # columns that only contain null would otherwise be of type object
        return df.astype({c: float for c in columns})
