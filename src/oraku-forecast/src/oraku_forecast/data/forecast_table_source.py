import asyncio
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, override

import pandas as pd
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from aare.forecast_source import ForecastAgg, ForecastSource, latest_run


class ForecastTableSource(ForecastSource):
    """
    Forecasts from one of our timescale tables. Data sources are synchronous but the connection pool in the inference service
    is not, so queries are handed over to the event loop of the pool. This means it must be created on the event loop,
    but can be queried from another thread, e.g. using asyncio.to_thread.
    """

    def __init__(
        self,
        connection_pool: AsyncConnectionPool,
        table_name: str,
        locations: Mapping[str, str],
        agg: ForecastAgg = latest_run,
        run_ts_tolerance: timedelta = timedelta(seconds=1),
    ):
        super().__init__(locations, agg, run_ts_tolerance)
        self._connection_pool = connection_pool
        self._table_name = table_name
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()

    @override
    def _load(
        self,
        start: datetime,
        stop: datetime | None,
        columns: Sequence[str],
        locations: Sequence[str],
        max_run_ts: datetime | None,
    ) -> pd.DataFrame:
        if threading.get_ident() == self._loop_thread:
            raise RuntimeError("Would deadlock on the event loop thread, use asyncio.to_thread to query this source")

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

        rows = asyncio.run_coroutine_threadsafe(self._fetch(query), self._loop).result()
        df = pd.DataFrame(rows, columns=all_columns)

        for col in ("run_ts", "time"):
            df[col] = pd.to_datetime(df[col], utc=True)

        # columns that only contain null would otherwise be of type object
        return df.astype({c: float for c in columns})

    async def _fetch(self, query: sql.Composed) -> list[tuple[Any, ...]]:
        async with self._connection_pool.connection() as conn:
            cursor = await conn.execute(query)
            return await cursor.fetchall()
