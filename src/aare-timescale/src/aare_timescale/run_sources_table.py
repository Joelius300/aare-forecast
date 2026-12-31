from collections.abc import Mapping
from datetime import datetime
from typing import override

import pandas as pd
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from aare_timescale.timescale_table import TimescaleTable

SourceStates = Mapping[tuple[str, str], datetime]
"""
State of the upstream data by (source, location), both named like in the source. What the state is depends on the source:
- for archived forecasts (e.g. meteotest), it's the version, i.e. the run_ts in the table with the name of the source
- for measurements (e.g. hydro/temperature:first_1h), it's the time of the latest one. For simplicity, treated as append-only.
"""


class RunSourcesTable(TimescaleTable):
    """
    References from every run of a service to the state of the upstream data at that time. Can be used to look up what a
    run was based on, and to find out if there is anything new since then.
    """

    def __init__(self, connection_pool: AsyncConnectionPool, table_name: str):
        super().__init__(connection_pool, table_name, ["run_ts", "source", "location", "state"])

    @override
    async def ensure_table_exists(self):
        async with self.connection_pool.connection() as conn:
            await conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {table}
                    (
                        run_ts    timestamptz NOT NULL,
                        source    text        NOT NULL,
                        location  text        NOT NULL,
                        state     timestamptz NOT NULL,
                        PRIMARY KEY (run_ts, source, location)
                    );
                    """
                ).format(table=sql.Identifier(self.table_name))
            )
            # no hypertable, only a few rows per run

    async def insert_states(self, run_ts: datetime, states: SourceStates):
        rows = [(run_ts, source, location, state) for (source, location), state in states.items()]
        await self.insert(pd.DataFrame(rows, columns=list(self.columns)))

    async def select_states(self, run_ts: datetime) -> SourceStates:
        async with self.connection_pool.connection() as conn:
            cursor = await conn.execute(
                sql.SQL("SELECT source, location, state FROM {table} WHERE run_ts = %s").format(
                    table=sql.Identifier(self.table_name)
                ),
                [run_ts],
            )
            return {(source, location): state for source, location, state in await cursor.fetchall()}


def find_updates(current: SourceStates, previous: SourceStates) -> list[tuple[str, str]]:
    """
    Get everything that is new or different compared to the previous states. Something that is missing in the current
    states is not an update; it couldn't be fetched, so we don't know if it changed.
    """
    return sorted(key for key, state in current.items() if previous.get(key) != state)
