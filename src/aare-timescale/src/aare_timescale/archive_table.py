import logging
from abc import ABC
from datetime import datetime
from typing import LiteralString

import pandas as pd
from psycopg import AsyncConnection, sql

from aare_timescale.postgres import copy_from_df
from aare_timescale.timescale_table import TimescaleTable

logger = logging.getLogger(__name__)


class ArchiveTable(TimescaleTable, ABC):
    """
    Archive of external forecasts with the primary key (run_ts, location, time). A forecast (= all rows of a location)
    is only stored if it's different from the latest stored one, but then always as a whole. So run_ts is the time we
    first saw this version of the forecast, and not every run of a service has its own rows. Which version was used by
    which run is stored separately, see RunSourcesTable.
    """

    async def insert_changed(self, df: pd.DataFrame, run_ts: datetime) -> dict[str, datetime]:
        """
        Store the forecasts of all locations that changed since they were last stored, using run_ts as their version.
        Returns the current version (= run_ts in this table) of every location in df, whether it changed or not.
        """
        to_store = self._align_columns(df.assign(run_ts=run_ts))
        tmp_name = f"_tmp_{self.table_name}"
        table, tmp = sql.Identifier(self.table_name), sql.Identifier(tmp_name)

        async with self.connection_pool.connection() as conn:
            # compare in the database, because the values are only comparable after they were converted to the column types
            await conn.execute(
                sql.SQL("CREATE TEMP TABLE {tmp} (LIKE {table} INCLUDING DEFAULTS) ON COMMIT DROP").format(
                    tmp=tmp, table=table
                )
            )
            await copy_from_df(conn, to_store, tmp_name)

            fetched = {str(loc) for loc in to_store["location"].unique()}
            versions = await self._get_latest_versions(conn, fetched, to_store["time"].min())
            unchanged = fetched & versions.keys() - await self._get_different(conn, tmp, versions)
            changed = fetched - unchanged

            if changed:
                cols = sql.SQL(", ").join(map(sql.Identifier, self.columns))
                await conn.execute(
                    sql.SQL(
                        "INSERT INTO {table} ({cols}) SELECT {cols} FROM {tmp} WHERE location = ANY(%(changed)s)"
                    ).format(table=table, cols=cols, tmp=tmp),
                    dict(changed=list(changed)),
                )

        logger.debug(f"Stored {len(changed)} of {len(fetched)} locations in {self.table_name}: {sorted(changed)}")

        return {loc: run_ts if loc in changed else versions[loc] for loc in fetched}

    async def _get_latest_versions(
        self, conn: AsyncConnection, locations: set[str], since: datetime
    ) -> dict[str, datetime]:
        """Get the latest version of every location that has data after since (avoids looking at all the chunks)."""
        cursor = await conn.execute(
            sql.SQL(
                "SELECT location, max(run_ts) FROM {table} "
                "WHERE location = ANY(%(locations)s) AND time >= %(since)s GROUP BY location"
            ).format(table=sql.Identifier(self.table_name)),
            dict(locations=list(locations), since=since),
        )
        return dict(await cursor.fetchall())

    async def _get_different(
        self, conn: AsyncConnection, tmp: sql.Identifier, versions: dict[str, datetime]
    ) -> set[str]:
        """Get the locations whose rows in the tmp table are not identical to the ones of the specified versions."""
        # in contrast to =, EXCEPT treats two nulls as equal
        query: LiteralString = """
            WITH fetched AS (SELECT {cols} FROM {tmp}),
            stored AS (
                SELECT {cols} FROM {table}
                JOIN unnest(%(locations)s::text[], %(versions)s::timestamptz[]) AS v (location, run_ts)
                USING (location, run_ts)
            )
            SELECT location FROM (SELECT * FROM fetched EXCEPT SELECT * FROM stored) added
            UNION
            SELECT location FROM (SELECT * FROM stored EXCEPT SELECT * FROM fetched) removed
        """
        cursor = await conn.execute(
            sql.SQL(query).format(
                cols=sql.SQL(", ").join(sql.Identifier(c) for c in self.columns if c != "run_ts"),
                tmp=tmp,
                table=sql.Identifier(self.table_name),
            ),
            dict(locations=list(versions.keys()), versions=list(versions.values())),
        )
        return {row[0] for row in await cursor.fetchall()}
