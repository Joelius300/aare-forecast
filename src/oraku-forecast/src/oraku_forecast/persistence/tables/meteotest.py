from typing import override

from psycopg_pool import AsyncConnectionPool

from aare_timescale.archive_table import ArchiveTable


class MeteotestTable(ArchiveTable):
    def __init__(self, connection_pool: AsyncConnectionPool):
        super().__init__(
            connection_pool,
            "meteotest",
            ["run_ts", "time", "location", "tt", "ff", "rr", "dd", "rh", "ss", "tt_error", "ff_error", "rad_error"],
            allow_extra_columns=True,
            allow_missing_columns=True,
        )

    @override
    async def ensure_table_exists(self):
        async with self.connection_pool.connection() as conn:
            await conn.execute(
                # run_ts is when we first got this forecast, see forecast_sources for which one was used by which run
                """
                CREATE TABLE IF NOT EXISTS meteotest
                (
                    run_ts   timestamptz NOT NULL,
                    time     timestamptz NOT NULL,
                    location text        NOT NULL,
                    tt       real,
                    ff       real,
                    rr       real,
                    dd       real,
                    rh       real,
                    ss       real,
                    PRIMARY KEY (run_ts, location, time)
                );
                """
            )

            await conn.execute("""
                ALTER TABLE meteotest
                ADD COLUMN IF NOT EXISTS tt_error real,
                ADD COLUMN IF NOT EXISTS ff_error real,
                ADD COLUMN IF NOT EXISTS rad_error real;
            """)

            await self.make_hypertable(conn)
