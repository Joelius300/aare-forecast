from typing import override

import pandas as pd
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from aare.locations import LOC_ALIAS
from aare_timescale.timescale_table import TimescaleTable


class ForecastTable(TimescaleTable):
    """
    Forecasts of a single variable made by our own models, for any number of locations.
    The variable is identified by the base name of its feature, e.g. temp for the water temperature,
    which is used for the name of the table (forecast_temp) and the column containing the values (temp).
    """

    def __init__(self, connection_pool: AsyncConnectionPool, variable: str):
        super().__init__(connection_pool, f"forecast_{variable}", ["run_ts", "time", "location", variable])
        self.variable: str = variable

    @override
    async def ensure_table_exists(self):
        async with self.connection_pool.connection() as conn:
            await conn.execute(
                # run_ts identifies the run, will be FK to metadata table.
                # location is the uppercase aare guru location (see LOC_ALIAS), same as in the mirror_* tables.
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {table}
                    (
                        run_ts     timestamptz NOT NULL,
                        time       timestamptz NOT NULL,
                        location   text        NOT NULL,
                        {variable} real        NOT NULL,
                        PRIMARY KEY (run_ts, location, time)
                    );
                    """
                ).format(table=sql.Identifier(self.table_name), variable=sql.Identifier(self.variable))
            )

            await self.make_hypertable(conn)


def forecast_to_long(forecast: pd.DataFrame, variable: str) -> pd.DataFrame:
    """
    Convert a forecast with one column per target (e.g. temp_bern, temp_thun) to one row per time and location,
    as stored in ForecastTable. All targets must be of the same variable (e.g. temp).
    Missing values are dropped because the forecasts for the different locations don't necessarily start at the same time.
    """
    df = forecast.melt(id_vars=["run_ts", "time"], var_name="target", value_name=variable)
    locations = {target: target.removeprefix(f"{variable}_").upper() for target in df["target"].unique()}
    invalid = [target for target, loc in locations.items() if loc not in LOC_ALIAS]
    if invalid:
        raise ValueError(f"Cannot store targets as '{variable}' forecasts: {', '.join(invalid)}")

    df["location"] = df["target"].map(locations)

    return df[["run_ts", "time", "location", variable]].dropna(subset=[variable], ignore_index=True)
