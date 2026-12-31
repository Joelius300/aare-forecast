from collections.abc import Sequence
from typing import override

import pandas as pd
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from aare.locations import LOC_ALIAS
from aare_timescale.forecasts import get_quantile_col_name
from aare_timescale.timescale_table import TimescaleTable


class ForecastTable(TimescaleTable):
    """
    Forecasts of a single variable made by our own models, for any number of locations.
    The variable is identified by the base name of its feature, e.g. temp for the water temperature,
    which is used for the name of the table (forecast_temp) and the column containing the values (temp).
    Probabilistic forecasts are stored as their median (temp) and additional quantiles (e.g. temp_q25), which are null
    for point forecasts and everything that was stored before the quantile was added.
    """

    def __init__(self, connection_pool: AsyncConnectionPool, variable: str, quantiles: Sequence[float]):
        self.variable: str = variable
        self.quantile_columns: Sequence[str] = [get_quantile_col_name(variable, q) for q in quantiles]
        super().__init__(
            connection_pool,
            f"forecast_{variable}",
            ["run_ts", "time", "location", variable, *self.quantile_columns],
        )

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

            for column in self.quantile_columns:
                await conn.execute(
                    sql.SQL("ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} real;").format(
                        table=sql.Identifier(self.table_name), column=sql.Identifier(column)
                    )
                )


def forecast_to_long(forecast: pd.DataFrame, variable: str, quantiles: Sequence[float]) -> pd.DataFrame:
    """
    Convert a forecast with one column per target (e.g. temp_bern, temp_thun) and optionally its quantiles (e.g.
    temp_bern_q25) to one row per time and location, as stored in ForecastTable. All targets must be of the same
    variable (e.g. temp). Quantiles that aren't in the forecast are NaN.
    Missing values are dropped because the forecasts for the different locations don't necessarily start at the same time.
    """
    index_cols = ["run_ts", "time"]
    quantile_cols = {
        get_quantile_col_name(str(col), q) for col in forecast.columns.difference(index_cols) for q in quantiles
    }
    targets = [str(col) for col in forecast.columns if col not in quantile_cols and col not in index_cols]
    locations = {target: target.removeprefix(f"{variable}_").upper() for target in targets}
    invalid = [target for target, loc in locations.items() if loc not in LOC_ALIAS]
    if invalid:
        raise ValueError(f"Cannot store targets as '{variable}' forecasts: {', '.join(invalid)}")

    parts: list[pd.DataFrame] = []
    for target, location in locations.items():
        # column names of this target to the ones in the table, e.g. temp_bern_q25 -> temp_q25
        columns = {target: variable} | {
            get_quantile_col_name(target, q): get_quantile_col_name(variable, q) for q in quantiles
        }
        part = forecast.reindex(columns=[*index_cols, *columns]).rename(columns=columns)
        part.insert(len(index_cols), "location", location)
        parts.append(part)

    return pd.concat(parts).dropna(subset=[variable], ignore_index=True)
