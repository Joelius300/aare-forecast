from collections.abc import Sequence
from datetime import datetime, timedelta

import pandas as pd
from psycopg import AsyncConnection, sql

from aare_timescale.postgres import copy_to_df


def get_quantile_col_name(name: str, quantile: float) -> str:
    """Get the name of the db column containing a quantile of a forecasted variable, e.g. temp_q25 for temp and 0.25."""
    return f"{name}_q{quantile * 100:g}"


# not sure if this should be part of the shared timescale package, but later on we'll want to fetch
# forecasts during training as well, so that is a good argument IMO. We'll see.
async def select_forecasts(
    conn: AsyncConnection,
    variable: str,
    at: datetime,
    lookback: str | timedelta,
    horizon: int,
    city: str,
    quantiles: Sequence[float] = (),
) -> pd.DataFrame:
    """
    Select forecasts of a variable (e.g. temp) made between 'at' and 'at - lookback' for a specific location/city
    with a specific horizon. Returns the columns run_ts, time, one named like the variable (median) and one for each of
    the requested quantiles (see get_quantile_column), which are missing (NaN) if they weren't stored for that forecast.
    """
    if isinstance(lookback, str):
        lookback = pd.to_timedelta(lookback).to_pytimedelta()

    columns = [variable, *(get_quantile_col_name(variable, q) for q in quantiles)]
    # precision is up to 6 digits after decimal point, could use TRUNC or ROUND here to avoid but why ¯\_(ツ)_/¯
    query = sql.SQL("""select distinct on (time)
          run_ts,
          time,
          {values}
        from {table}
        where location = %(location)s
          and run_ts between %(at)s - %(lookback)s and %(at)s
          and time >= %(at)s
        order by time, run_ts desc
        limit %(horizon)s
    """).format(values=sql.SQL(", ").join(map(sql.Identifier, columns)), table=sql.Identifier(f"forecast_{variable}"))
    params = dict(at=at, lookback=lookback, horizon=horizon, location=city.upper())
    df = await copy_to_df(conn, query, params)

    return df
