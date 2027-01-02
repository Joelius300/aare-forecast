from datetime import datetime, timedelta, tzinfo
from typing import LiteralString, cast

import pandas as pd
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from aare.locations import LOC_ALIAS
from aare_timescale.forecasts import select_forecasts
from aare_timescale.postgres import copy_to_df
from oraku_api.dto import ModelInfo
from oraku_api.variables import VARIABLE_QUANTILES


async def _fetch_flow_forecast(
    conn: AsyncConnection, at: datetime, lookback: str | timedelta, horizon: int, city: str
) -> pd.DataFrame:
    """
    Select BAFU flow forecasts made between 'at' and 'at - lookback' for a specific location/city with a specific horizon.
    NOTE: Will rename our estimate of when the forecast was made to run_ts for compatibility, but do the actual
    lookback check on the runs of our service, to make sure it only fails if WE didn't fetch the forecasts in the specified
    lookback (no matter how old the forecast actually is). This is mostly for consistency with the rest and because
    the lookback is designed to reasonably handle forecast service outages (rather than "quality control").
    If forecasts need to be made more often, that's not an issue of the API. Also avoids separate maximum_forecast_age.
    """
    if isinstance(lookback, str):
        lookback = pd.to_timedelta(lookback).to_pytimedelta()

    loc = LOC_ALIAS[city.upper()]["hydro"]
    if not loc:
        raise ValueError(f"Could not determine hydro station id of '{city}'")
    loc = str(loc)

    # a forecast is only stored when it changed, so bafu_flow.run_ts is when we first saw it, which can be long before the
    # lookback. forecast_sources contains which one was the current one (state = bafu_flow.run_ts) for every run that made a
    # temperature forecast. updates of the flow don't trigger one, so there might already be a newer one that isn't
    # referenced yet, hence the greatest (which ignores nulls). the returned run_ts is last_updated, our estimate of when BAFU's models made this forecast based on the first
    # time in the response. since it's a single stored forecast, all rows have the same one.
    query: LiteralString = """select
          last_updated as run_ts,
          time,
          flow
        from bafu_flow
        where location = %(loc)s
          and run_ts = greatest(
            (
              select state
              from forecast_sources
              where source = 'bafu_flow'
                and location = %(loc)s
                and run_ts between %(at)s - %(lookback)s and %(at)s
              order by run_ts desc
              limit 1
            ),
            (
              select max(run_ts)
              from bafu_flow
              where location = %(loc)s
                and run_ts between %(at)s - %(lookback)s and %(at)s
                and time >= %(at)s
            )
          )
          and time >= %(at)s
        order by time
        limit %(horizon)s
    """
    params = dict(at=at, loc=loc, lookback=lookback, horizon=horizon)
    df = await copy_to_df(conn, query, params)

    return df


async def fetch_forecast(
    conn: AsyncConnection, variable: str, from_: datetime, horizon: int, city: str, max_age: str | timedelta, tz: tzinfo
) -> tuple[datetime | None, pd.DataFrame]:
    """
    Get a forecast, localize times and extract the run_ts. Returns (None, empty-df) if no forecast was found.
    NOTE: For flow forecasts (external from BAFU), run_ts is actually our estimate of when they made their forecast
    based on the first time in their response (saved as last_updated in the db).
    """
    # regarding downstream compatibility that run_ts here is when we _think_ BAFU made the forecast:
    #  - it's also used as cache key, but that shouldn't matter since my simple tests show that the values are all
    #    the same when last_updated is the same (duh, but you never know, the length is also inconsistent).
    if variable == "temp":
        df = await select_forecasts(conn, variable, from_, max_age, horizon, city, VARIABLE_QUANTILES[variable])
    elif variable == "flow":
        df = await _fetch_flow_forecast(conn, from_, max_age, horizon, city)
    else:
        raise ValueError(f"Invalid variable '{variable}'")

    if df.empty:
        return None, df

    # if speed is important, it's probably faster to use .dt.strftime() to convert pd.Timestamp directly to str
    df["time"] = pd.to_datetime(df["time"]).dt.tz_convert(tz).apply(pd.Timestamp.to_pydatetime)

    run_ts_unique = df["run_ts"].unique()
    assert len(run_ts_unique) == 1, "fetched more than one run, currently not supported so it shouldn't happen"
    run_ts = cast(str, run_ts_unique.item())
    run_ts = datetime.fromisoformat(run_ts).astimezone(tz)

    return run_ts, df


async def fetch_model_info(conn: AsyncConnection, run_ts: datetime) -> ModelInfo:
    # could also just "join forecast_meta as meta on pred.run_ts=meta.run_ts" in select_forecasts
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            "select model_name as name, model_version as version from forecast_meta where run_ts=%s", [run_ts]
        )
        row = await cur.fetchone()
        assert row is not None, "got none when selecting model, what run_ts did you pass??"

        return ModelInfo.model_validate(row)
