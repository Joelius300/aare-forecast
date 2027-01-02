import logging
import warnings
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import cast

import pandas as pd
from influxdb_client import InfluxDBClient  # pyright: ignore [reportPrivateImportUsage]
from influxdb_client.client.warnings import MissingPivotFunction
from typing_extensions import deprecated

from aare.constants import TIME
from aare.data_source import IngestionDelays, Period, get_ingestion_delay
from aare.field_request import FieldRequest
from aare.pd_utils import join_many

logger = logging.getLogger(__name__)

# we know when to pivot, and latest_times doesn't need to
warnings.simplefilter("ignore", MissingPivotFunction)

# observed delays between a measurement and its appearance in influx, see notebook 25
DEFAULT_INGESTION_DELAYS: IngestionDelays = {
    ("hydro", None): timedelta(minutes=8),
    ("smn", None): timedelta(minutes=15),
}


def _chain_equality(
    column: str, *values: str | int | Sequence[str | int], separator: str = "or", wrap_in_quotes: bool = True
) -> str:
    """Returns a flux predicate function where a column is tested against one or more values with equality (==)."""
    # using contains(value: r["loc"], set: ["2135", "2030"]) has muuuuch worse performance
    if len(values) == 0:
        raise ValueError("cannot equality-chain 0 values")

    # must check for list or tuple here because strings are also sequences
    if len(values) == 1 and (isinstance(values[0], (list, tuple))):
        # unpack list so you don't have to on the caller's side
        # noinspection PyArgumentList
        return _chain_equality(column, *values[0], separator, wrap_in_quotes)

    q = '"' if wrap_in_quotes else ""
    return "(r) => " + (f" {separator} ".join([f'r["{column}"] == {q}{value}{q}' for value in values]))


Locations = str | int | list[str | int] | None


def _rename_col_after_pivot(df: pd.DataFrame, fields: list[FieldRequest]):
    mapper = {f"{field.field}_{field.location}": field.name for field in fields}
    return df.rename(mapper, axis="columns", errors="raise")


def _normalize_date(date: str | datetime) -> str:
    if isinstance(date, str):
        return date

    assert isinstance(date, datetime) and date.tzinfo is not None, (
        "Must use string or datetime-aware datetime to query influxdb"
    )
    return date.isoformat()


def _normalize_period(period: Period) -> tuple[str, str]:
    if isinstance(period, (str, datetime)):
        # single str or datetime means 'from that point to now'
        return _normalize_date(period), "now()"

    assert isinstance(period, tuple) and len(period) == 2, "Invalid period format"
    return _normalize_date(period[0]), _normalize_date(period[1])


def _latest_relevant(times: pd.Series, field: FieldRequest, now: datetime) -> pd.Timestamp:
    """Get the latest of the measurement times that has an influence on the aggregated field, NaT if there is none."""
    if field.agg_fn == "raw":
        return times.max()

    if field.agg_fn == "first":
        # available as soon as the bucket starts, the rest of the bucket doesn't matter
        return times.groupby(times.dt.floor(field.freq)).min().max()

    # all others use the entire bucket. the current one isn't finished yet, so it's not used by anyone (see resample)
    return times[times < pd.Timestamp(now).floor(field.freq)].max()


class RemoteExistenzStore:
    """Client for fetching data from the remote aare.guru InfluxDB database. Implements DataSource."""

    def __init__(
        self,
        timeout: int = 60_000,
        debug: bool = False,
        ingestion_delays: IngestionDelays = DEFAULT_INGESTION_DELAYS,
    ):
        self._ingestion_delays: IngestionDelays = ingestion_delays
        self.client: InfluxDBClient = InfluxDBClient(
            url="https://influx.konzept.space/",
            # this is a public readonly token, so while not best practice, there's no danger in hard-coding it here :)
            token="0yLbh-D7RMe1sX1iIudFel8CcqCI8sVfuRTaliUp56MgE6kub8-nSd05_EJ4zTTKt0lUzw8zcO73zL9QhC3jtA==",
            org="api.existenz.ch",
            debug=debug,
            timeout=timeout,
        )

    @staticmethod
    def _base_query(
        period: Period,
    ):
        start, stop = _normalize_period(period)

        return f"""baseData = () =>
    from(bucket: "existenzApi")
        |> range(start: {start}, stop: {stop})
        
getField = (tables=<-, measurement, field, loc) =>
    tables
        |> filter(fn: (r) => r._measurement == measurement and r._field == field and r.loc == loc)
        
postProc = (tables=<-) =>
    tables
        |> pivot(rowKey: ["_time"], columnKey: ["_field", "loc"], valueColumn: "_value")
        |> drop(columns: ["_start", "result", "_stop", "table", "_measurement"])

"""

    @staticmethod
    def _ma(period: str):
        return f"|> timedMovingAverage(every: freq, period: {period})"

    @staticmethod
    def _get_resampler(field: FieldRequest) -> str | None:
        if field.agg_fn == "raw":
            if field.freq != "?":
                logger.warning(
                    f"Specified raw data for '{field}', but included an expected frequency '{field.field}'. "
                    + "Frequency is ignored for raw requests, use '?' as freq to disable this warning."
                )

            return None

        if field.agg_fn == "exact":
            # if field.freq != "1h":
            #     raise ValueError("Only supporting 'exact' for 1h atm")
            # !! requires 'import "date"'
            # return "filter(fn: (r) => date.minute(t: r._time) == 0)"
            raise NotImplementedError("Currently not in use, so disallowed :)")

        agg_sampler = f"aggregateWindow(fn: {field.agg_fn}, every: {field.freq}, createEmpty: false"
        # if we agg with first, we want the 10:00 to take 10:00 or 10:10 or ... but by default it would be
        # 11:00 takes 10:00, 10:10, ... so it needs timeSrc. for last and mean, it will agg >=start, <end
        # so 11:00 contains 10:00, 10:10, ..., 10:50 and no more. the point at 11:00 belongs to bucket 11:00-11:50
        if field.agg_fn == "first":
            agg_sampler += ', timeSrc: "_start"'
        agg_sampler += ")"

        return agg_sampler

    def _build_fields_query(
        self,
        period: Period,
        fields: list[FieldRequest],
        as_of: datetime | None = None,
    ):
        query = self._base_query(period)
        for field in fields:
            # must be filtered before aggregating, otherwise a bucket could contain values that weren't known yet
            known_until = _normalize_date(as_of - get_ingestion_delay(self._ingestion_delays, field)) if as_of else None
            resampler = self._get_resampler(field)
            query += (
                f"{field.name} = baseData()\n"
                + f'|> getField(measurement: "{field.measurement}", field: "{field.field}", loc: "{field.location}")\n'
                + (f"|> filter(fn: (r) => r._time <= {known_until})\n" if known_until else "")
                + (f"|> {resampler}\n" if resampler else "")
                + f'|> postProc() |> yield(name: "{field.name}")\n'
            )
        # does yield have significant negative performance implications compared to union? -> couldn't find any yet.

        return query

    def _query(
        self,
        query: str,
        keep_loc: bool,
        locations: Locations,
        fields: list[FieldRequest] | None,
        return_empty: bool,
    ):
        # this function has to accommodate query_hydro and query, which is kinda awkward. could use a refactor.
        df = self.query_raw(query)
        cols = df.columns if isinstance(df, pd.DataFrame) else df[0].columns
        assert not (fields is not None and keep_loc), "keep_loc=True in a field context, unsupported"

        if len(cols) == 0:
            if not return_empty:
                raise ValueError(f"Got no data from influxdb: {df}")

            assert fields is not None, "return_empty=True in a non-field context, unsupported"
            cols = [TIME] + [f.name for f in fields]

            return pd.DataFrame(columns=cols)

        unnecessary_cols = ["result", "table"]
        if (
            not keep_loc
            and "loc" in cols
            and (locations is None or isinstance(locations, (int, str)) or len(locations) == 1)
        ):
            unnecessary_cols.append("loc")

        if isinstance(df, list):
            df = join_many(*(d.drop(unnecessary_cols, axis=1) for d in df), on=TIME)
        else:
            df = df.drop(unnecessary_cols, axis=1)

        if fields is None:
            # pivoting is done on field and loc, so the result will always contain only that. must manually rename.
            return df

        return _rename_col_after_pivot(df, fields)

    @deprecated("Prefer query() with FieldRequest; this gives you hourly means by default!")
    def query_hydro(
        self,
        period: Period,
        locations: str | int | list[str | int],
        fields: str | list[str] = "temperature",
        agg_freq: str = "1h",  # could also read from params
        agg_func: str = "mean",
        agg_create_empty: bool = False,
        keep_loc: bool = False,
    ):
        """Queries hydrology data from the remote influx store by existenz.ch"""
        # can later be split and extended for non-hydro data
        start, stop = _normalize_period(period)

        # NOTE: aggregateWindow 1h on 12:00 will take the values from
        #   11:00 until 12:00 and combine them into a single value
        #   with timestamp ** 12:00 **. This means that filtering from
        #   00:00 to xxxx will result in the first entry being
        #   01:00 (aggregate of the values between 00:00 and 01:00).
        #   This might be important because the first entry the model sees
        #   will be 01:00, but it contains values since 00:00 so it's correct.
        #   Can get confusing, esp. if you filter up to but excluding 2024, you
        #   will still get a timestamp on 2024-01-01T00:00:00 containing the last
        #   hour of 2023. IT DOES NOT CONTAIN VALUES FROM 2024!
        # PS. Maybe training data should also be aligned to first of January for consistency.
        #   But it should be enough to align to the stride used in training and validation (prob daily, so 00:00).
        query = (
            f'from(bucket: "existenzApi")\n'
            f"  |> range(start: {start}, stop: {stop})\n"
            f"  |> filter(fn: {_chain_equality('_measurement', 'hydro')})\n"
            f"  |> filter(fn: {_chain_equality('_field', fields)})\n"
            f"  |> filter(fn: {_chain_equality('loc', locations)})\n"
            f"  |> aggregateWindow(every: {agg_freq}, fn: {agg_func}, createEmpty: {str(agg_create_empty).lower()})\n"
            f'  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")\n'
            f'  |> drop(columns: ["_start", "result", "_stop", "table", "_measurement"])'
        )

        return self._query(query, keep_loc, locations, fields=None, return_empty=False)

    def query(
        self,
        period: Period,
        fields: str | FieldRequest | Iterable[str | FieldRequest],
        as_of: datetime | None = None,
        return_empty: bool = False,
    ):
        """
        Query a list of fields from the influxdb for the specified period. If as_of is set, only use measurements
        that were already available at that time, according to the ingestion delays.

        Will raise if influx does not return any data. Set return_empty=True to instead get an empty DataFrame with
        possibly wrong columns (schema mismatch between success and failure).
        """
        if isinstance(fields, (str, FieldRequest)):
            fields = [fields]

        # TODO allow filtering for months
        assert isinstance(fields, Iterable), "fields should be iterable now"
        requests = [field if isinstance(field, FieldRequest) else FieldRequest.from_str(field) for field in fields]
        query = self._build_fields_query(period, requests, as_of)

        return self._query(query, keep_loc=False, locations=None, fields=requests, return_empty=return_empty)

    def latest_times(
        self, fields: Iterable[FieldRequest], now: datetime, lookback: timedelta = timedelta(days=1)
    ) -> dict[FieldRequest, datetime]:
        """
        Get the time of the latest measurement that has an influence on each of the (aggregated) fields, so you can tell
        whether querying them again would return anything new. Measurements are assumed to be append-only (WHICH
        IS NOT TRUE, influx can sometimes have hole that are later filled, but it's rare -> cannot cleanly reproduce
        all forecasts, so simulations will always have small differences to the archived forecasts).
        Fields without any measurements within the lookback are omitted.
        """
        fields = list(dict.fromkeys(fields))
        series = {(f.measurement, f.field, f.location) for f in fields}
        conditions = " or ".join(
            f'(r._measurement == "{measurement}" and r._field == "{field}" and r.loc == "{loc}")'
            for measurement, field, loc in sorted(series)
        )
        result = self.query_raw(
            f'from(bucket: "existenzApi")\n'
            f"  |> range(start: {_normalize_date(now - lookback)}, stop: {_normalize_date(now)})\n"
            f"  |> filter(fn: (r) => {conditions})\n"
            f'  |> keep(columns: ["_time", "_measurement", "_field", "loc"])'
        )
        df = pd.concat(result) if isinstance(result, list) else result
        if df.empty:
            return {}

        times = {key: group for key, group in df.groupby(["_measurement", "_field", "loc"])[TIME]}
        latest = {
            field: _latest_relevant(times[key], field, now)
            for field in fields
            if (key := (field.measurement, field.field, field.location)) in times
        }

        return {field: time.to_pydatetime() for field, time in latest.items() if not pd.isna(time)}

    def query_raw(self, query: str) -> pd.DataFrame | list[pd.DataFrame]:
        logger.debug("Executing Flux Query:\n{%s}", query)
        return cast(pd.DataFrame | list[pd.DataFrame], self.client.query_api().query_data_frame(query))  # pyright: ignore[reportUnknownMemberType]
