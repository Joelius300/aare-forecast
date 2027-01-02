# not all imports are at the top of this file on purpose

from datetime import UTC, datetime

# run duration of the service should ignore the time needed to import packages, but we still want to log it
import_start_ts = datetime.now(UTC)

import asyncio
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import uvloop
from darts import TimeSeries
from darts.dataprocessing import Pipeline
from darts.dataprocessing.transformers import InvertibleDataTransformer
from darts.models.forecasting.forecasting_model import GlobalForecastingModel

from aare.data_source import DataSource
from aare.field_request import FieldRequest
from aare.locations import METEOTEST_LOCATIONS
from aare.pd_utils import join_many
from aare_influx.remote_existenz_store import RemoteExistenzStore
from aare_logging.logging import setup_logging
from aare_timescale.forecasts import get_quantile_col_name
from aare_timescale.archive_table import ArchiveTable
from aare_timescale.postgres import init_db_pool
from aare_timescale.run_sources_table import RunSourcesTable, SourceStates, find_updates
from aare_timescale.timescale_table import TimescaleTable
from aare_train.compat.types import DataTransformers
from aare_train.darts_utils import predicts_quantiles, to_point_forecast, to_quantile_forecasts
from aare_train.features.water_temp import WaterTemp
from aare_train.fetching.feature_identifiers import FeatureIdentifiers, features_by_location
from aare_train.fetching.inputs import assert_sources_wired
from aare_train.params import set_params_file
from aare_train.storage.metadata import AareModel
from aare_train.storage.model import get_required_sources, load_model_from_meta, load_model_meta
from oraku_forecast.args import CliArgs, parse_cli_args
from oraku_forecast.data.compile_data import (
    get_forecast_source_locations,
    get_inference_data,
    get_measured_fields,
    scale_inference_data,
)
from oraku_forecast.data.forecast_table_source import ForecastTableSource
from oraku_forecast.data.inference_data import InferenceData
from oraku_forecast.data.sources import build_inference_sources
from oraku_forecast.external_sources.external_source import ExternalSource
from oraku_forecast.external_sources.registry import SourceRegistry, Sources
from oraku_forecast.persistence.tables.forecast import ForecastTable, forecast_to_long
from oraku_forecast.persistence.tables.forecast_meta import ForecastMetaTable
from oraku_forecast.version import __version__

logger = logging.getLogger(__name__)

# for now every forecast variable we use is metrological and provided by meteotest. once we want to use different
# forecast providers, e.g. for the flow (bafu) and the lake temperature (alplakes), another layer of routing must be implemented.
FORECAST_SOURCE_NAME = "meteotest"
"""External source (and its table) that provides the forecasts used as model inputs."""

RUN_SOURCES_TABLE_NAME = "forecast_sources"
"""Table with the state of all upstream sources for every forecast run."""

FeaturesByLocation = Mapping[str | None, FeatureIdentifiers]
"""Features per location to forecast. The key is None if the model is for a single location and doesn't specify it."""


async def main_wrapped():
    args = parse_cli_args()
    setup_logging(args.logging_level, args.loki_url, args.loki_password, "aare-oraku-forecast")
    # logs hardware info and ads for other products for every single forecast
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    try:
        await main_unwrapped(args)
    except Exception as e:
        # unless loki is the problem, log the error so it's easier to see what failed
        try:
            logger.error("Forecast run failed catastrophically", exc_info=e)
        except:  # noqa: E722, S110
            pass

        # reraise for the app/container to crash
        raise


async def main_unwrapped(args: CliArgs):
    simulation = False
    now = datetime.now(UTC)
    if args.simulate_runts:
        simulation = True
        logger.info("Simulating runs using existing external (=covariate) data.")

    # only load the metadata for now, the model itself isn't needed if there's nothing to forecast
    model_meta = load_model_meta(args.model_path)
    # set params file for read_params to the one that was used when training the model
    set_params_file(model_meta["params_path"])

    # one model can forecast multiple locations. from here on, the features always contain their location (temp_bern).
    features = features_by_location(model_meta["features"], model_meta.get("locations"))

    async with init_db_pool(args.connection_string) as conn_pool:
        # concrete data sources used as model inputs, they are only queried if the model needs them
        measured = RemoteExistenzStore()
        forecast_source = ForecastTableSource(conn_pool, FORECAST_SOURCE_NAME, METEOTEST_LOCATIONS)
        # fail early if the model needs something we don't provide. older models don't have their sources in the metadata.
        # TODO remove backwards compat once newer model is in production
        needed_sources = set(
            model_meta.get("sources") or get_required_sources(model_meta["features"], model_meta.get("locations"))
        )
        assert_sources_wired(needed_sources, build_inference_sources(measured, forecast_source, now))

        if not simulation:
            run_ts = now
            metadata_table = ForecastMetaTable(conn_pool)
            await metadata_table.ensure_table_exists()
            run_sources_table = RunSourcesTable(conn_pool, RUN_SOURCES_TABLE_NAME)
            await run_sources_table.ensure_table_exists()

            # the service runs much more often than the upstream sources are updated, so only continue if anything is new.
            # note that this fetches all upstream sources, stores them if there is anything new, and then returns the state!
            # for influx, it only checks the latest measurements without storing anything, since the inference will pull
            # from influx directly.
            states = await updated_sources_get_states(
                SourceRegistry.configure_sources(conn_pool), measured, list(features.values()), run_ts
            )
            last_run_ts = await metadata_table.get_last_finished(model_meta, args, __version__)
            last_states = await run_sources_table.select_states(last_run_ts) if last_run_ts else {}
            # everything new is already stored at this point, but only what the model uses can lead to a different forecast
            model_uses = get_used_sources(list(features.values()))
            updates = [key for key in find_updates(states, last_states) if key in model_uses]
            if not updates and not args.force:
                logger.info(f"No relevant updates since the last run ({last_run_ts}), finished in {_since(now)}")
                return

            logger.info(f"Relevant updates since the last run ({last_run_ts}): {_format_updates(updates) or 'none'}")

            model, scalers = load_model_from_meta(model_meta)
            logger.info(f"Loaded model and scalers from '{args.model_path}'")

            # insert partial run metadata record and what the run is based on
            await metadata_table.insert_metadata(run_ts, model_meta, list(features.values()), args, __version__)
            await run_sources_table.insert_states(run_ts, states)

            # create forecast and catch errors (should not raise)
            forecast, error, status = await forecast_once(
                args,
                model,
                features,
                run_ts,
                scalers,
                measured,
                forecast_source,
                available_forecasts={loc for source, loc in states if source == FORECAST_SOURCE_NAME},
            )

            # persist forecast if successful (for at least one location)
            if forecast is not None:
                variable = WaterTemp.base_name()
                await persist_forecast_db(
                    forecast_to_long(forecast, variable, args.quantiles),
                    ForecastTable(conn_pool, variable, args.quantiles),
                )

            # complete run metadata with finish time and success status
            finished_at = datetime.now(UTC)
            await metadata_table.update_metadata(run_ts, status, error, finished_at)
        else:
            # note on simulation:
            # - as shown in notebooks 23, simulation with the same input data is largely accurate with minor precision loss (<0.000001°C)
            # - influxdb data is not archived/snapshotted like external data. what was available at run_ts is approximated
            #   by subtracting the known ingestion delays (see as_of), so INPUT DATA CAN STILL DIFFER SLIGHTLY, e.g. if a
            #   measurement was delayed more than usual or corrected later. for the future, archive influxdb too (?)
            from tqdm import tqdm

            assert args.simulate_runts, "simulation without simulated run_ts??"
            model, scalers = load_model_from_meta(model_meta)
            logger.info(f"Loaded model and scalers from '{args.model_path}'")
            forecasts: list[pd.DataFrame] = []
            for run_ts in tqdm(args.simulate_runts, desc="Simulating runs"):
                # only uses already stored forecasts of external sources
                forecast, error, _ = await forecast_once(
                    args,
                    model,
                    features,
                    run_ts,
                    scalers,
                    measured,
                    forecast_source,
                    available_forecasts=None,
                )
                if forecast is not None:
                    forecasts.append(forecast)
                if error is not None:
                    logger.warning(f"Could not simulate (entire) forecast for run_ts '{run_ts}': {error}")

            # combine all forecasts into a single table
            if not forecasts:
                raise ValueError("Could not simulate a single of the provided run_ts.")

            forecast = pd.concat(forecasts)

            # persist to a single parquet file
            persist_forecast_file(now, forecast, model_meta, args.simulation_file)

    logger.info(f"Finished run in {_since(now)}")


def _since(start: datetime) -> str:
    return f"{datetime.now(UTC) - start} (+ {start - import_start_ts} imports)"


def _format_updates(updates: Sequence[tuple[str, str]]) -> str:
    return ", ".join(f"{source}@{location}" for source, location in updates)


async def forecast_once(
    args: CliArgs,
    model: GlobalForecastingModel,
    features: FeaturesByLocation,
    run_ts: datetime,
    scalers: DataTransformers | None,
    measured: DataSource,
    forecast_source: DataSource,
    available_forecasts: set[str] | None,
) -> tuple[pd.DataFrame | None, str | None, str]:
    """
    Make a forecast for every location. If some of them fail, the others are still returned. available_forecasts are the
    locations (as named by the source) whose current weather forecast could be fetched, or None for a simulation, which
    only uses what is already stored and was available at run_ts.

    Returns the forecast with a column per location (e.g. temp_bern) and quantile (e.g. temp_bern_q25), the errors and the
    status, which is one of
    - success: got a forecast for all locations
    - partial: some locations failed, their columns are missing in the forecast
    - failure: all locations failed, there is no forecast
    """
    # only catches errors during fetching and forecasting, mostly because fetching has external factors.
    # issues with the database or loading the model will only be visible in the app/container logs.
    # the errors here are intended to be stored in the model run metadata.
    forecasts: list[pd.DataFrame] = []
    errors: list[str] = []
    for location, loc_features in features.items():
        try:
            # ensure all forecast sources that the model needs for forecasting this location could be fetched
            if available_forecasts is not None:
                assert_forecasts_available(loc_features, available_forecasts)

            # calculate forecast with loaded model
            forecasts.append(
                await make_forecast(
                    run_ts,
                    loc_features,
                    model,
                    scalers,
                    args.horizon,
                    args.num_samples,
                    args.quantiles,
                    measured,
                    forecast_source,
                    simulation=available_forecasts is None,
                )
            )
        except Exception as e:
            errors.append(f"{location}: {e}" if location else str(e))
            logger.exception(f"Couldn't make the forecast{f' for {location}' if location else ''}.")

    error = "; ".join(errors) or None
    if not forecasts:
        return None, error, "failure"

    # forecasts may start at different times if the measurements of one location are delayed
    forecast = join_many(*forecasts, on="time")
    forecast["run_ts"] = run_ts

    return forecast, error, "partial" if errors else "success"


def assert_forecasts_available(features: FeatureIdentifiers, available_locations: set[str]):
    """Raise if a required forecast couldn't be fetched, it would silently use the stored one that might be outdated."""
    missing = {
        loc
        for loc in get_forecast_source_locations(features)
        if METEOTEST_LOCATIONS.get(loc) not in available_locations
    }
    if missing:
        raise ValueError(
            f"The model needs forecasts, but '{FORECAST_SOURCE_NAME}' could not be fetched and stored "
            + f"for {', '.join(sorted(missing))}"
        )


async def make_forecast(
    run_ts: datetime,
    features: FeatureIdentifiers,
    model: GlobalForecastingModel,
    scalers: DataTransformers | None,
    horizon: int,
    num_samples: int,
    quantiles: Sequence[float],
    measured: DataSource,
    forecast_source: DataSource,
    simulation: bool,
):
    """Collect the inputs for a single location, feed them to the model and return its forecast."""
    # compile inference data. during live inference, always use the latest data
    sources = build_inference_sources(measured, forecast_source, run_ts)
    as_of = run_ts if simulation else None
    # data sources are synchronous, so use a thread to not block the event loop
    data = await asyncio.to_thread(get_inference_data, features, model, sources, run_ts, horizon, as_of)
    data = scale_inference_data(data, scalers)

    # actually make forecast with loaded model
    return predict(model, data, scalers.get("series") if scalers else None, horizon, num_samples, quantiles)


async def updated_sources_get_states(
    sources: Sources, measured: RemoteExistenzStore, features: Sequence[FeatureIdentifiers], run_ts: datetime
) -> SourceStates:
    """
    Fetch all upstream sources, regardless of what the model needs, persist everything that changed in the database,
    then return the state of the source for change tracking. For efficiency, also checks influx state
    (only the time of the latest measurements needed by the model since we don't need to archive that).
    Sources and locations that couldn't be fetched are missing.
    """
    fields = [field for loc_features in features for field in get_measured_fields(loc_features)]
    # fetching sources and persisting them can all be done concurrently, await all together
    results = await asyncio.gather(
        *(_fetch_and_store_external(source_name, **source, run_ts=run_ts) for source_name, source in sources.items()),
        _fetch_measurement_states(measured, fields, run_ts),
        return_exceptions=True,
    )

    states: dict[tuple[str, str], datetime] = {}
    for source_name, result in zip([*sources, "influx"], results, strict=True):
        if isinstance(result, BaseException):
            if isinstance(result, BaseExceptionGroup):  # TaskGroup wraps error(s) in exception group
                error = f"{result}: {' | '.join(str(e) for e in result.exceptions)}"
            else:
                error = str(result)

            logger.error(f"Could not fetch and store '{source_name}': {error}", exc_info=result)
        else:
            states |= result

    return states


async def _fetch_measurement_states(
    measured: RemoteExistenzStore, fields: Sequence[FieldRequest], now: datetime
) -> dict[tuple[str, str], datetime]:
    """Get the time of the latest measurement for every field."""
    latest = await asyncio.to_thread(measured.latest_times, fields, now)
    if missing := set(fields) - latest.keys():
        logger.warning(f"No recent measurements for {', '.join(sorted(map(str, missing)))}")

    return {_get_state_key(field): time for field, time in latest.items()}


def _get_state_key(field: FieldRequest) -> tuple[str, str]:
    """Get (source, location) of a measured field."""
    # the aggregation is part of the name because it determines which measurements are relevant
    return f"{field.measurement}/{field.field}:{field.agg_fn}_{field.freq}", field.location


async def _fetch_and_store_external(
    name: str, source: ExternalSource, table: ArchiveTable, run_ts: datetime
) -> dict[tuple[str, str], datetime]:
    """Fetch data and store what changed in the db. Returns the current version of every fetched location."""
    async with asyncio.TaskGroup() as tg:  # similar to asyncio.gather, just nicer syntax for this use-case
        fetch_task = tg.create_task(source.fetch())  # fetch from external source
        tg.create_task(table.ensure_table_exists())  # create table if needed (without waiting for fetch task)

    # task is 100% already finished here, so call result() directly instead of awaiting it
    df = fetch_task.result()

    # Ps. for myself regarding how async works and compares to C#: coroutines in Python are cold tasks, they are only
    # started once something awaits them. In contrast, C# tasks are always hot, so the second you call a function, it will
    # run everything up the first await. In Python, if you just call an async function, nothing inside of it will run.
    # After playing around, this seems to even be true with create_task, but slightly different. create_task schedules
    # the coroutine as the next task and as soon as a context switch occurs, e.g. because some other task is awaited,
    # this scheduled task will be started while the other one is waiting. In this case here, the first context switch
    # after scheduling happens when the async context manager is exited, so then all scheduled tasks are run concurrently.
    # IIRC you could use asyncio.eager_task_factory for a "hot task" like behavior.

    logger.debug(f"Fetched {len(df)} rows from {name}")
    versions = await table.insert_changed(df, run_ts)

    return {(name, location): version for location, version in versions.items()}


def get_used_sources(features: Sequence[FeatureIdentifiers]) -> set[tuple[str, str]]:
    """
    Get the (source, location) of everything the model uses, named like in the source states. Measurements are separate
    for every variable. Weather forecasts are not, but in practice all variables of a location change at the same time.
    """
    used: set[tuple[str, str]] = set()
    for loc_features in features:
        used |= {_get_state_key(field) for field in get_measured_fields(loc_features)}
        used |= {
            (FORECAST_SOURCE_NAME, METEOTEST_LOCATIONS[loc])
            for loc in get_forecast_source_locations(loc_features)
            if loc in METEOTEST_LOCATIONS  # otherwise the forecast will fail with a helpful error
        }

    return used


def predict(
    model: GlobalForecastingModel,
    data: InferenceData,
    target_scaler: InvertibleDataTransformer | Pipeline | None,
    horizon: int,
    num_samples: int,
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """
    Use the loaded model and fetched data to predict the future temperature. Returns the median (e.g. temp_bern) and the
    specified quantiles (e.g. temp_bern_q25). Quantiles that the model can't predict are omitted.
    """
    args = dict(n=horizon, verbose=False)
    if predicts_quantiles(model):
        args["predict_likelihood_parameters"] = True
    elif model.supports_probabilistic_prediction:
        args["num_samples"] = num_samples

    pred = model.predict(**data, **args)  # not sure why pyright is mad here  # pyright: ignore [reportArgumentType]
    if not isinstance(pred, TimeSeries):
        raise TypeError(f"Model returned '{type(pred)}' instead of TimeSeries.")

    quantile_preds = to_quantile_forecasts(pred, quantiles)  # must split into multiple series to inverse transform
    if missing := [q for q in quantiles if q not in quantile_preds]:
        logger.warning(f"Model doesn't predict these quantiles, storing the forecast without them: {missing}")

    def _to_df(fc: TimeSeries) -> pd.DataFrame:
        if target_scaler:
            assert isinstance(target_scaler, (InvertibleDataTransformer, Pipeline))
            fc = target_scaler.inverse_transform(fc)  # pyright: ignore[reportAssignmentType]
            assert isinstance(fc, TimeSeries), "Not a TimeSeries anymore after inverse transform"

        return fc.to_dataframe()

    dfs = [_to_df(to_point_forecast(pred))]  # first entry is the point forecast (median if probabilistic)
    # then add all the inverse transformed quantiles
    for q, fc in quantile_preds.items():
        df = _to_df(fc)
        df.columns = [get_quantile_col_name(str(col), q) for col in df.columns]
        dfs.append(df)

    # combine all transformed quantiles back into a single df
    df = pd.concat(dfs, axis=1).reset_index(names="time")
    if df.isna().any(axis=None):
        raise ValueError("Model returned missing values")

    return df


async def persist_forecast_db(forecast: pd.DataFrame, table: TimescaleTable):
    """Store the forecast in the timescale database."""
    await table.ensure_table_exists()
    await table.insert(forecast)


def persist_forecast_file(actual_now: datetime, forecast: pd.DataFrame, model_meta: AareModel, output_path: str | None):
    if output_path:
        path = Path(output_path)
    else:
        dir = Path("data/simulated_runs")
        path = dir / (
            f"{actual_now.astimezone().replace(microsecond=0, tzinfo=None).isoformat()}"
            "_"
            f"{model_meta['name']}-{model_meta['version']}.parquet"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_parquet(path, index=False)


if __name__ == "__main__":
    uvloop.run(main_wrapped())
