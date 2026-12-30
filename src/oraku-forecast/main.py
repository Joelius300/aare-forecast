# not all imports are at the top of this file on purpose

from datetime import UTC, datetime

# run duration of the service should ignore the time needed to import packages, but we still want to log it
import_start_ts = datetime.now(UTC)

import asyncio
import logging
from pathlib import Path

import pandas as pd
import uvloop
from darts import TimeSeries
from darts.dataprocessing import Pipeline
from darts.dataprocessing.transformers import InvertibleDataTransformer
from darts.models.forecasting.forecasting_model import GlobalForecastingModel
from psycopg_pool import AsyncConnectionPool

from aare.data_source import DataSource
from aare.locations import METEOTEST_LOCATIONS
from aare_influx.remote_existenz_store import RemoteExistenzStore
from aare_logging.logging import setup_logging
from aare_timescale.postgres import init_db_pool
from aare_timescale.timescale_table import TimescaleTable
from aare_train.compat.types import DataTransformers
from aare_train.features.water_temp import WaterTemp
from aare_train.fetching.feature_identifiers import features_by_location
from aare_train.fetching.inputs import assert_sources_wired
from aare_train.params import set_params_file
from aare_train.storage.metadata import AareModel
from aare_train.storage.model import get_required_sources, load_model
from oraku_forecast.args import CliArgs, parse_cli_args
from oraku_forecast.data.compile_data import get_inference_data, needs_forecast, scale_inference_data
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


async def main_wrapped():
    args = parse_cli_args()
    setup_logging(args.logging_level, args.loki_url, args.loki_password, "aare-oraku-forecast")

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

    # load model and all required accessories into memory
    model_meta, model, scalers = load_model(args.model_path)
    # set params file for read_params to the one that was used when training the model
    set_params_file(model_meta["params_path"])
    logger.info(f"Loaded model, scalers and params from '{args.model_path}'")

    # from here on, the features always contain their location (temp_bern)
    features = list(features_by_location(model_meta["features"], model_meta.get("locations")).values())
    if len(features) > 1:
        raise NotImplementedError("Models for multiple locations are not supported by the forecast service yet")
    model_meta["features"] = features[0]

    async with init_db_pool(args.connection_string) as conn_pool:
        # concrete data sources used as model inputs, they are only queried if the model needs them
        measured = RemoteExistenzStore()
        forecast_source = ForecastTableSource(conn_pool, FORECAST_SOURCE_NAME, METEOTEST_LOCATIONS)
        # fail early if the model needs something we don't provide. older models don't have their sources in the metadata.
        needed_sources = set(model_meta.get("sources") or get_required_sources(model_meta["features"]))
        assert_sources_wired(needed_sources, build_inference_sources(measured, forecast_source, now))

        # initialize metadata store on db if not in a simulation. could be extended to log simulation metadata too.
        metadata_table = ForecastMetaTable(conn_pool) if not simulation else None
        if metadata_table is not None:
            await metadata_table.ensure_table_exists()

        if not simulation:
            run_ts = now
            # insert partial run metadata record
            if metadata_table is not None:
                await metadata_table.insert_metadata(run_ts, model_meta, args, __version__)

            # create forecast and catch errors (should not raise)
            forecast, error, status = await forecast_once(
                args,
                conn_pool,
                model,
                model_meta,
                run_ts,
                scalers,
                measured,
                forecast_source,
                simulation,
            )

            # persist forecast if successful
            if forecast is not None:
                assert error is None
                variable = WaterTemp.base_name()
                await persist_forecast_db(forecast_to_long(forecast, variable), ForecastTable(conn_pool, variable))

            # complete run metadata with finish time and success status
            finished_at = datetime.now(UTC)
            if metadata_table is not None:
                await metadata_table.update_metadata(run_ts, status, error, finished_at)
        else:
            # note on simulation:
            # - as shown in notebooks 23, simulation with the same input data is largely accurate with minor precision loss (<0.000001°C)
            # - influxdb data is not archived/snapshotted like external data. what was available at run_ts is approximated
            #   by subtracting the known ingestion delays (see as_of), so INPUT DATA CAN STILL DIFFER SLIGHTLY, e.g. if a
            #   measurement was delayed more than usual or corrected later. for the future, archive influxdb too.
            from tqdm import tqdm

            assert args.simulate_runts, "simulation without simulated run_ts??"
            forecasts: list[pd.DataFrame] = []
            for run_ts in tqdm(args.simulate_runts, desc="Simulating runs"):
                # only uses already stored forecasts of external sources
                forecast, error, _ = await forecast_once(
                    args,
                    conn_pool,
                    model,
                    model_meta,
                    run_ts,
                    scalers,
                    measured,
                    forecast_source,
                    simulation,
                )
                if forecast is not None:
                    assert error is None
                    forecasts.append(forecast)
                else:
                    logger.warning(f"Could not simulate forecast for run_ts '{run_ts}': {error}")

            # combine all forecasts into a single table
            if not forecasts:
                raise ValueError("Could not simulate a single of the provided run_ts.")

            forecast = pd.concat(forecasts)

            # persist to a single parquet file
            persist_forecast_file(now, forecast, model_meta, args.simulation_file)

    logger.info(f"Finished run in {datetime.now(UTC) - now} (+ {now - import_start_ts} imports)")


async def forecast_once(
    args: CliArgs,
    conn_pool: AsyncConnectionPool,
    model: GlobalForecastingModel,
    model_meta: AareModel,
    run_ts: datetime,
    scalers: DataTransformers | None,
    measured: DataSource,
    forecast_source: DataSource,
    simulation: bool,
):
    status = "success"
    error = None
    forecast = None

    try:
        # calculate forecast with loaded model
        forecast = await make_forecast(
            run_ts,
            model_meta,
            model,
            scalers,
            conn_pool,
            args.horizon,
            args.num_samples,
            measured,
            forecast_source,
            simulation,
        )

        forecast["run_ts"] = run_ts
    except Exception as e:
        # only catches errors during fetching and forecasting, mostly because fetching has external factors.
        # issues with the database or loading the model will only be visible in the app/container logs.
        # the error here is intended to be stored in the model run metadata.
        status = "failure"
        error = str(e)
        logger.exception("Couldn't finish the forecast run.")

    return forecast, error, status


async def make_forecast(
    run_ts: datetime,
    model_meta: AareModel,
    model: GlobalForecastingModel,
    scalers: DataTransformers | None,
    conn_pool: AsyncConnectionPool,
    horizon: int,
    num_samples: int,
    measured: DataSource,
    forecast_source: DataSource,
    simulation: bool,
):
    """Pull and store external sources (unless it's a simulation), feed the model inputs to it, and return forecast."""
    if not simulation:
        # always fetch and archive every external source, regardless of what the model needs
        failed = await archive_external_data(SourceRegistry.configure_sources(conn_pool), run_ts)
        if FORECAST_SOURCE_NAME in failed and needs_forecast(model_meta["features"]):
            # otherwise it would silently fall back to the forecast of an earlier run
            raise ValueError(f"The model needs forecasts, but '{FORECAST_SOURCE_NAME}' could not be fetched and stored")

    # compile inference data. during live inference, always use the latest data
    sources = build_inference_sources(measured, forecast_source, run_ts)
    as_of = run_ts if simulation else None
    # data sources are synchronous, so use a thread to not block the event loop
    data = await asyncio.to_thread(
        get_inference_data, model_meta["features"], model.extreme_lags, sources, run_ts, horizon, as_of
    )
    data = scale_inference_data(data, scalers)

    # actually make forecast with loaded model
    return predict(model, data, scalers.get("series") if scalers else None, horizon, num_samples)


async def archive_external_data(sources: Sources, run_ts: datetime) -> set[str]:
    """
    Pull from all registered external sources and persist their data in the database in the intermediate format.
    Returns the names of all sources that failed.
    """
    # fetching external sources and persisting them can all be done concurrently, await all together
    results = await asyncio.gather(
        *(_fetch_and_store_external(source_name, **source, run_ts=run_ts) for source_name, source in sources.items()),
        return_exceptions=True,
    )

    failed: set[str] = set()
    for source_name, result in zip(sources, results):
        if isinstance(result, BaseException):
            if isinstance(result, BaseExceptionGroup):  # TaskGroup wraps error(s) in exception group
                error = f"{result}: {' | '.join(str(e) for e in result.exceptions)}"
            else:
                error = str(result)

            logger.error(f"Could not fetch and store '{source_name}': {error}", exc_info=result)
            failed.add(source_name)

    return failed


async def _fetch_and_store_external(name: str, source: ExternalSource, table: TimescaleTable, run_ts: datetime):
    """Fetch data and store it in the db."""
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
    df["run_ts"] = run_ts

    await table.insert(df)
    logger.debug(f"Inserted {len(df)} rows into {table.table_name}")


def predict(
    model: GlobalForecastingModel,
    data: InferenceData,
    target_scaler: InvertibleDataTransformer | Pipeline | None,
    horizon: int,
    num_samples: int,
) -> pd.DataFrame:
    """Use the loaded model and fetched data to predict the future temperature."""
    args = dict(n=horizon)
    if model.supports_probabilistic_prediction:
        args["num_samples"] = num_samples

    pred = model.predict(**data, **args)  # not sure why pyright is mad here  # pyright: ignore [reportArgumentType]
    if not isinstance(pred, TimeSeries):
        raise TypeError(f"Model returned '{type(pred)}' instead of TimeSeries.")

    if pred.is_stochastic:
        raise ValueError("Model returned a stochastic forecast; not supported yet")

    if target_scaler:
        assert isinstance(target_scaler, (InvertibleDataTransformer, Pipeline))
        pred = target_scaler.inverse_transform(pred)
        assert isinstance(pred, TimeSeries), "Not a TimeSeries anymore after inverse transform"

    return pred.to_dataframe().reset_index(names="time")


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
