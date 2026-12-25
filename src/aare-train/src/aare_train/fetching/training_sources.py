from pathlib import Path

from aare.data_source import FORECAST, MEASURED, MEASURED_THEN_FORECAST, DataSource
from aare.forecast_source import ForecastAgg, latest_run
from aare.locations import METEOTEST_LOCATIONS
from aare.parquet_source import ParquetSource
from aare_influx.remote_existenz_store import RemoteExistenzStore


def build_training_sources(
    forecast_archive: str | Path | None = None, forecast_agg: ForecastAgg = latest_run
) -> dict[str, DataSource]:
    """
    Wire the logical sources for training and evaluation. Features that are 'measured then forecast' only get
    measurements here (perfect forecast). Pure forecast features need an archive, i.e. a parquet export of the
    meteotest table.
    """
    influx = RemoteExistenzStore()
    sources: dict[str, DataSource] = {MEASURED: influx, MEASURED_THEN_FORECAST: influx}
    if forecast_archive is not None:
        sources[FORECAST] = ParquetSource(forecast_archive, METEOTEST_LOCATIONS, forecast_agg)

    return sources
