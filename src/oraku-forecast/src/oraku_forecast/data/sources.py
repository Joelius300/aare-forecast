from datetime import datetime

from aare.data_source import FORECAST, MEASURED, MEASURED_THEN_FORECAST, DataSource
from aare.spliced_source import SplicedSource


def build_inference_sources(measured: DataSource, forecast: DataSource, run_ts: datetime) -> dict[str, DataSource]:
    """Wire the logical sources for a single (live or simulated) run."""
    return {
        MEASURED: measured,
        FORECAST: forecast,
        MEASURED_THEN_FORECAST: SplicedSource(past=measured, future=forecast, split_at=run_ts),
    }
