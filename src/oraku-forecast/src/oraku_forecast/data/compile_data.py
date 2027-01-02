import logging
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import cast

import darts
import pandas as pd
from darts import TimeSeries
from darts.models.forecasting.forecasting_model import GlobalForecastingModel
from darts.utils.ts_utils import retain_period_common_to_all

from aare.data_source import FORECAST, MEASURED, DataSource
from aare.field_request import FieldRequest
from aare.pd_utils import to_utc
from aare_train.compat.types import DataTransformers
from aare_train.darts_utils import get_context_len
from aare_train.features.base.feature import Feature
from aare_train.features.registry import FEATURES
from aare_train.fetching.feature_identifiers import FeatureIdentifiers, all_feature_names, is_masked
from aare_train.fetching.inputs import feature_frame, fetch_inputs, required_sources
from aare_train.wrappers.chronos2 import supports_missing_values
from oraku_forecast.data.inference_data import InferenceData

logger = logging.getLogger(__name__)

# how many extra hours to fetch to be sure we got everything
EXTRA_HOURS = 2

# TODO maybe make this configurable in the forecast service?
MAX_TARGET_AGE = timedelta(hours=6)
"""
Don't make a forecast if the last measurement of the target is older. Only relevant for models that support missing
values, all others need complete data up to the last hour. They forecast from the last measurement on, so without a limit
the forecast could be entirely in the past if a station is offline for days.
"""


# TODO Unit tests would be nice for stuff like this
def get_inference_data(
    features: FeatureIdentifiers,
    model: GlobalForecastingModel,
    sources: Mapping[str, DataSource],
    run_ts: datetime,
    horizon: int,
    as_of: datetime | None = None,
) -> InferenceData:
    """
    Fetch the data required to make a forecast at run_ts for the next horizon hours.
    Set as_of when simulating a run in the past, to only use the data that was available back then.
    Takes as many measurements/inputs as possible from a minimum of the model's "min_target_lag" up to a maximum of the
    model's "get_context_len()".
    Raises if there are gaps in the data, unless the model supports missing values (then they are NaN).
    If the model does support missing values, this function ensures the last measurement isn't too old
    (see MAX_TARGET_AGE).
    """
    # reminder to self: the min in min_target_lag means it's a lower value and further back,
    # it's NOT the minimum it will look back (it's actually the maximum/furthest it will look back)
    min_target_lag, _, min_past_lag, _, min_future_lag, max_future_lag, _ = model.extreme_lags
    assert min_target_lag is not None and min_target_lag < 0, f"Invalid min_target_lag (for us): {min_target_lag}"
    # models with a variable context length only indicate the minimum, but we want to fetch the maximum for best results
    extra_context = get_context_len(model) - abs(min_target_lag)

    # reminder: past covariates are known in the same time-span as the target itself. If the model is AR and has an
    # output chunk len < our desired horizon, then we would need the _past_ covariate ALSO into the future, which is
    # nonsense. So either use future cov, use a model that outputs enough data points that no AR is needed, or turn
    # past cov into an extra AR target.
    #
    # targets and past covariates end at run_ts, so features that are 'measured then forecast' only get measurements.
    # models with a large output chunk length may need future covariates beyond the horizon.
    forecast_end = run_ts + timedelta(hours=horizon + max(max_future_lag or 0, 0) + EXTRA_HOURS)
    series: dict[str, TimeSeries] = {}
    for key, names, min_lag, end in (
        ("series", features["targets"], min_target_lag, run_ts),
        ("past_covariates", features.get("past"), min_past_lag, run_ts),
        ("future_covariates", features.get("future"), min_future_lag, forecast_end),
    ):
        if names:
            assert min_lag is not None, f"Model has features for '{key}', but doesn't use any lags of it"
            group = [FEATURES[name] for name in names]
            if key == "future_covariates":
                _assert_future_is_forecast(group)

            frames = fetch_inputs(group, sources, (_get_start(run_ts, min_lag - extra_context), end), as_of)
            series[key] = _prepare_series(group, frames)

    if supports_missing_values(model):
        series = _align_with_gaps(series, max(horizon, (max_future_lag or 0) + 1))
    elif with_gaps := [key for key, ts in series.items() if not ts.gaps(mode="any").empty]:
        raise ValueError(f"There are (unfillable) gaps in {', '.join(with_gaps)}, cannot make a forecast!")

    last_measurement = to_utc(cast(pd.Timestamp, series["series"].end_time()))
    if run_ts - last_measurement > MAX_TARGET_AGE:
        raise ValueError(f"The last measurement of the target is too old: {last_measurement}")

    return cast(InferenceData, series)  # pyright: ignore[reportInvalidCast]


def get_forecast_source_locations(features: FeatureIdentifiers) -> set[str]:
    """
    Get the (uppercase) locations of which forecasts from forecast sources are used during inference.
    Targets and past covariates only use forecasts if it's explicitly requested.
    """
    future = features.get("future") or []
    inputs = [(name in future, inp) for name in all_feature_names(features) for inp in FEATURES[name].inputs]

    return {
        str(inp.field.location_orig).upper()
        for is_future, inp in inputs
        if inp.source == FORECAST or (is_future and inp.source != MEASURED)
    }


def get_measured_fields(features: FeatureIdentifiers) -> list[FieldRequest]:
    """Get the fields of which influx measurements are used during inference, including the past of future covariates."""
    inputs = [inp for name in all_feature_names(features) for inp in FEATURES[name].inputs]

    return list(dict.fromkeys(inp.field for inp in inputs if inp.source != FORECAST))


def _get_start(run_ts: datetime, min_lag: int) -> datetime:
    if min_lag >= 0:
        return run_ts  # no need to look into the past

    # take data from a bit further in the past than theoretically necessary to definitely get all the required data,
    # darts handles truncation at start and end, so this is just to be safe and shouldn't cause any issues.
    return run_ts - timedelta(hours=abs(min_lag) + EXTRA_HOURS)


def _assert_future_is_forecast(features: list[Feature]):
    for feature in features:
        if MEASURED in required_sources([feature]):
            raise ValueError(
                f"'{feature.name}' can't be a future covariate during inference because it only consists of measurements"
            )


def _prepare_series(features: list[Feature], frames: Mapping[str, pd.DataFrame]) -> TimeSeries:
    # Influx also returns a data point at the very end that's basically at run_ts. feature_frame resamples, so it is
    # dropped in favor of the last full hour. Could also merge it into the next one with mean, but while that would
    # probably increase accuracy at 08:50, it might decrease it at 08:10. For the sake of transparency and simplicity,
    # we just ignore the last "partial" data point.
    tss = [f.make(feature_frame(f, frames)) for f in features]
    # need a single TimeSeries with all relevant components for inference
    return darts.concatenate(retain_period_common_to_all(tss), axis="component")


def _align_with_gaps(series: dict[str, TimeSeries], n_future: int) -> dict[str, TimeSeries]:
    """
    Align the covariates to the target like during training and set missing values to NaN. Future covariates have to
    reach n_future steps beyond the target. The target itself starts and ends with a measurement.
    """
    target = series["series"].strip()
    start, end = cast(pd.Timestamp, target.start_time()), cast(pd.Timestamp, target.end_time())
    freq = cast(pd.DateOffset, target.freq)
    aligned = {"series": target}
    for key, index in (
        ("past_covariates", target.time_index),
        ("future_covariates", pd.date_range(start, end + n_future * freq, freq=freq)),
    ):
        if key in series:
            df = series[key].to_dataframe().reindex(index)
            aligned[key] = TimeSeries.from_dataframe(df, freq=target.freq_str).astype("float32")

    # it would still make a forecast without any weather forecast, but a much worse one
    if (future := aligned.get("future_covariates")) is not None:
        missing = future.to_dataframe().loc[end + freq :].isna().mean()
        if (missing == 1).any():
            raise ValueError(f"There are no forecasts at all for {', '.join(missing.index[missing == 1])}")
        for name, share in missing[missing > 0].items():
            logger.warning(f"{share:.0%} of the forecasted values of '{name}' are missing")

    if (past := aligned.get("past_covariates")) is not None:
        for name, values in past.to_dataframe().items():
            if not is_masked(str(name)) and values.isna().iloc[-1]:
                logger.warning(f"The last value of '{name}' is from {values.last_valid_index()} (target: {end})")

    return aligned


def scale_inference_data(data: InferenceData, scalers: DataTransformers | None) -> InferenceData:
    """Scale the inference data, if scalers are provided."""
    if not scalers:
        return data

    scaled: dict[str, TimeSeries | None] = {}

    # if scalers are provided, it's expected that all targets and covariates have a scaler
    # ps. it's hard to tell the type system that data and scalers have the same keys
    for key in data:
        assert key in scalers, f"Scalers dict was provided, but for '{key}' there wasn't one"
        scaled[key] = scalers[key].transform(data[key])

    return cast(InferenceData, scaled)  # pyright: ignore[reportInvalidCast]
