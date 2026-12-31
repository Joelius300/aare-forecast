import logging
import re
from collections.abc import Sequence
from typing import cast, overload

import darts
import numpy as np
import pandas as pd
from darts import TimeSeries
from darts.models.forecasting.forecasting_model import ForecastingModel, GlobalForecastingModel
from darts.utils.likelihood_models.torch import QuantileRegression
from darts.utils.missing_values import extract_subseries
from darts.utils.ts_utils import retain_period_common_to_all

from aare.constants import TIME
from aare.pd_utils import ensure_frame
from aare_train.compat.types import ExtremeLags

logger = logging.getLogger(__name__)


def to_ts(df: pd.DataFrame | pd.Series, col: str | list[str] | None = None, freq: str | None = None) -> TimeSeries:
    """
    Transforms a dataframe into a darts TimeSeries using the predefined TIME column (or index).
    Remove all time zone information.

    Can optionally pass a frequency, otherwise it will try to infer.
    """
    tdf: pd.DataFrame
    if isinstance(df, pd.Series):
        tdf = df.to_frame()
    elif TIME in df.columns:
        tdf = df.set_index(TIME)
    else:
        tdf = df

    if col:
        tdf = ensure_frame(tdf[col])

    assert isinstance(tdf.index, pd.DatetimeIndex), "Index should now be a time index"
    index = cast(pd.DatetimeIndex, tdf.index)
    # turn it into timezone-naive timestamps because that's what darts wants.
    # all the data is in UTC anyway, so a conversion is necessary on display no matter what.
    # TODO check that _if_ the data has a timezone, it's UTC
    index = index.tz_localize(None)

    if index.freq is None:
        if freq is None:
            inf_freq = pd.infer_freq(index)
            if inf_freq is None:
                raise ValueError("Could not infer frequency from data.")
            freq = inf_freq
        # well it works, what do you want me to do pyright?
        index.freq = freq  # pyright: ignore [reportAttributeAccessIssue]
    else:
        if freq != index.freq:
            logger.warning(f"Explicitly passed freq '{freq}', but series already has frequency '{index.freq}'")

    tdf.index = index

    ts = TimeSeries.from_dataframe(tdf, freq=cast(str | int, index.freq))
    # darts only supports 32 and 64 sadly. No need for high 64 precision.
    ts = ts.astype(np.float32)  # pyright: ignore [reportArgumentType]

    return ts


def get_data_stats(train_target_subs: list[TimeSeries], val_target_subs: list[TimeSeries]):
    """Get some train/val data stats for logging."""
    train_lens = [len(x) for x in train_target_subs]
    val_lens = [len(x) for x in val_target_subs]

    return {
        "train_lens": train_lens,
        "train_len_total": sum(train_lens),
        "train_n_subs": len(train_lens),
        "val_lens": val_lens,
        "val_len_total": sum(val_lens),
        "val_n_subs": len(val_lens),
        "val_split": sum(val_lens) / (sum(val_lens) + sum(train_lens)),
    }


def trunc_common(*ts: TimeSeries):
    """
    Truncate a set of time series with different components to the longest common continuous slice (no NaN).
    Will return in the same order so x, y, z = trunc_common(x, y, z).
    Make sure that there are no duplicate keys between the components.
    """
    # incorrect typing in darts, retain_period_common_to_all could take any iterable
    tss = list(ts)
    tss = retain_period_common_to_all(tss)  # first truncate to the common time slice (regardless of nan)
    full = darts.concatenate(tss, axis="component")  # then concat all of the components together
    longest = full.longest_contiguous_slice(mode="any")  # then slice and only keep the longest period without nan

    # then reconstruct the individual series
    return tuple(
        [longest[ts.components.to_list()] for ts in tss]  # pyright: ignore[reportArgumentType,reportCallIssue]
    )


@overload
def exclude_short_series(series: Sequence[TimeSeries], min_len: int) -> list[TimeSeries]:
    pass


@overload
def exclude_short_series(series: None, min_len: int) -> None:
    pass


def exclude_short_series(series: Sequence[TimeSeries] | None, min_len: int) -> list[TimeSeries] | None:
    """Create a new list only containing series that are at least min_len long."""
    return [ts for ts in series if len(ts) >= min_len] if series is not None else None


def model_needs_fc(model: GlobalForecastingModel):
    """
    Get whether the model is using future covariates per extreme_lags.
    model.uses_future_covariates is only set after fitting.
    Returns true with a warning if future covariates are required but the lags are only in the past.
    """
    lags: ExtremeLags = model.extreme_lags
    max_fut_lag = lags[5]

    # if the max future lag is none, no future covariates are used at all
    if max_fut_lag is None:
        return False

    if max_fut_lag < 0:
        logger.warning("Maximum future lag is less than 0, so you could use past covariates instead.")

    return True


def get_context_len(model: ForecastingModel) -> int:
    """Get the context length of a forecasting model for inference (the maximum if it supports variable lengths)."""
    if hasattr(model, "context_length"):
        # for our own wrappers and such
        context_len = model.context_length  # pyright: ignore [reportAttributeAccessIssue, reportUnknownMemberType]
    elif hasattr(model, "input_chunk_length"):
        # for torch models, including those with variable input lengths like Chronos, where min_input_chunk_length
        # indicates the minimum required and input_chunk_length indicates the maximum allowed.
        context_len = model.input_chunk_length  # pyright: ignore [reportAttributeAccessIssue, reportUnknownMemberType]
    else:
        min_target_lag_raw = model.extreme_lags[0]
        context_len = abs(min_target_lag_raw) if min_target_lag_raw is not None else None

    if context_len is None:
        raise ValueError("Could not determine context_len of model")

    assert isinstance(context_len, int), "context_len is not int"

    return context_len


def get_model_min_len(model: GlobalForecastingModel):
    """
    Get the minimum required length of a training series so that darts has all required
    past data plus all the true future values required to calculate a loss.
    Darts raises if any of the training series is too short instead of skipping it, so we have to manually filter first.
    """
    # the minimum the model has to look back. For models with a fixed context length, that's also the maximum context
    # length. Models with a variable one (e.g. Chronos-2 with input_chunk_length=(min, max)) only indicate the minimum here,
    # which is what we want, because shorter series are still usable for training. See get_context_len for the maximum.
    # min_train_series_length also includes the output chunk (for torch models it's min context + output chunk),
    # otherwise there wouldn't be a single complete training sample.
    return max(abs(model.extreme_lags[0] or 0), model.min_train_series_length)


def assert_no_past_cov_leak(model: ForecastingModel, horizon: int):
    """Raise if the model would need past covariates from after the forecast start to reach the horizon.

    Beyond output_chunk_length, darts predicts auto-regressively and reads later past covariates, which don't exist at
    inference time. During evaluation it only warns about it, so the metrics would silently be too good.
    """
    if (ocl := model.output_chunk_length or 0) < horizon:
        raise ValueError(f"Past covariates require output_chunk_length >= horizon ({horizon}), got {ocl}")


def align_to(series: TimeSeries, reference: TimeSeries) -> TimeSeries:
    """Align a series to the time index of a reference by cutting what's outside and filling what's missing with NaN."""
    if series.time_index.equals(reference.time_index):
        return series

    df = series.to_dataframe().reindex(reference.time_index)
    return TimeSeries.from_dataframe(df, freq=reference.freq_str)


def split_on_gaps(series: TimeSeries) -> list[TimeSeries]:
    """Split a series into subseries without any NaNs, i.e. a NaN in a single component is already a gap."""
    # darts 0.48 raises if only some components are NaN at the start or end, because it just strips timestamps where all
    # of them are. Fixed on darts master, so this can be replaced with extract_subseries once that's released.
    if np.isnan(series.all_values(copy=False)).any(axis=(1, 2)).all():
        return []  # no complete timestamp at all, strip can't deal with that

    return extract_subseries(series.strip(how="any"), mode="any")


def predicts_quantiles(model: ForecastingModel) -> bool:
    """Whether the model can directly forecast quantiles (predict_likelihood_parameters) instead of sampling from them."""
    return isinstance(getattr(model, "likelihood", None), QuantileRegression)


def get_quantile_components(fc: TimeSeries) -> dict[float, str]:
    """Get the components of a quantile forecast (e.g. temp_bern_q0.050) by quantile, empty for all other forecasts."""
    matches = {str(c): re.search(r"_q(\d\.\d+)$", str(c)) for c in fc.components}
    return {float(m.group(1)): c for c, m in matches.items() if m}


def to_point_forecast(fc: TimeSeries) -> TimeSeries:
    """Reduce a probabilistic forecast (quantiles or samples) to its median. Others are returned as is."""
    if quantiles := get_quantile_components(fc):
        if 0.5 not in quantiles:
            raise ValueError("Cannot reduce a quantile forecast to a point forecast without the median (0.5)")
        return _select_quantile_component(fc, quantiles[0.5])

    return fc.median(axis=2) if fc.is_stochastic else fc


def to_quantile_forecasts(fc: TimeSeries, quantiles: Sequence[float]) -> dict[float, TimeSeries]:
    """
    Split a probabilistic forecast (quantiles or samples) into a separate series per requested quantile. They have the
    same component name as the point forecast (e.g. temp_bern), so they can be inverse transformed with the same scaler.
    Quantiles that the forecast doesn't contain are omitted, so it's empty for point forecasts.
    """
    if fc.is_stochastic:
        fc = fc.quantile(list(quantiles))

    components = get_quantile_components(fc)
    return {q: _select_quantile_component(fc, components[q]) for q in quantiles if q in components}


def _select_quantile_component(fc: TimeSeries, component: str) -> TimeSeries:
    """Select a single quantile and remove it from the component name, e.g. temp_bern_q0.050 -> temp_bern."""
    return fc[component].with_columns_renamed(component, component.rsplit("_q", maxsplit=1)[0])
