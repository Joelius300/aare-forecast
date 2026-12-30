import itertools
import json
import logging
import pickle
import re
from collections.abc import Sequence
from datetime import tzinfo
from typing import Literal, overload

import numpy as np
import pandas as pd
from darts import TimeSeries
from darts.models.forecasting.forecasting_model import ForecastingModel
from pandas import DataFrame

from aare.pd_utils import relocalize_times
from aare_train.compat.types import DataTransformers
from aare_train.darts_utils import assert_no_past_cov_leak, get_context_len, split_on_gaps
from aare_train.evaluation.eval_forecast import EvalForecast
from aare_train.evaluation.eval_metric import EvalMetric
from aare_train.evaluation.forecast_samples import ForecastSamples
from aare_train.evaluation.historical_forecasts import historical_forecasts
from aare_train.evaluation.probabilistic import quantile_column
from aare_train.paths import FORECAST_SAMPLES_FOLDER, METRICS_FOLDER

logger = logging.getLogger(__name__)

metrics_idx = {"MAE": 0, "RMSE": 1, "MADPD": 2}
metric_names = list(metrics_idx.keys())
MetricType = Literal["MAE", "RMSE", "MADPD"]


@overload
def evaluate_model(
    model: ForecastingModel,
    val: TimeSeries | list[TimeSeries],
    horizon: int,
    stride: int = 24,
    min_lookback_hours: int = -1,
    *,
    tz: str | tzinfo,
    metric: MetricType = "MAE",
    parallel: bool | int | Literal["auto"] = False,
    verbose: bool = False,
    past_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    future_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    num_samples: int = 128,
    data_transformers: DataTransformers | None = None,
    random_state: int = 42,
    get_raw: Literal[False] = False,
    run_ts_delta: pd.Timedelta = pd.Timedelta(1, "s"),
    month_filter: tuple[int, int] | None = None,
) -> tuple[EvalMetric, ForecastSamples]:
    pass


@overload
def evaluate_model(
    model: ForecastingModel,
    val: TimeSeries | list[TimeSeries],
    horizon: int,
    stride: int = 24,
    min_lookback_hours: int = -1,
    *,
    tz: str | tzinfo,
    metric: MetricType = "MAE",
    parallel: bool | int | Literal["auto"] = False,
    verbose: bool = False,
    past_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    future_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    num_samples: int = 128,
    data_transformers: DataTransformers | None = None,
    random_state: int = 42,
    get_raw: Literal[True],
    run_ts_delta: pd.Timedelta = pd.Timedelta(1, "s"),
    month_filter: tuple[int, int] | None = None,
) -> tuple[EvalMetric, ForecastSamples, pd.DataFrame]:
    pass


# TODO Unit test
def evaluate_model(
    model: ForecastingModel,
    val: TimeSeries | list[TimeSeries],
    horizon: int,
    stride: int = 24,
    min_lookback_hours: int = -1,
    *,
    tz: str | tzinfo,
    metric: MetricType = "MAE",
    parallel: bool | int | Literal["auto"] = False,
    verbose: bool = False,
    past_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    future_cov: TimeSeries | Sequence[TimeSeries] | None = None,
    num_samples: int = 128,
    data_transformers: DataTransformers | None = None,
    random_state: int = 42,
    get_raw: bool = False,
    run_ts_delta: pd.Timedelta = pd.Timedelta(1, "s"),
    month_filter: tuple[int, int] | None = None,
) -> tuple[EvalMetric, ForecastSamples] | tuple[EvalMetric, ForecastSamples, pd.DataFrame]:
    """
    Evaluates a forecasting model on a validation series with a specified stride and forecast horizon.
    Pass a list of subseries without NaNs. If passing a single series, it will be split using split_on_gaps.
    Only models that support missing values can get a list of series with NaNs, forecasts are then only evaluated if all
    of the actual values are known. Models with a quantile likelihood are evaluated by their median and the raw metrics
    include all quantiles (see probabilistic.py for metrics).
    Horizon and stride are in steps of the series' resolution, min_lookback_hours is always in hours.

    The covariates don't need to be sliced exactly, it will use the overlap of the val_subs with the covariates.
    If the future_cov has gaps, make sure that you pass val_subs with only subs where the future_cov has complete data.

    Global Naive Models and zero-shot foundation models are "trained" first to give them knowledge about the dimensions
    etc. all other models are expected to be trained/fitted already.

    Allows for parallelization, but beware that it will replicate the model on multiple processes, so it has to be
    pickleable, and it will multiply memory usage.

    Random state is fixed at 42 by default for reproducibility.

    The timezone (tz) is used to relocalize the times and calculate the mean absolute daily peak difference metric.

    Returns the aggregated metrics as well as the most average, best and worst forecast
    the model made (decided by MAE or whatever you specify).
    Optionally get the raw err and dpd metrics.
    """
    if past_cov is not None:
        assert_no_past_cov_leak(model, horizon)

    if isinstance(val, TimeSeries):
        if past_cov is not None or future_cov is not None:
            logger.warning("Passed covariates but not val_subs, so splits will most likely be incompatible!")

        val_subs = split_on_gaps(val)
    else:
        assert isinstance(val, list), "val must be a list or a TimeSeries"
        val_subs = val

    # TODO add another argument to remove out of season periods in val before evaluating it -> this also automatically
    #  improves parallelization without having to make sure the overlaps are perfect.

    (
        (
            metrics,
            samples,
        ),
        raw_metrics,
    ) = _evaluate_model(
        model,
        val_subs,
        horizon,
        stride,
        metric=metric,
        parallel=parallel,
        verbose=verbose,
        past_cov=past_cov,
        future_cov=future_cov,
        num_samples=num_samples,
        data_transformers=data_transformers,
        random_state=random_state,
        tz=tz,
        run_ts_delta=run_ts_delta,
        month_filter=month_filter,
    )

    # context length is in steps, so it only equals hours if the resolution is 1h
    context = get_context_len(model) * pd.Timedelta(val_subs[0].freq)  # pyright: ignore[reportArgumentType]
    lookback = max(context, pd.Timedelta(hours=min_lookback_hours))
    sample = ForecastSamples(
        *(EvalForecast(val, fc, lookback, EvalMetric.from_row(fc_m), future_cov=future_cov) for fc, fc_m in samples)
    )

    if get_raw:
        assert raw_metrics is not None, "raw metrics were none?!"
        return metrics, sample, raw_metrics

    return metrics, sample


def _evaluate_model(
    model: ForecastingModel,
    val: list[TimeSeries],
    horizon: int,
    stride: int,
    metric: MetricType,
    parallel: bool | int | Literal["auto"],
    verbose: bool,
    past_cov: TimeSeries | Sequence[TimeSeries] | None,
    future_cov: TimeSeries | Sequence[TimeSeries] | None,
    num_samples: int,
    data_transformers: DataTransformers | None,
    random_state: int | None,
    tz: str | tzinfo,
    run_ts_delta: pd.Timedelta,
    month_filter: tuple[int, int] | None,
):
    hf = historical_forecasts(
        model,
        val,
        horizon,
        stride,
        parallel,
        verbose,
        past_cov,
        future_cov,
        num_samples,
        data_transformers,
        random_state,
    )
    hf = [fc for fc_l in hf for fc in fc_l]

    hf_df = hf_to_table(hf, tz, run_ts_delta)
    hf_df = join_true_data(hf_df, val, tz)
    # with missing values in val, only evaluate the forecasts where everything was measured (like without them)
    complete = hf_df["actual"].notna().to_numpy().reshape(len(hf), -1).all(axis=1)
    hf_df = hf_df[complete.repeat(len(hf_df) // len(hf))].reset_index(drop=True)
    hf = [to_point_forecast(fc) for fc in itertools.compress(hf, complete)]
    add_base_errors(hf_df)
    metric_df = get_run_metrics(hf_df)
    metric_df = join_start_end(metric_df, hf_df)

    return get_median_and_samples(hf, metric_df, metric, month_filter), hf_df


def add_base_errors(hf_df: DataFrame):
    """Add 'err' and 'dpd' error metrics to a dataframe with 'pred', 'actual', 'run_ts' and 'time' columns (in-place)."""
    hf_df["err"] = get_err(hf_df)
    hf_df["dpd"] = get_dpd(hf_df)


def get_month_mask(metric_df: pd.DataFrame, month_filter: tuple[int, int]) -> pd.Series:
    """Boolean mask for the forecasts that start and end within the months (inclusive). Needs 'start' and 'end'."""
    filter_start_month, filter_end_month = month_filter
    start_months = metric_df["start"].dt.month
    end_months = metric_df["end"].dt.month
    # make sure to also exclude those that start in december and end in january with the end >= start clause
    return (start_months >= filter_start_month) & (end_months <= filter_end_month) & (end_months >= start_months)


def filter_months(hf_df: pd.DataFrame, month_filter: tuple[int, int]) -> pd.DataFrame:
    """Only keep the raw metrics of forecasts that start and end within the months, see get_month_mask."""
    runs = join_start_end(hf_df[["run_ts"]].drop_duplicates().set_index("run_ts"), hf_df)
    return hf_df[hf_df["run_ts"].isin(runs.index[get_month_mask(runs, month_filter)])]


def _get_quantile_components(fc: TimeSeries) -> dict[float, str]:
    """Get the components of a quantile forecast (e.g. temp_bern_q0.050) by quantile, empty for all other forecasts."""
    matches = {str(c): re.search(r"_q(\d\.\d+)$", str(c)) for c in fc.components}
    return {float(m.group(1)): c for c, m in matches.items() if m}


def to_point_forecast(fc: TimeSeries) -> TimeSeries:
    """Reduce a probabilistic forecast (quantiles or samples) to its median. Others are returned as is."""
    if quantiles := _get_quantile_components(fc):
        if 0.5 not in quantiles:
            raise ValueError("Cannot evaluate a quantile forecast without the median (0.5)")
        median = quantiles[0.5]
        return fc[median].with_columns_renamed(median, median.rsplit("_q", maxsplit=1)[0])

    return fc.median(axis=2) if fc.is_stochastic else fc


def get_median_and_samples(
    hf: list[TimeSeries],
    metric_df: pd.DataFrame,
    metric: MetricType = "MAE",
    month_filter: tuple[int, int] | None = None,
) -> tuple[
    EvalMetric, tuple[tuple[TimeSeries, np.ndarray], tuple[TimeSeries, np.ndarray], tuple[TimeSeries, np.ndarray]]
]:
    """Get aggregated median metrics and best, worst and median forecast samples."""
    assert len(hf) == metric_df.shape[0], "historical forecast don't match metric df"

    if month_filter:
        month_idx = get_month_mask(metric_df, month_filter)
        # select from df and list based on boolean index
        metric_df = metric_df[month_idx]
        hf = list(itertools.compress(hf, month_idx))

    argsort = metric_df[metric].argsort()
    # using len // 2 results in taking the worst of the 2 median ones if n is even (pessimistic)
    best_i, worst_i, med_i = argsort.iat[0], argsort.iat[-1], argsort.iat[len(argsort) // 2]
    best_i, worst_i, med_i = int(best_i), int(worst_i), int(med_i)  # pyright: ignore[reportArgumentType]

    # only need metric columns from now on (in expected order!)
    metric_df = metric_df[metric_names]
    # interestingly median returns an ndarray, std returns a series when using np funcs
    metrics_median = np.median(metric_df, axis=0).astype(float)
    metrics_std = np.std(metric_df, axis=0).astype(float)
    assert isinstance(metrics_median, np.ndarray) and isinstance(metrics_std, pd.Series)
    agg_metrics = EvalMetric.from_row(metrics_median, metrics_std.to_numpy())

    return (
        agg_metrics,
        (
            # forecast with corresponding row of metrics
            (hf[med_i], metric_df.iloc[med_i].to_numpy()),
            (hf[best_i], metric_df.iloc[best_i].to_numpy()),
            (hf[worst_i], metric_df.iloc[worst_i].to_numpy()),
        ),
    )


def hf_to_table(
    hf: list[TimeSeries], tz: str | tzinfo, run_ts_delta: pd.Timedelta = pd.Timedelta(1, "s")
) -> pd.DataFrame:
    """
    Convert a list of historical forecasts to table format with run_ts, time and pred. tz needed to make times aware.
    For probabilistic forecasts, pred is the median. Quantile forecasts also have a column per quantile (e.g. q0.05).
    """
    times = np.stack([fc.time_index.values for fc in hf])

    run_ts = times[:, 0] - run_ts_delta
    run_ts = run_ts.repeat(times.shape[1])

    pred = np.concat([to_point_forecast(fc).values() for fc in hf])

    hf_df = pd.DataFrame(pred, index=times.ravel(), columns=["pred"])
    if quantiles := _get_quantile_components(hf[0]):
        columns = [quantile_column(q) for q in quantiles]
        hf_df[columns] = np.concat([fc[list(quantiles.values())].values() for fc in hf])
    hf_df = hf_df.reset_index(names="time")
    hf_df.insert(0, "run_ts", run_ts)  # add run_ts as first col

    hf_df["time"] = relocalize_times(hf_df["time"], tz)
    hf_df["run_ts"] = relocalize_times(hf_df["run_ts"], tz)

    return hf_df


def join_true_data(hf_df: pd.DataFrame, true_target: list[TimeSeries] | pd.DataFrame, tz: str | tzinfo):
    """
    Add 'actual' column to the historical forecast dataframe for evaluation. Either supply a dataframe directly
    or a list of time series with the target value (e.g. val slices). tz needed to make true times aware.
    """
    if isinstance(true_target, list):
        true_target = pd.concat([v.to_dataframe() for v in true_target])

    if "actual" not in true_target.columns:
        non_time_cols = [c for c in true_target.columns if c not in ("time", "_time")]
        assert len(non_time_cols) == 1, (
            f"more than 1 non-time column in true target data! cannot handle: {non_time_cols}"
        )
        true_target = true_target.rename(columns={non_time_cols[0]: "actual"})

    assert "actual" in true_target.columns, f"'actual' column missing in true df (has {true_target.columns})"

    if "time" not in true_target.columns:
        true_target = true_target.reset_index(names="time")

    # make sure joining with aware timestamps
    true_target["time"] = relocalize_times(true_target["time"], tz)

    return hf_df.join(true_target[["time", "actual"]].set_index("time"), on="time")


def get_dpd(hf_df: pd.DataFrame):
    """Calculate the raw dpd metric from the 'actual' and 'pred' columns together with 'time'."""
    assert hf_df["time"].dt.tz is not None, "Naive timestamps in dpd, will likely introduce alignment errors!"
    # group by run and date of the predicted time
    daily_max = hf_df[["actual", "pred"]].groupby([hf_df["run_ts"], hf_df["time"].dt.date]).transform("max")

    return daily_max["actual"] - daily_max["pred"]


def get_err(hf_df: pd.DataFrame):
    """Calculate the raw y_true - y_pred errors."""
    return hf_df["actual"] - hf_df["pred"]


def get_run_metrics(hf_df: pd.DataFrame):
    """Calculate MAE, RMSE and MADPD per forecast (run)."""
    x = hf_df[["run_ts", "err", "dpd"]].copy()
    x["err_sq"] = x["err"] ** 2
    x[["err", "dpd"]] = x[["err", "dpd"]].abs()

    df_agg = x.groupby("run_ts").agg("mean").rename(columns=dict(err="MAE", err_sq="RMSE", dpd="MADPD"))
    df_agg["RMSE"] = np.sqrt(df_agg["RMSE"])

    return df_agg


def join_start_end(metric_df: pd.DataFrame, hf_df: pd.DataFrame) -> pd.DataFrame:
    """Get the start and end times per historical forecast and join them to another df by run_ts."""
    min_max_time = hf_df["time"].groupby(hf_df["run_ts"]).agg(["min", "max"])
    return metric_df.join(min_max_time.rename(columns=dict(min="start", max="end")), on="run_ts")


def store_results(
    name: str, metrics: EvalMetric, raw_metrics: DataFrame, samples: ForecastSamples, override: bool = False
):
    """Store evaluation results under the respective folders using the provided name.

    - aggregated metrics = /data/metrics/{name}.json
    - raw metrics = /data/metrics/raw/{name}.parquet
    - sample forecasts = /data/forecast_samples/{name}.pkl
    """
    metrics_path = METRICS_FOLDER / f"{name}.json"
    if not override and metrics_path.exists():
        raise ValueError("Cannot store results to disk because they already exist and override isn't set.")

    with open(metrics_path, "wt") as metrics_file:
        json.dump(metrics.to_dict(), metrics_file)

    with open(FORECAST_SAMPLES_FOLDER / f"{name}.pkl", "wb") as forecast_sample_file:
        pickle.dump(samples, forecast_sample_file)

    raw_metrics.to_parquet(METRICS_FOLDER / "raw" / f"{name}.parquet", compression="gzip")
