import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="10min nowcasting baselines")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 10min nowcasting baselines

    The baselines from `scripts/establish_baselines.py` for `temp_bern`, but at **10min** resolution for the **next 8 hours**:

    - **LOCF**: last known value
    - **SNAIVE (1 day)**: value at the same time yesterday
    - **MEAN (7 days)**: mean of the last 7 days

    Same validation period, season filter and metrics (MAE, RMSE) as the 1h evaluation. MADPD is left out because a daily peak doesn't make sense within 8 hours.
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pandas as pd
    import plotly.express as px
    import torch
    from darts.models import GlobalNaiveAggregate, GlobalNaiveSeasonal
    from darts.utils.missing_values import extract_subseries

    from aare.data_source import MEASURED_THEN_FORECAST, Input
    from aare.field_request import FieldRequest
    from aare_influx.remote_existenz_store import RemoteExistenzStore
    from aare_plotly.charts import quantile_line_chart
    from aare_train.darts_utils import exclude_short_series, get_context_len, to_ts
    from aare_train.evaluation.evaluation import (
        evaluate_model,
        get_month_mask,
        get_run_metrics,
        join_start_end,
    )
    from aare_train.features.base.single_field_feature import SingleFieldFeature
    from aare_train.fetching.feature_set import FeatureSet
    from aare_train.fetching.training_sources import build_training_sources
    from aare_train.params import read_params
    from aare_train.preparation import interpolate_continuous, remove_outliers, resample

    torch.set_float32_matmul_precision("medium")
    return (
        FeatureSet,
        FieldRequest,
        GlobalNaiveAggregate,
        GlobalNaiveSeasonal,
        Input,
        MEASURED_THEN_FORECAST,
        RemoteExistenzStore,
        SingleFieldFeature,
        build_training_sources,
        evaluate_model,
        exclude_short_series,
        extract_subseries,
        get_context_len,
        get_month_mask,
        get_run_metrics,
        interpolate_continuous,
        join_start_end,
        pd,
        px,
        quantile_line_chart,
        read_params,
        remove_outliers,
        resample,
        to_ts,
    )


@app.cell
def _(pd, read_params):
    params = read_params()
    tz = params["general"]["timezone"]
    season = params["general"]["season_start"], params["general"]["season_end"]
    val_period = params["split"]["val_split"], params["split"]["test_split"]
    stride = 5  # ensure every part of the hour is started at once (hour = 6 * 10min parts)

    FREQ = pd.Timedelta("10min")
    HOUR = pd.Timedelta("1h") // FREQ  # steps per hour
    DAY = 24 * HOUR
    HORIZON = 8 * HOUR

    METRICS = ["MAE", "RMSE"]
    return (
        DAY,
        FREQ,
        HORIZON,
        HOUR,
        METRICS,
        params,
        season,
        stride,
        tz,
        val_period,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    Influx stores 10min values, so `first_10m` is just the raw data. Cleanup is reduced to what's valid at 10min:

    - **Range cutoffs**: kept, they don't depend on the resolution.
    - **Diff threshold (1.0 °C)**: dropped, it's tuned to 1h. Even legit 10min diffs are far smaller, so it would never trigger.
    - **Interpolation**: only gaps < 1h, linear. `first_1h` hides those gaps, but at 10min they'd cut the data into tiny pieces. The bounds in `params.yaml` are in steps, so 3 would mean 30min instead of 3h.
    """)


@app.cell
def _(FREQ, FieldRequest, RemoteExistenzStore, resample, val_period):
    # flux only understands 10m, pandas needs 10min
    field = FieldRequest("hydro", "temperature", "10m", "first", "bern")
    raw = resample(RemoteExistenzStore().query(val_period, field), FREQ)
    return field, raw


@app.cell
def _(HOUR, field, interpolate_continuous, params, raw, remove_outliers):
    _outliers = params["features"]["temp_bern"]["outliers"]
    in_range = remove_outliers(raw, _outliers["low_cutoff"], _outliers["high_cutoff"], col=field.name)
    clean = interpolate_continuous(
        in_range,
        linear_gap_bound=HOUR - 1,
        cubic_gap_bound=None,
        median_gap_bound=None,
        drop_filled=True,
        columns=field.name,
    )
    return clean, in_range


@app.cell
def _(DAY, GlobalNaiveAggregate, GlobalNaiveSeasonal, HORIZON):
    models = {
        "LOCF": GlobalNaiveSeasonal(input_chunk_length=1, output_chunk_length=1),
        # daily seasonality
        "SNAIVE (1 day)": GlobalNaiveSeasonal(input_chunk_length=DAY, output_chunk_length=1),
        # weekly mean
        "MEAN (7 days)": GlobalNaiveAggregate(input_chunk_length=7 * DAY, output_chunk_length=HORIZON),
    }
    return (models,)


@app.cell
def _(
    HORIZON,
    clean,
    exclude_short_series,
    extract_subseries,
    field,
    get_context_len,
    models,
    to_ts,
):
    max_context = max(get_context_len(m) for m in models.values())
    val = exclude_short_series(extract_subseries(to_ts(clean, field.name), mode="any"), max_context + HORIZON)
    return max_context, val


@app.cell(hide_code=True)
def _(clean, field, in_range, mo, pd, raw, val):
    _n = len(raw)
    _missing, _missing_in_range, _missing_clean = (df[field.name].isna().sum() for df in (raw, in_range, clean))
    _used = sum(len(s) for s in val)
    mo.ui.table(
        pd.DataFrame(
            [
                ("10min steps in validation period", _n),
                ("missing in influx", _missing),
                ("removed by range cutoffs", _missing_in_range - _missing),
                ("interpolated", _missing_in_range - _missing_clean),
                ("used (slices with full context + horizon)", _used),
            ],
            columns=["", "steps"],
        ).assign(share=lambda df: (df["steps"] / _n).map("{:.2%}".format)),
        selection=None,
        label=f"{len(val)} slices without gaps",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Evaluation

    `evaluate_model` works at 10min. Horizon and stride are in steps.

    Everything up to *Summer days* uses the season filter (`season_start` - `season_end`, so April - September).
    """)


@app.cell
def _(
    FREQ,
    HORIZON,
    evaluate_model,
    get_context_len,
    max_context,
    models,
    params,
    pd,
    season,
    stride,
    tz,
    val,
):
    metrics, samples, _raws = {}, {}, []
    for _name, _model in models.items():
        # cut the start so that all models make their forecasts at the exact same times, regardless of context length
        _val = [s[max_context - get_context_len(_model) :] for s in val]
        metrics[_name], samples[_name], _raw = evaluate_model(
            _model,
            _val,
            HORIZON,
            stride,
            params["validation"]["min_lookback_hours"],
            tz=tz,
            month_filter=season,
            get_raw=True,
            run_ts_delta=FREQ,  # run_ts = time of last known measurement
        )
        _raws.append(_raw.assign(model=_name))

    raw_metrics = pd.concat(_raws, ignore_index=True)
    raw_metrics["lead"] = (raw_metrics["time"] - raw_metrics["run_ts"]) / pd.Timedelta("1h")
    assert raw_metrics.groupby("run_ts")["model"].nunique().eq(len(models)).all(), "models have different run_ts"
    return metrics, raw_metrics, samples


@app.cell
def _(get_month_mask, join_start_end, raw_metrics, season):
    # same season filter as in evaluate_model, but for the raw metrics
    _runs = raw_metrics[["run_ts"]].drop_duplicates().set_index("run_ts")
    _runs = join_start_end(_runs, raw_metrics)
    season_runs = _runs.index[get_month_mask(_runs, season)]
    in_season = raw_metrics[raw_metrics["run_ts"].isin(season_runs)]
    return in_season, season_runs


@app.cell(hide_code=True)
def _(metrics, mo, pd, season_runs):
    mo.vstack(
        [
            mo.md(
                f"### Full 8h forecast\n\nMedian over {len(season_runs)} forecasts (April - September) and STD, same definition as in `data/metrics/*.json`. In °C."
            ),
            mo.ui.table(
                pd.DataFrame({name: m.to_dict() for name, m in metrics.items()})
                .T[["mae", "rmse", "mae_std", "rmse_std"]]
                .rename_axis("model")
                .round(3)
                .reset_index(),
                selection=None,
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Metrics by horizon

    What the metrics would be if the forecast stopped after 1h, 2h, ..., 8h (like `scripts/eval.py --horizon`). Cumulative, so at 4h it's <= 4, while lead time would be exactly == 4.
    """)


@app.cell
def _(HORIZON, HOUR, METRICS, get_run_metrics, in_season, pd):
    def get_metrics_by_horizon(df: pd.DataFrame):
        def _metrics_up_to(hours: int, df: pd.DataFrame):
            return get_run_metrics(df[df["lead"] <= hours])[METRICS].median()

        return pd.DataFrame(
            [
                {"model": model, "horizon": hours, **_metrics_up_to(hours, model_df)}
                for model, model_df in df.groupby("model", sort=False)
                for hours in range(1, HORIZON // HOUR + 1)
            ]
        )

    by_horizon = get_metrics_by_horizon(in_season)
    return by_horizon, get_metrics_by_horizon


@app.cell(hide_code=True)
def _(METRICS, by_horizon, colors, mo, px):
    def plot_by_horizon(df, title: str):
        fig = px.line(
            df.melt(["model", "horizon"], METRICS, var_name="metric", value_name="error"),
            x="horizon",
            y="error",
            color="model",
            facet_col="metric",
            markers=True,
            color_discrete_map=colors,
            labels={"horizon": "Horizon [h]", "error": "Median error [°C]", "model": "Model"},
            title=title,
        )
        fig.update_yaxes(rangemode="tozero")
        fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("metric=")))
        return fig

    _table = by_horizon.pivot(index="horizon", columns="model", values=METRICS).astype(float).round(3)
    _table.columns = [f"{metric} {model}" for metric, model in _table.columns]
    mo.vstack(
        [
            plot_by_horizon(by_horizon, "Metrics by forecast horizon"),
            mo.ui.table(_table.reset_index(), selection=None),
        ]
    )
    return (plot_by_horizon,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Error by lead time / lag

    Error of each individual 10min step (not cumulative). Mean over all forecasts, so outliers have more weight than in the medians above.
    In other notebooks, I sometimes used "lag" for this non-cumulative lead time evaluation.
    """)


@app.cell
def _(in_season):
    by_lead = (
        in_season.assign(ae=in_season["err"].abs(), se=in_season["err"] ** 2)
        .groupby(["model", "lead"], sort=False)
        .agg(MAE=("ae", "mean"), RMSE=("se", lambda s: s.mean() ** 0.5))
        .reset_index()
    )
    return (by_lead,)


@app.cell(hide_code=True)
def _(by_lead, colors, px):
    _fig = px.line(
        by_lead.melt(["model", "lead"], ["MAE", "RMSE"], var_name="metric", value_name="error"),
        x="lead",
        y="error",
        color="model",
        facet_col="metric",
        color_discrete_map=colors,
        labels={"lead": "Lead time [h]", "error": "Error [°C]", "model": "Model"},
        title="Error by lead time / lag",
    )
    _fig.update_yaxes(rangemode="tozero")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("metric=")))
    _fig.update_layout(hovermode="x unified")
    _fig


@app.cell(hide_code=True)
def _(by_lead, mo):
    _mae = by_lead.pivot(index="lead", columns="model", values="MAE")
    _worse = _mae.index[_mae["LOCF"] > _mae["SNAIVE (1 day)"]]
    _crossing = f"after {_worse[0]:.1f}h" if len(_worse) else "never within 8h"
    mo.md(
        f"""
    Mean MAE of LOCF goes from **{_mae["LOCF"].iloc[0]:.3f} °C** after 10min to **{_mae["LOCF"].loc[1.0]:.3f} °C** after 1h and **{_mae["LOCF"].iloc[-1]:.3f} °C** after 8h.
    SNAIVE overtakes LOCF **{_crossing}** (in the medians above, LOCF stays ahead for the full 8h). SNAIVE and MEAN barely depend on the lead time.
    """
    ).callout("info")


@app.cell(hide_code=True)
def _(in_season, mo, models, quantile_line_chart):
    def _chart(model: str):
        _ae = in_season.loc[in_season["model"] == model].assign(ae=lambda df: df["err"].abs()).groupby("lead")["ae"]
        _df = _ae.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
        _df.columns = ["ae" if q == 0.5 else f"ae_q{q * 100}" for q in _df.columns]
        return quantile_line_chart(
            _df.reset_index(),
            "ae",
            "lead",
            title=f"Spread of absolute errors ({model})",
            subtitle="Median with 25-75% and 10-90% quantiles",
            yaxis_label="Absolute error [°C]",
            xaxis_label="Lead time [h]",
        )

    mo.ui.tabs({name: _chart(name) for name in models})


@app.cell(hide_code=True)
def _(in_season, mo, models, px):
    def _heatmap(model: str):
        _df = in_season[in_season["model"] == model]
        _table = _df["err"].abs().groupby([_df["run_ts"].dt.hour, _df["lead"]]).mean().unstack()
        return px.imshow(
            _table,
            aspect="auto",
            color_continuous_scale="Blues",
            zmin=0,
            labels={"x": "Lead time [h]", "y": "Hour of last measurement (local)", "color": "MAE [°C]"},
            title=f"MAE by time of day ({model})",
        )

    mo.vstack(
        [
            mo.md("How hard a forecast is depends a lot on when it's made. LOCF can't know about the daily cycle."),
            mo.ui.tabs({name: _heatmap(name) for name in models}),
        ]
    )


@app.cell(hide_code=True)
def _(mo, samples):
    def _plot(name: str):
        _fig = samples[name].plot(name)
        _fig.set_size_inches(16, 9)
        for ax in _fig.axes:
            ax.set_title(ax.get_title().split(" / MADPD")[0] + "]")
        _fig.tight_layout()
        return _fig

    mo.vstack([mo.md("### Sample forecasts"), mo.ui.tabs({name: _plot(name) for name in samples})])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summer days

    Season only, narrowed down to 12:00 - 20:00 local time. There are two ways to look at it:

    - **Daytime target**: only predicted values between 12:00 and 20:00, no matter when the forecast was made. Same as the hour filter in `reports/model-eval.py`.
    - **Daytime run**: only forecasts made between 12:00 and 20:00, with all of their 8 hours (so up to 04:00).
    """)


@app.cell
def _(in_season, pd, raw_metrics):
    def is_daytime(col: pd.Series):
        time_of_day = col.dt.hour + col.dt.minute / 60
        return time_of_day.between(12, 20)

    scopes = {
        "Full year": raw_metrics,
        "Season": in_season,
        "Daytime target": in_season[is_daytime(in_season["time"])],
        "Daytime run": in_season[is_daytime(in_season["run_ts"])],
    }
    return (scopes,)


@app.cell
def _(METRICS, get_run_metrics, pd, scopes):
    def _summarize(df: pd.DataFrame):
        run_metrics = get_run_metrics(df)[METRICS]
        return {
            "forecasts": len(run_metrics),
            **run_metrics.median(),
            "MAE q90": run_metrics["MAE"].quantile(0.9),
            "bias": -df["err"].mean(),  # err is actual - pred
        }

    scope_metrics = pd.DataFrame(
        [
            {"scope": scope, "model": model, **_summarize(model_df)}
            for scope, df in scopes.items()
            for model, model_df in df.groupby("model", sort=False)
        ]
    )
    return (scope_metrics,)


@app.cell(hide_code=True)
def _(mo, scope_metrics):
    _cols = scope_metrics.select_dtypes("number").columns
    mo.vstack(
        [
            mo.md(
                "Median over all forecasts with a horizon of 8h, in °C. Bias is the mean of prediction - actual, so negative = too cold."
            ),
            mo.ui.table(
                scope_metrics.astype({c: float for c in _cols if c != "forecasts"}).round(3),
                selection=None,
                page_size=12,
            ),
        ]
    )


@app.cell(hide_code=True)
def _(get_metrics_by_horizon, mo, plot_by_horizon, scopes):
    mo.vstack(
        [
            plot_by_horizon(
                get_metrics_by_horizon(scopes[scope]), f"Metrics by forecast horizon ({scope.lower()}, season)"
            )
            for scope in ("Daytime target", "Daytime run")
        ]
    )


@app.cell
def _(pd, scopes):
    scope_by_lead = pd.concat(
        [
            df.assign(MAE=df["err"].abs(), Bias=-df["err"])
            .groupby(["model", "lead"], sort=False)[["MAE", "Bias"]]
            .mean()
            .reset_index()
            .sort_values("lead")
            .assign(scope=scope)
            for scope, df in scopes.items()
        ]
    )
    return (scope_by_lead,)


@app.cell(hide_code=True)
def _(colors, mo, px, scope_by_lead):
    def _plot(metric: str):
        _fig = px.line(
            scope_by_lead,
            x="lead",
            y=metric,
            color="model",
            facet_col="scope",
            color_discrete_map=colors,
            category_orders={"model": list(colors)},
            labels={"lead": "Lead time [h]", metric: f"{metric} [°C]", "model": "Model"},
            title=f"{metric} by lead time",
        )
        _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("scope=")))
        return _fig

    mo.vstack([_plot("MAE"), _plot("Bias")])


@app.cell(hide_code=True)
def _(mo, scope_by_lead):
    def _describe(scope: str):
        _mae = scope_by_lead[scope_by_lead["scope"] == scope].pivot(index="lead", columns="model", values="MAE")
        _worse = _mae.index[_mae["LOCF"] > _mae["SNAIVE (1 day)"]]
        _crossing = f"after {_worse[0]:.1f}h" if len(_worse) else "never within 8h"
        return f"- **{scope}**: {_mae['LOCF'].loc[1.0]:.3f} °C after 1h, {_mae['LOCF'].iloc[-1]:.3f} °C after 8h, SNAIVE overtakes {_crossing}"

    mo.md("Mean MAE of LOCF:\n\n" + "\n".join(_describe(s) for s in scope_by_lead["scope"].unique())).callout("info")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Code paths: what supports 10min?

    The most dangerous one is `FeatureSet`: a 10min feature is silently returned as 1h.
    """)


@app.cell
def _(
    FeatureSet,
    Input,
    MEASURED_THEN_FORECAST,
    SingleFieldFeature,
    build_training_sources,
    field,
):
    class WaterTemp10Min(SingleFieldFeature):
        NAME = "temp"

        def __init__(self):
            super().__init__("temp_bern", Input(field, MEASURED_THEN_FORECAST))

    _targets, _, _ = FeatureSet(WaterTemp10Min(), sources=build_training_sources()).get("2022-07-01", "2022-07-08")
    print(f"requested: {field.freq}, got: {_targets[0].freq_str}")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Works**

    - `RemoteExistenzStore.query` + `FieldRequest` with `10m`
    - `resample(df, "10min")`, `to_ts`, `remove_outliers` without diff threshold, `interpolate_continuous` (bounds in steps)
    - `evaluate_model` and its metrics. Adapted: the lookback of the samples treated the context length (steps) as hours. The 1h results are unchanged.

    **Tried, doesn't work**

    | Path | Problem |
    |:---|:---|
    | `FeatureSet` / `feature_frame` with a `10m` field | silently downsampled to `general.frequency` (1h) |
    | `general.frequency: 10min` with existing features | they still fetch `1h`; the 5 missing steps in between are interpolated, so you get made-up 10min data without an error |
    | `general.frequency: 10min` with a `10m` field | correct resolution, but `outliers` and `interpolate` params are still tuned to 1h |
    | `MeasurementArchiveSource` with `10m` | raises, pandas reads `m` as months. `10min` works there, but influx rejects it |

    **Not tried, from reading the code**

    | Path | Problem |
    |:---|:---|
    | All `Feature` classes | `"1h"` is hard-coded in the `FieldRequest`; `ss` cutoff (60) assumes minutes per hour |
    | `get_inference_data` | `timedelta(hours=...)` for lags and horizon, which are in steps |
    | Trainers and tuners | default lags / chunk lengths (24) mean one day only at 1h, same for `_ma3` features |
    | `ForecastTable` | key is `(run_ts, time)` without model, so two models can't share a `run_ts` |
    | `oraku-influx2pg` | asserts `1h` |
    | `oraku-api` | horizon = steps = hours |
    | `reports/model-eval.py` | lag calculated in full hours |
    | `wrappers/timesfm.py` | `freq="h"` |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Architectural changes for 10min support

    **Resolution**

    1. Make the resolution a property of the feature set / model instead of the global `general.frequency`. Features take it as an argument, `feature_frame` resamples to it and the model metadata stores it. Raise on mismatch.
    2. Store the resolution in `FieldRequest` as `timedelta` and let each source translate it (`10m` for flux, `10min` for pandas).
    3. Specify durations in `params.yaml` as time (`3h`), not steps. Diff thresholds need to be tuned per resolution. Same for horizon, stride and lags: convert to steps only right before darts.
    4. Sums (`ss`, `rr`) need limits per resolution.
    5. Future covariates: check the resolution of the Meteotest forecasts. If they're coarser than 10min, upsample explicitly in the source, not through gap interpolation.

    **Two models (nowcast every 10min, long horizon less often)**

    1. Separate params and metadata per model (resolution, horizon, features), so both can be loaded in the same process. `set_params_file` is a global singleton that can only be set once.
    2. Add model and resolution to the forecast table key, and accuracy views per model.
    3. Separate schedules. Archive the external sources independently of the forecast runs, otherwise Meteotest is fetched and stored every 10min.
    4. Consolidate in a separate step that only reads the latest run of each model: nowcast up to ~8h, long horizon after that, with a blend in the overlap to avoid a jump. Keep the raw forecasts to evaluate and re-blend later.
    5. Define the output resolution of the API (10min then 1h, or all 1h). Existing clients assume 1 step = 1 hour.
    6. Evaluate both models and the blend on the same `run_ts` and target. Nowcasts are only useful if they beat LOCF in the first hours.
    7. Ingestion delay (~8min for hydro) is almost one full step at 10min. This evaluation ignores it, so real lead times are up to one step longer.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Trend correction as alternative

    Since adding a model that can forecast 10min requires quite a few things, maybe trend correction is the way to go (as I first intended). Check notebook 32.
    """)


@app.cell(hide_code=True)
def _():
    colors = {"LOCF": "#257de0", "SNAIVE (1 day)": "#f47230", "MEAN (7 days)": "#00b894"}
    return (colors,)


if __name__ == "__main__":
    app.run()
