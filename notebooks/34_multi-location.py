import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Multiple locations")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # One model for multiple locations

    Can one model forecast multiple locations, and do they learn from each other? Tested with Bern and Thun as preparation for [#21](https://github.com/Joelius300/aare-forecast/issues/21).

    - **Yes, one Chronos-2 model for both is at least as good as one per location.** MAE over 96 hours, mean of 3 trainings: 0.435 for Bern (0.436 on its own) and 0.528 for Thun (0.551 on its own).
    - **Thun profits from Bern**: the mean error over all 96 hours is 4% lower.
    - **Bern profits in the first hours**: 5% lower in the first 12 hours compared to the model for Bern with upstream, 13% compared to the one without. No difference over all 96 hours.
    - **It partly transfers to a location it has never seen.** Fine-tuned only on the other location, it's better than zero-shot over 96 hours for both, but for Thun it's worse in the first 12 hours.
    - **The linear model profits less.** Pooled, it gets better for Thun but worse for Bern, and it's behind Chronos-2 for both.

    **Caveats**: the weather is measured, not forecast. The best checkpoint of every training was chosen on the same validation data, and in half of it the sensor in Thun is probably off. With only two locations on the same river, it's not clear yet how well this works for others.
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import logging

    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    from aare.constants import TIME
    from aare.field_request import FieldRequest
    from aare_influx.remote_existenz_store import RemoteExistenzStore
    from aare_train.evaluation.evaluation import evaluate_model, filter_months, get_run_metrics
    from aare_train.evaluation.probabilistic import get_crps, get_prob_metrics
    from aare_train.features.registry import FEATURES
    from aare_train.fetching.feature_identifiers import localize_features
    from aare_train.fetching.feature_set import FeatureSet
    from aare_train.fetching.training_sources import build_training_sources
    from aare_train.params import read_params
    from aare_train.paths import METRICS_FOLDER
    from aare_train.storage.model import load_model

    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    return (
        FEATURES,
        FeatureSet,
        FieldRequest,
        METRICS_FOLDER,
        RemoteExistenzStore,
        TIME,
        build_training_sources,
        evaluate_model,
        filter_months,
        get_crps,
        get_prob_metrics,
        get_run_metrics,
        go,
        load_model,
        localize_features,
        np,
        pd,
        px,
        read_params,
    )


@app.cell
def _(read_params):
    params = read_params()
    tz = params["general"]["timezone"]
    season = params["general"]["season_start"], params["general"]["season_end"]
    stride = params["validation"]["stride"]

    MIN_CONTEXT = 168  # same as in the trainer
    LOCATIONS = ["bern", "thun"]
    return LOCATIONS, MIN_CONTEXT, params, season, stride, tz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    Features are specified without a location (`temp`, `tt`, `temp_upstream`) together with a list of locations. The series of all locations are pooled to train a single model, which is then evaluated for each location separately (`CHRONOS2-global-bern`, `CHRONOS2-global-thun`).

    `temp_upstream` is the water temperature of the next location upstream (see `UPSTREAM_LOCATIONS`): Thun for Bern. Thun itself doesn't have one, so there the feature is masked, i.e. it only consists of missing values.

    ```bash
    # one model for both, and one only for Thun. the ones for Bern are from notebook 33
    uv run scripts/train.py chronos2 --version global --locations bern thun --targets temp --past temp_upstream --future tt ss
    uv run scripts/train.py chronos2 --version thun --locations thun --targets temp --future tt ss
    uv run scripts/eval.py CHRONOS2-global
    # a model trained on one location can also be evaluated on others
    uv run scripts/eval.py CHRONOS2-bern --locations thun

    # same with "--version bern --locations bern" and "--version thun --locations thun"
    uv run scripts/train.py lr --version global --locations bern thun --targets temp --future tt tt_log tt_cube tt_sqrt tt_ma3 --hparams regularization=none lag_max=24 lag_step=6
    uv run scripts/chronos2_zeroshot_covariates.py --store --location thun --covariates none tt tt-ss
    uv run dvc repro establish-baselines
    ```

    Same evaluation as in notebook 33: validation data (2019-02 to 2023-01, April - September), perfect weather, nothing on test. All fine-tuned variants were trained 3 times with different seeds, all numbers are the mean of those.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data from Thun

    The measurements from Thun are a lot worse than the ones from Bern:

    - **Most of the large jumps are sensor faults**, mainly 2009 - 2014, 2017, 2020 and 2021. There are almost none in 2019 and 2022, so they aren't typical for the water leaving the lake.
    - Two periods are removed by hand: a broken sensor (2020-02-26 to 2020-03-14) and one that got stuck repeatedly (values above 17 °C between 2020-04-28 and 2020-05-14). The rest is handled by the outlier detection with its own parameters for Thun (`temp_thun` in `params.yaml`). Gaps are only interpolated linearly, because the cubic interpolation overshoots there.
    - **In 2020 and 2021, Thun is about 1 °C warmer compared to Bern than in the other years**, which is most likely the sensor as well. It isn't corrected, because the actual offset isn't known. Half of the validation data is affected, so the metrics for Thun have to be read with care.
    - Air temperature is only available since the end of 2012, sunshine since the end of 2013. Before that they're masked, about 60% of the training data.
    """)


@app.cell
def _(FEATURES, FeatureSet, FieldRequest, RemoteExistenzStore, TIME, build_training_sources, params, pd):
    def _load_thun() -> pd.DataFrame:
        period = params["split"]["train_split"], params["split"]["test_split"]
        fields = [FieldRequest("hydro", "temperature", "1h", "first", loc) for loc in ("thun", "bern")]
        fields += [FieldRequest("smn", "tt", "1h", "first", "thun"), FieldRequest("smn", "ss", "1h", "sum", "thun")]
        df = RemoteExistenzStore().query(period, fields).set_index(TIME).resample("1h").first()
        df.index = df.index.tz_localize(None)

        for loc in ("thun", "bern"):
            fs = FeatureSet(FEATURES[f"temp_{loc}"], sources=build_training_sources(), keep_gaps=True)
            df[f"clean_{loc}"] = fs.get(*period)[0][0].to_dataframe()[f"temp_{loc}"].astype(float)

        return df

    thun = _load_thun()
    return (thun,)


@app.cell(hide_code=True)
def _(mo, pd, thun):
    _raw = thun["temperature_thun"]
    _diff = (thun["clean_thun"] - thun["clean_bern"])[thun.index.month.isin(range(4, 10))]
    _by_year = pd.DataFrame(
        {
            "jumps > 1 °C": (_raw.diff().abs() > 1).groupby(_raw.index.year).sum(),
            "missing after cleanup": thun["clean_thun"].isna().groupby(thun.index.year).mean().map("{:.1%}".format),
            "air temperature missing": thun["tt_thun"].isna().groupby(thun.index.year).mean().map("{:.0%}".format),
            "sunshine missing": thun["ss_thun"].isna().groupby(thun.index.year).mean().map("{:.0%}".format),
            "Thun - Bern, Apr - Sep [°C]": _diff.groupby(_diff.index.year).mean().round(2),
        }
    ).loc[:2022]
    _by_year.index = _by_year.index.astype(str)
    mo.ui.table(_by_year.rename_axis("year").reset_index(), selection=None, page_size=20)


@app.cell(hide_code=True)
def _(go, mo, thun):
    _df = thun["2020-04-28":"2020-05-14"]
    _removed = _df["temperature_thun"].where((_df["temperature_thun"] - _df["clean_thun"]).abs() > 0.01)
    _fig = go.Figure()
    _fig.add_scatter(
        x=_df.index, y=_removed, mode="markers", name="Thun, removed", marker=dict(color="#d64545", size=6)
    )
    _fig.add_scatter(x=_df.index, y=_df["clean_thun"], name="Thun, cleaned", line=dict(color="#6a4ce2", width=2))
    _fig.add_scatter(x=_df.index, y=_df["clean_bern"], name="Bern", line=dict(color="#257de0", width=2))
    _fig.update_layout(
        title="Faulty measurements in Thun",
        yaxis_title="Water temperature [°C]",
        hovermode="x unified",
    )
    mo.vstack([_fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Results

    - **Thun**: the global model is better in every one of the 3 trainings. It's trained for twice as many steps, but that's probably not the reason: the validation loss of the models for Thun alone is lowest before the end of the training and then goes up again.
    - **Thun is harder to forecast than Bern**, with all models. Possible reasons are the lake right above it and the errors of the sensor.
    - **Bern**: the improvement in the first hours is on top of the one from upstream. Beyond 24 hours, there is no difference.
    - **The intervals are still too narrow**, like for all fine-tuned models: only 69% (Bern) and 66% (Thun) of the measurements are in the 80% interval. They'd have to be scaled as in notebook 33, probably with a factor per location.
    - **Upstream is masked for Thun**, and the model copes with that. So locations with and without upstream can be mixed.
    """)


@app.cell
def _(METRICS_FOLDER, filter_months, pd, season):
    def add_lead(raw: pd.DataFrame) -> pd.DataFrame:
        return raw.assign(lead=((raw["time"] - raw["run_ts"]).dt.total_seconds() // 3600 + 1).astype(int))

    def load_raw(name: str) -> pd.DataFrame:
        """Raw metrics of all forecasts in the season."""
        return add_lead(filter_months(pd.read_parquet(METRICS_FOLDER / "raw" / f"{name}.parquet"), season))

    return add_lead, load_raw


@app.cell
def _(
    FEATURES,
    FeatureSet,
    MIN_CONTEXT,
    add_lead,
    build_training_sources,
    evaluate_model,
    filter_months,
    load_model,
    localize_features,
    params,
    pd,
    season,
    stride,
    tz,
):
    def evaluate_lr(version: str, location: str) -> pd.DataFrame:
        """
        Evaluate a linear model on the same forecasts as Chronos-2. It can't deal with missing values, so the start of
        every slice without any has to be aligned.
        """
        meta, model, scalers = load_model(name="LR", version=version)
        features = localize_features(meta["features"], location)
        kwargs = dict(sources=build_training_sources(), split_params=params["split"])
        target_feature = FEATURES[features["targets"][0]]
        targets, _, covs = FeatureSet(target_feature, future=FEATURES.get_many(features["future"]), **kwargs).get_val()
        full = FeatureSet(target_feature, keep_gaps=True, **kwargs).get_val()[0][0]

        context = -model.extreme_lags[0]
        first = full.time_index[MIN_CONTEXT]
        aligned_targets, aligned_covs = [], []
        for target, cov in zip(targets, covs, strict=True):
            if len(target) <= context:
                continue
            offset = int((target.time_index[context] - first).total_seconds() // 3600)
            skip = -offset if offset < 0 else -offset % stride
            if len(target) - skip >= context + params["general"]["forecast_horizon"]:
                aligned_targets.append(target[skip:])
                aligned_covs.append(cov[skip:])

        _, _, raw = evaluate_model(
            model,
            aligned_targets,
            params["general"]["forecast_horizon"],
            stride,
            future_cov=aligned_covs,
            data_transformers=scalers,
            tz=tz,
            month_filter=season,
            get_raw=True,
        )
        return add_lead(filter_months(raw, season))

    return (evaluate_lr,)


@app.cell
def _(LOCATIONS, evaluate_lr, load_raw):
    def _seeds(version: str, location: str):
        return [load_raw(f"CHRONOS2-{version}{seed}-{location}") for seed in ("", "-s1", "-s2")]

    def _load(loc: str):
        other = next(x for x in LOCATIONS if x != loc)
        zero_shot = "CHRONOS2-tt-ss-2048" + ("" if loc == "bern" else f"-{loc}")
        variants = {
            "LR, only this location": [evaluate_lr(loc, loc)],
            "LR, global": [evaluate_lr("global", loc)],
            "Zero-shot": [load_raw(zero_shot)],
            "Fine-tuned, only other location": _seeds(other, loc),
            "Fine-tuned, only this location": _seeds(loc, loc),
        }
        if loc == "bern":
            variants["Fine-tuned, only this location + upstream"] = _seeds("bern-upstream", loc)
        variants["Fine-tuned, global + upstream"] = _seeds("global", loc)

        # only keep the forecasts that all of them have
        runs = set.intersection(*(set(raw["run_ts"]) for raws in variants.values() for raw in raws))
        return {name: [raw[raw["run_ts"].isin(runs)] for raw in raws] for name, raws in variants.items()}

    results = {loc: _load(loc) for loc in LOCATIONS}
    return (results,)


@app.cell(hide_code=True)
def _(get_prob_metrics, get_run_metrics, mo, pd, results):
    def _summarize(raw: pd.DataFrame) -> pd.Series:
        prob = get_prob_metrics(raw)
        metrics = get_run_metrics(raw)[["MAE", "RMSE", "MADPD"]].median().astype(float)
        return pd.concat(
            [metrics, pd.Series({"CRPS": prob["crps"], "coverage_80": prob.get("coverage_80")}, dtype=float)]
        )

    def _table(loc: str):
        rows = {name: sum(_summarize(raw) for raw in raws) / len(raws) for name, raws in results[loc].items()}
        n = next(iter(results[loc].values()))[0]["run_ts"].nunique()
        table = pd.DataFrame(rows).T.round(3).rename_axis("model").reset_index()
        return mo.ui.table(table, selection=None, label=f"{loc.capitalize()} ({n} forecasts)")

    mo.vstack([_table(loc) for loc in results])


@app.cell
def _(get_run_metrics, np, pd, results):
    def compare(loc: str, reference: str, variant: str, hours: tuple[int, int]) -> dict[str, str | float]:
        """
        Difference of the mean MAE with a 95% confidence interval from resampling whole months, because forecasts close
        to each other aren't independent. Uses the mean of all seeds for every forecast.
        """

        def _mae(name: str) -> pd.Series:
            maes = [
                get_run_metrics(raw[raw["lead"].between(*hours)])["MAE"].astype(float) for raw in results[loc][name]
            ]
            return pd.concat(maes, axis=1).mean(axis=1)

        before, after = _mae(reference), _mae(variant)
        diff = after - before
        months = [group.to_numpy() for _, group in diff.groupby(diff.index.strftime("%Y-%m"))]
        rng = np.random.default_rng(42)
        samples = [
            np.concatenate([months[i] for i in rng.integers(0, len(months), len(months))]).mean() for _ in range(2000)
        ]
        low, high = np.quantile(samples, [0.025, 0.975])
        return {
            "location": loc,
            "hours": f"{hours[0]} - {hours[1]}",
            "reference": reference,
            "MAE before": round(before.mean(), 3),
            "MAE after": round(after.mean(), 3),
            "difference": f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]",
            "significant": "yes" if low * high > 0 else "no",
        }

    return (compare,)


@app.cell(hide_code=True)
def _(compare, mo, pd):
    _single, _global = "Fine-tuned, only this location", "Fine-tuned, global + upstream"
    _pairs = [("bern", f"{_single} + upstream", _global), ("bern", _single, _global), ("thun", _single, _global)]
    _rows = [compare(*pair, hours) for pair in _pairs for hours in ((1, 96), (1, 12), (13, 96))]
    mo.ui.table(
        pd.DataFrame(_rows),
        selection=None,
        label="Is the global model with upstream better? (mean MAE, 95% confidence interval)",
    )


@app.cell(hide_code=True)
def _(COLORS, mo, pd, px, results):
    _rows = []
    for _loc, _variants in results.items():
        for _name in COLORS:
            for _raw in _variants.get(_name, []):
                _block = ((_raw["lead"] - 1) // 3 + 1) * 3
                _mae = _raw["err"].abs().groupby(_block).mean().rename("MAE").rename_axis("lead")
                _rows.append(_mae.reset_index().assign(model=_name, location=_loc.capitalize()))
    _df = pd.concat(_rows).groupby(["location", "model", "lead"], sort=False)["MAE"].mean().reset_index()
    _fig = px.line(
        _df,
        x="lead",
        y="MAE",
        color="model",
        facet_col="location",
        color_discrete_map=COLORS,
        labels={"lead": "Lead time [h]", "MAE": "Mean absolute error [°C]", "model": "Model"},
        title="Error by lead time (3h blocks)",
    )
    _fig.update_yaxes(rangemode="tozero")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("location=")))
    _fig.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    mo.vstack([_fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next steps

    - **More locations**: add them to `LOC_ALIAS`, `UPSTREAM_LOCATIONS` and `params.yaml` (cleanup parameters, after looking at the data), then train with `--locations`. Holding out one of them tells how well it works for a location that isn't on the same part of the river.
    - **Forecast for Thun as input for Bern**: notebook 33 shows that a perfect one would more than halve the error for Bern. The global model could forecast Thun first and then use that for Bern. How much is left with a real forecast has to be tested.
    - **Sensor in Thun**: find out what happened in 2020 and 2021, and correct or mask that period.
    - **Memory and runtime on the server** haven't been measured.
    - The forecast service doesn't support models with multiple locations yet, it stops with an error.
    """)


@app.cell(hide_code=True)
def _():
    COLORS = {
        "LR, only this location": "#257de0",
        "Zero-shot": "#f47230",
        "Fine-tuned, only this location": "#00b894",
        "Fine-tuned, global + upstream": "#6a4ce2",
    }
    return (COLORS,)


if __name__ == "__main__":
    app.run()
