import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Chronos-2")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chronos-2

    [Chronos-2](https://arxiv.org/abs/2510.15821) is a pre-trained foundation model for time series. This notebook looks at how well it forecasts the water temperature in Bern without any training (zero-shot) and fine-tuned on our data.

    **Summary** (validation data, April - September, median over 740 forecasts)

    | 96h horizon | MAE | MADPD | CRPS |
    |---|---|---|---|
    | LR (`LR-dev`) | 0.550 | 0.552 | 0.550 |
    | Chronos-2 zero-shot | 0.510 | 0.487 | 0.370 |
    | **Chronos-2 fine-tuned** | **0.427** | **0.400** | **0.306** |

    - **Fine-tuned Chronos-2 is clearly better than LR** (-22% MAE), in every single year. Even without any training it's better than LR.
    - **Air temperature and sunshine are enough.** Rain, humidity, wind and flow don't make a significant difference.
    - **The water temperature upstream (Thun) helps in the first 24 hours**, with the biggest gain 4-6 hours ahead. It makes no difference over the whole 96 hours. A perfect forecast for Thun would more than halve the error, so that's where most of the remaining potential is.
    - **Context**: 2048h is best, but only matters a lot for zero-shot.
    - **Missing values** are masked instead of cut out. The model still works if the latest measurements are missing.
    - **7 days are possible**, but Meteotest forecasts only reach 4-5 days. With 4 days of weather, the MAE is 0.609 (LR with perfect weather for all 7 days: 0.665).
    - **Probabilistic forecasts work**, but the intervals are too narrow after fine-tuning (80% interval: 69% coverage). A single scaling factor fixes that.

    The fine-tuned model in the table is a single training. With other seeds, the MAE is between 0.426 and 0.444 (mean of 3: 0.436), so differences of up to about 0.02 between two trainings don't mean anything.

    **The big caveat**: everything here assumes perfect weather forecasts. That's the case for LR too, but it needs to be checked with real ones before this can replace LR. Also, nothing was evaluated on test yet.
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import logging

    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import torch

    from aare_train.evaluation.evaluation import evaluate_model, filter_months, get_run_metrics
    from aare_train.evaluation.probabilistic import get_calibration, get_crps, get_prob_metrics
    from aare_train.features.registry import FEATURES
    from aare_train.fetching.feature_set import FeatureSet
    from aare_train.fetching.training_sources import build_training_sources
    from aare_train.params import read_params
    from aare_train.paths import METRICS_FOLDER
    from aare_train.storage.model import load_model

    torch.set_float32_matmul_precision("medium")
    # prints the available devices for every single forecast
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    return (
        FEATURES,
        FeatureSet,
        METRICS_FOLDER,
        build_training_sources,
        evaluate_model,
        filter_months,
        get_calibration,
        get_crps,
        get_prob_metrics,
        get_run_metrics,
        go,
        load_model,
        pd,
        px,
        read_params,
        torch,
    )


@app.cell
def _(read_params):
    params = read_params()
    tz = params["general"]["timezone"]
    season = params["general"]["season_start"], params["general"]["season_end"]
    stride = params["validation"]["stride"]

    MIN_CONTEXT = 168  # same as in scripts/chronos2_zeroshot_covariates.py and the trainer
    return MIN_CONTEXT, params, season, stride, tz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    Everything is evaluated on the **validation** period (2019-02 to 2023-01, April - September), nothing on test. The heavy lifting is done by scripts, this notebook only reads the raw metrics they stored:

    ```bash
    # zero-shot
    uv run scripts/chronos2_zeroshot_covariates.py --store
    uv run scripts/chronos2_zeroshot_covariates.py --store --horizon 168 --context-lengths 512 2048 --covariates none tt tt-ss tt-ss-flow all
    uv run scripts/chronos2_zeroshot_covariates.py --store --horizon 168 --weather-horizon 96 --context-lengths 2048 --covariates tt tt-ss

    # fine-tuning, see the table below for the hparams
    uv run scripts/train.py chronos2 --version ft-lr3e-6 --targets temp_bern --future tt_bern ss_bern --hparams lr=0.000003
    uv run scripts/train.py chronos2 --version ft-7d-weather4d --targets temp_bern --future tt_bern ss_bern --hparams output_chunk_length=168 weather_horizon=96 lr=0.00001
    uv run scripts/eval.py CHRONOS2-ft-lr3e-6
    uv run scripts/eval.py CHRONOS2-ft-7d-weather4d --horizon 168 --suffix 168h

    # with the water temperature upstream, 3 seeds each
    uv run scripts/train.py chronos2 --version bern --locations bern --targets temp --future tt ss
    uv run scripts/train.py chronos2 --version bern-upstream --locations bern --targets temp --past temp_upstream --future tt ss
    uv run scripts/train.py chronos2 --version bern-upstream-s1 --locations bern --targets temp --past temp_upstream --future tt ss --hparams seed=1
    uv run scripts/train.py chronos2 --version bern-upstreamfc --locations bern --targets temp --future tt ss temp_upstream
    uv run scripts/eval.py CHRONOS2-bern-upstream
    ```

    - **Same forecasts for everyone**: missing values are masked instead of cut out, so all variants forecast at the same times. Comparisons only use forecasts that all of the compared models have.
    - **Perfect weather**: like for all our models, future covariates are measurements unless stated otherwise. It's too optimistic, but for LR as well.
    - **Point metrics** are those of the median forecast. **CRPS** is the probabilistic counterpart of the MAE (same unit, identical for point forecasts).
    """)


@app.cell
def _(METRICS_FOLDER, filter_months, pd, season):
    def load_raw(name: str) -> pd.DataFrame:
        """Raw metrics of all forecasts in the season."""
        raw = filter_months(pd.read_parquet(METRICS_FOLDER / "raw" / f"{name}.parquet"), season)
        return raw.assign(lead=(raw["time"] - raw["run_ts"]).dt.total_seconds() // 3600 + 1)

    return (load_raw,)


@app.cell
def _(get_prob_metrics, get_run_metrics, pd):
    def common_runs(raws: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Only keep the forecasts that all of them have."""
        runs = set.intersection(*(set(raw["run_ts"]) for raw in raws.values()))
        return {name: raw[raw["run_ts"].isin(runs)] for name, raw in raws.items()}

    def summarize(raws: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Same aggregation as in data/metrics/*.json (median over all forecasts) plus the probabilistic metrics."""
        rows = {
            name: {**get_run_metrics(raw)[["MAE", "RMSE", "MADPD"]].median(), **get_prob_metrics(raw)}
            for name, raw in common_runs(raws).items()
        }
        return pd.DataFrame(rows).T.rename(columns={"crps": "CRPS"}).rename_axis("model").round(3)

    return common_runs, summarize


@app.cell
def _(
    FEATURES,
    FeatureSet,
    MIN_CONTEXT,
    build_training_sources,
    evaluate_model,
    filter_months,
    load_model,
    params,
    pd,
    season,
    stride,
    tz,
):
    # LR as reference. can't deal with missing values, so align the starts of every slice to get the same forecasts.
    def _evaluate_lr():
        meta, model, scalers = load_model(name="LR", version="dev")
        kwargs = dict(sources=build_training_sources(), split_params=params["split"])
        features = FEATURES.get_many(meta["features"]["future"])
        targets, _, covs = FeatureSet(FEATURES["temp_bern"], future=features, **kwargs).get_val()
        full = FeatureSet(FEATURES["temp_bern"], keep_gaps=True, **kwargs).get_val()[0][0]

        context = -model.extreme_lags[0]
        first = full.time_index[MIN_CONTEXT]
        aligned_targets, aligned_covs = [], []
        for target, cov in zip(targets, covs, strict=True):
            offset = int((target.time_index[context] - first).total_seconds() // 3600)
            skip = -offset if offset < 0 else -offset % stride
            aligned_targets.append(target[skip:])
            aligned_covs.append(cov[skip:])

        raws = {}
        for horizon in (96, 168):
            _, _, raw = evaluate_model(
                model,
                aligned_targets,
                horizon,
                stride,
                future_cov=aligned_covs,
                data_transformers=scalers,
                tz=tz,
                month_filter=season,
                get_raw=True,
            )
            raw = filter_months(raw, season)
            raws[horizon] = raw.assign(lead=(raw["time"] - raw["run_ts"]).dt.total_seconds() // 3600 + 1)

        return raws

    lr = _evaluate_lr()
    return (lr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Zero-shot: covariates and context length

    - **Air temperature is by far the most important covariate.** Without any, the MAE is 0.83 at best, so far behind LR.
    - **Sunshine helps a bit on top**, everything else makes no real difference or is even worse. More covariates aren't automatically better in zero-shot.
    - **Context length matters a lot, but only with covariates**: the model has to learn how the water reacts to the weather from the context alone. 2048h (12 weeks) is clearly better than 512h (3 weeks). In an earlier run with slightly different forecasts, 8192h wasn't better than 2048h with covariates, but many times slower.
    - **Even a perfect flow forecast (`tt-flowfc`) doesn't help**, so there's no need to connect the BAFU forecasts for this model. Past flow (`tt-flow`) is neutral.
    - `wind_bern` was broken until now (degrees were used as radians). It's fixed here, but still doesn't help in zero-shot.
    """)


@app.cell
def _(METRICS_FOLDER, pd):
    zero_shot = pd.read_csv(METRICS_FOLDER / "CHRONOS2-covariates.csv")
    zero_shot = zero_shot.rename(columns={"mae": "MAE", "rmse": "RMSE", "madpd": "MADPD", "crps": "CRPS"})
    # pandas parses the name of the variant without covariates as NaN
    zero_shot["covariates"] = zero_shot["covariates"].fillna("none")
    return (zero_shot,)


@app.cell(hide_code=True)
def _(SEQUENTIAL, lr, mo, px, summarize, zero_shot):
    _lr_mae = summarize({"LR": lr[96]}).loc["LR", "MAE"]
    _order = zero_shot[zero_shot["context"] == 2048].sort_values("MAE")["covariates"]
    _mae = zero_shot.pivot(index="covariates", columns="context", values="MAE").loc[_order]
    _fig = px.imshow(
        _mae.rename(columns=lambda c: f"{c}h"),
        text_auto=".3f",
        color_continuous_scale=SEQUENTIAL,
        aspect="auto",
        labels={"x": "Context length", "y": "Covariates", "color": "MAE [°C]"},
        title=f"MAE by covariates and context length (LR: {_lr_mae:.3f})",
        height=480,
    )
    mo.vstack(
        [
            _fig,
            mo.ui.table(
                zero_shot.drop(columns=["mae_std", "rmse_std", "madpd_std"]).round(3), selection=None, page_size=30
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Missing values

    Chronos-2 masks missing values (NaN) in the target and all covariates, so gaps don't have to be cut out:

    - `FeatureSet(keep_gaps=True)` returns a single series with NaNs instead of many without. Covariates that start later than the target (flow) don't shorten it anymore.
    - darts supports NaNs in the inputs, but not in the labels for fine-tuning. `MaskedChronos2Model` ignores them in the loss.
    - Forecasts are still only evaluated if everything was measured in the forecasted period.

    This mostly matters for **training**, especially with flow, which is missing for almost half of the training period. In validation there are hardly any gaps, so the second table simulates outages instead: how much worse are the forecasts if the last hours of water temperature are missing? Even without the last 24h, the MAE is only 0.14 °C higher. LR can't forecast at all in that case.
    """)


@app.cell
def _(
    FEATURES,
    FeatureSet,
    build_training_sources,
    mo,
    params,
    pd,
):
    def _get_missing():
        names = ["temp_bern", "tt_bern", "ss_bern", "rr_bern", "rh_bern", "wind_bern", "flow_bern"]
        fs = FeatureSet(
            FEATURES["temp_bern"],
            future=FEATURES.get_many(names[1:]),
            sources=build_training_sources(),
            split_params=params["split"],
            keep_gaps=True,
        )
        window = 2048 + 96
        rows = []
        for split, (target, _, covs) in (("train", fs.get_train()), ("val", fs.get_val())):
            df = pd.concat([target[0].to_dataframe(), covs[0].to_dataframe()], axis=1)
            for label, cols in (
                ("temp, tt, ss", ["temp_bern", "tt_bern", "ss_bern"]),
                ("temp, tt, ss, flow", ["temp_bern", "tt_bern", "ss_bern", "flow_bern"]),
                ("all", list(df.columns)),
            ):
                complete = df[cols].notna().all(axis=1)
                rows.append(
                    {
                        "split": split,
                        "features": label,
                        "missing": f"{1 - complete.mean():.1%}",
                        "windows without gaps": int(complete.rolling(window).sum().eq(window).sum()),
                        "windows with masking": len(df) - window + 1,
                    }
                )
        return pd.DataFrame(rows)

    mo.ui.table(_get_missing(), selection=None, label="Training windows with 2048h context and 96h horizon")


@app.cell
def _(
    FEATURES,
    FeatureSet,
    MIN_CONTEXT,
    build_training_sources,
    evaluate_model,
    filter_months,
    mo,
    params,
    pd,
    season,
    stride,
    summarize,
    torch,
    tz,
):
    from dataclasses import replace

    from darts.models import Chronos2Model

    # simulated outages: how much worse is it if the most recent water temperatures are missing?
    @mo.persistent_cache
    def evaluate_outages(hours: tuple[int, ...]) -> pd.DataFrame:
        targets, _, covs = FeatureSet(
            FEATURES["temp_bern"],
            future=FEATURES.get_many(["tt_bern", "ss_bern"]),
            sources=build_training_sources(),
            split_params=params["split"],
            keep_gaps=True,
        ).get_val()

        raws = {}
        for n in hours:
            model = Chronos2Model(
                input_chunk_length=(MIN_CONTEXT, 2048),
                output_chunk_length=96,
                batch_size=64,
                enable_finetuning=False,
                pl_trainer_kwargs={"enable_progress_bar": False, "logger": False},
            )
            model.fit(targets, future_covariates=covs)

            def _mask(_, args, n=n):
                past = args[0].past_target.clone()
                past[:, past.shape[1] - n :] = torch.nan
                return replace(args[0], past_target=past), *args[1:]

            model.model.register_forward_pre_hook(_mask)
            _, _, raw = evaluate_model(
                model, targets, 96, stride, future_cov=covs, tz=tz, month_filter=season, get_raw=True
            )
            raws[f"{n}h"] = filter_months(raw, season)

        return summarize(raws)[["MAE", "RMSE", "MADPD"]].rename_axis("outage")

    outages = evaluate_outages((0, 6, 24, 72, 168))
    return (outages,)


@app.cell(hide_code=True)
def _(mo, outages):
    mo.ui.table(
        outages.reset_index(),
        selection=None,
        label="Zero-shot (tt, ss) without the last measurements of the water temperature",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fine-tuning

    Trained on 2004-02 to 2019-01 like LR, the best checkpoint is selected by validation loss (4 checks per epoch).

    - **Fine-tuning is a big improvement**, even with a single epoch and a tiny learning rate. It overfits within one epoch at 1e-5. 3e-6 looks a bit better, but the difference is about as large as the one between seeds.
    - **It's consistent**: better than LR in every year (second table). Resampling whole months, the 95% confidence interval of the difference in median MAE to LR is -0.16 to -0.09 °C.
    - **Context length matters much less after fine-tuning** (512h: 0.449 vs. 2048h: 0.446, same hparams), because the model now knows the Aare and doesn't need to figure it out from the context.
    - **Additional features (rain, humidity, wind, flow) are not significantly better** than just air temperature and sunshine.
    - Only training the output layer (`head`) is clearly worse than training everything.

    The checkpoint selection and the comparison of variants use the same validation data as the evaluation, so expect slightly worse results on test.
    """)


@app.cell
def _(load_raw, lr, summarize):
    finetuned = {
        "LR": lr[96],
        "zero-shot (tt, ss)": load_raw("CHRONOS2-tt-ss-2048"),
        "ft tt, ss (lr 1e-5)": load_raw("CHRONOS2-ft-tt-ss"),
        "ft tt, ss (lr 3e-6)": load_raw("CHRONOS2-ft-lr3e-6"),
        "ft tt, ss (lr 1e-5, 512h context)": load_raw("CHRONOS2-ft-ctx512"),
        "ft tt, ss (lr 1e-4, head only)": load_raw("CHRONOS2-ft-head"),
        "ft tt, ss, past flow (lr 1e-5)": load_raw("CHRONOS2-ft-flow"),
        "ft all features (lr 1e-5)": load_raw("CHRONOS2-ft-all"),
        "ft all features (lr 3e-6)": load_raw("CHRONOS2-ft-all-lr3e-6"),
    }
    finetuning_summary = summarize(finetuned)
    return finetuned, finetuning_summary


@app.cell(hide_code=True)
def _(finetuning_summary, mo):
    mo.ui.table(finetuning_summary.reset_index(), selection=None)


@app.cell
def _(finetuned, lr):
    # the variants to look at from now on, LR as reference
    models = {
        "LR": lr[96],
        "Zero-shot": finetuned["zero-shot (tt, ss)"],
        "Fine-tuned": finetuned["ft tt, ss (lr 3e-6)"],
    }
    return (models,)


@app.cell(hide_code=True)
def _(common_runs, get_run_metrics, mo, models, pd):
    _mae = pd.DataFrame({name: get_run_metrics(raw)["MAE"] for name, raw in common_runs(models).items()})
    _per_year = _mae.groupby(_mae.index.year.astype(str)).median().astype(float).round(3)
    _per_year.insert(0, "forecasts", _mae.groupby(_mae.index.year.astype(str)).size())
    mo.ui.table(_per_year.rename_axis("year").reset_index(), selection=None, label="Median MAE per year")


@app.cell
def _(common_runs, get_crps, pd):
    def by_lead_time(raws: dict[str, pd.DataFrame], hours: int) -> pd.DataFrame:
        """Mean errors per lead time, in blocks of the specified size."""
        rows = []
        for name, raw in common_runs(raws).items():
            errors = pd.DataFrame({"MAE": raw["err"].abs(), "CRPS": get_crps(raw)})
            block = ((raw["lead"] - 1) // hours + 1).astype(int) * hours
            rows.append(errors.groupby(block).mean().rename_axis("lead").reset_index().assign(model=name))

        return pd.concat(rows, ignore_index=True)

    return (by_lead_time,)


@app.cell(hide_code=True)
def _(COLORS, by_lead_time, mo, models, px):
    _df = by_lead_time(models, 3)
    _fig = px.line(
        _df.melt(["model", "lead"], ["MAE", "CRPS"], var_name="metric"),
        x="lead",
        y="value",
        color="model",
        facet_col="metric",
        color_discrete_map=COLORS,
        labels={"lead": "Lead time [h]", "value": "Mean error [°C]", "model": "Model"},
        title="Error by lead time (3h blocks)",
    )
    _fig.update_yaxes(rangemode="tozero")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("metric=")))
    mo.vstack([_fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Upstream: water temperature in Thun

    The Aare needs a few hours from Thun to Bern, so what's measured in Thun now arrives in Bern later. `temp_upstream` adds the measurements of the next location upstream (`UPSTREAM_LOCATIONS`) as a past covariate. Both variants were trained 3 times with different seeds.

    - **It helps in the first 24 hours**: the MAE of the first 12 hours is 8% lower (-0.025 °C, 95% confidence interval -0.035 to -0.014), with every seed. The biggest gain is 4-6 hours ahead, which fits the travel time.
    - **It doesn't help beyond that.** After 24 hours, the water arriving in Bern hasn't left the lake yet. Over all 96 hours, there is no difference (0.436 with and without), so it's only worth it if the first hours matter.
    - **It depends on the sensor in Thun.** From spring 2020 until the end of 2021 it was off by about 1 °C (too warm in summer, too cold in winter). In these two years there is no improvement, in 2019 and 2022 it's 16% in the first 12 hours.
    - Zero-shot it's the same: better in the first hours, no difference over all 96 (0.510 with 2048h context).
    - **Most of the remaining error comes from Thun.** As an upper bound, the last variant knows the *future* water temperature in Thun, i.e. a perfect upstream forecast. The MAE drops to 0.196, less than half. That's not possible in practice, but it shows what would improve the forecast for Bern the most: a better forecast of the water leaving Lake Thun, rather than more features for Bern. This is a single training, but the difference is far larger than the one between seeds.
    """)


@app.cell
def _(common_runs, load_raw):
    # 3 trainings with different seeds each, to not mistake random differences for an improvement
    UPSTREAM_VARIANTS = {
        "Without upstream": ["CHRONOS2-bern-bern", "CHRONOS2-bern-s1-bern", "CHRONOS2-bern-s2-bern"],
        "With upstream": [
            "CHRONOS2-bern-upstream-bern",
            "CHRONOS2-bern-upstream-s1-bern",
            "CHRONOS2-bern-upstream-s2-bern",
        ],
        "With perfect upstream forecast": ["CHRONOS2-bern-upstreamfc-bern"],
    }
    upstream_raws = common_runs({name: load_raw(name) for names in UPSTREAM_VARIANTS.values() for name in names})
    return UPSTREAM_VARIANTS, upstream_raws


@app.cell
def _(UPSTREAM_VARIANTS, get_run_metrics, pd):
    def mean_over_seeds(variants: dict[str, list[str]], func) -> pd.DataFrame:
        """Apply a function to the raw metrics of every training and take the mean per variant."""
        return pd.DataFrame({name: sum(func(run) for run in runs) / len(runs) for name, runs in variants.items()})

    def compare_first_hours(raws: dict[str, pd.DataFrame], hours: int) -> pd.DataFrame:
        """Mean MAE of the first hours of all forecasts per year."""

        def _per_year(run: str) -> pd.Series:
            mae = get_run_metrics(raws[run][raws[run]["lead"] <= hours])["MAE"].astype(float)
            return pd.concat([mae.groupby(mae.index.year.astype(str)).mean(), pd.Series({"all": mae.mean()})])

        return mean_over_seeds(UPSTREAM_VARIANTS, _per_year)

    return compare_first_hours, mean_over_seeds


@app.cell(hide_code=True)
def _(UPSTREAM_VARIANTS, get_prob_metrics, get_run_metrics, mean_over_seeds, mo, pd, upstream_raws):
    def _metrics(run: str) -> pd.Series:
        raw = upstream_raws[run]
        crps = get_prob_metrics(raw)["crps"]
        return pd.concat(
            [get_run_metrics(raw)[["MAE", "RMSE", "MADPD"]].median().astype(float), pd.Series({"CRPS": crps})]
        )

    _table = mean_over_seeds(UPSTREAM_VARIANTS, _metrics).T.round(3)
    _table.insert(0, "trainings", [len(runs) for runs in UPSTREAM_VARIANTS.values()])
    mo.ui.table(_table.rename_axis("model").reset_index(), selection=None, label="All 96 hours")


@app.cell(hide_code=True)
def _(compare_first_hours, mo, upstream_raws):
    _table = compare_first_hours(upstream_raws, 12)
    _change = _table["With upstream"] / _table["Without upstream"] - 1
    _table = _table.round(3)
    _table.insert(2, "Change with upstream", _change.map("{:+.0%}".format))
    mo.ui.table(_table.rename_axis("year").reset_index(), selection=None, label="Mean MAE of the first 12 hours")


@app.cell(hide_code=True)
def _(COLORS, UPSTREAM_VARIANTS, by_lead_time, mo, px, upstream_raws):
    _df = by_lead_time(upstream_raws, 3)
    _df["model"] = _df["model"].map({run: name for name, runs in UPSTREAM_VARIANTS.items() for run in runs})
    _df = _df.groupby(["model", "lead"], sort=False)["MAE"].mean().reset_index()
    _fig = px.line(
        _df,
        x="lead",
        y="MAE",
        color="model",
        color_discrete_map=COLORS,
        labels={"lead": "Lead time [h]", "MAE": "Mean absolute error [°C]", "model": "Model"},
        title="Error by lead time (3h blocks), mean over all trainings",
    )
    _fig.update_yaxes(rangemode="tozero")
    mo.vstack([_fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Probabilistic forecasts

    - The **CRPS** improves with fine-tuning as well, so the forecasts are better overall and not just the median.
    - **The zero-shot intervals fit well**: about 80% of the measurements are in the 80% interval. The forecasts are a bit too cold though, 57% of the measurements are above the median. Fine-tuning fixes that.
    - **Fine-tuning makes it overconfident**: the intervals get a lot narrower, but only about 69% of the measurements are in the 80% interval.
    - **It's easy to fix**: scaling all quantiles around the median with a single factor is enough. The factor is determined on 2019-2020 and evaluated on 2021-2022 below. The median doesn't change.
    - All of this assumes perfect weather. With real weather forecasts the intervals need to be wider, so the factor would have to be determined on archived Meteotest forecasts.
    """)


@app.cell(hide_code=True)
def _(COLORS, get_calibration, go, models, pd):
    _fig = go.Figure()
    _fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(color="#c2c2c2", dash="dash", width=1))
    for _name in ("Zero-shot", "Fine-tuned"):
        _calibration: pd.Series = get_calibration(models[_name])
        _fig.add_scatter(
            x=_calibration.index,
            y=_calibration,
            name=_name,
            mode="lines+markers",
            line=dict(color=COLORS[_name], width=2),
            marker=dict(size=8),
        )
    _fig.update_layout(
        title="Calibration: share of measurements below the predicted quantile",
        xaxis=dict(title="Predicted quantile", range=[0, 1]),
        yaxis=dict(title="Share of measurements", range=[0, 1]),
        width=600,
        height=560,
    )
    _fig


@app.cell(hide_code=True)
def _(COLORS, mo, models, pd, px):
    _rows = []
    for _name in ("Zero-shot", "Fine-tuned"):
        _raw = models[_name]
        _df = pd.DataFrame(
            {
                "model": _name,
                "day": ((_raw["lead"] - 1) // 24 + 1).astype(int),
                "Coverage of the 80% interval": _raw["actual"].between(_raw["q0.1"], _raw["q0.9"]),
                "Width of the 80% interval [°C]": _raw["q0.9"] - _raw["q0.1"],
            }
        )
        _rows.append(_df.groupby(["model", "day"]).mean().reset_index())
    _coverage = pd.concat(_rows).melt(["model", "day"], var_name="metric")
    _fig = px.line(
        _coverage,
        x="day",
        y="value",
        color="model",
        facet_col="metric",
        markers=True,
        color_discrete_map=COLORS,
        labels={"day": "Forecast day", "value": "", "model": "Model"},
        title="80% interval by forecast day",
        facet_col_spacing=0.08,
    )
    _fig.update_yaxes(matches=None, showticklabels=True, rangemode="tozero")
    _fig.update_xaxes(dtick=1)
    _fig.add_hline(y=0.8, line=dict(color="#c2c2c2", dash="dash", width=1), row=1, col=1)
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("metric=")))
    mo.vstack([_fig])


@app.cell
def _(get_prob_metrics, get_run_metrics, mo, models, pd):
    def _scale(raw: pd.DataFrame, factor: float) -> pd.DataFrame:
        quantiles = [c for c in raw.columns if c.startswith("q0.")]
        scaled = raw[quantiles].sub(raw["pred"], axis=0).mul(factor).add(raw["pred"], axis=0)
        return raw.assign(**{q: scaled[q] for q in quantiles})

    def _coverage(raw: pd.DataFrame) -> float:
        return raw["actual"].between(raw["q0.1"], raw["q0.9"]).mean()

    def _recalibrate():
        raw = models["Fine-tuned"]
        is_first_half = raw["run_ts"].dt.year <= 2020
        first, second = raw[is_first_half], raw[~is_first_half]
        factor = min((f / 100 for f in range(80, 250)), key=lambda f: abs(_coverage(_scale(first, f)) - 0.8))
        rows = {
            name: {"MAE": get_run_metrics(df)["MAE"].median(), **get_prob_metrics(df)}
            for name, df in (("original", second), (f"scaled by {factor:.2f}", _scale(second, factor)))
        }
        return pd.DataFrame(rows).T.round(3).rename_axis("quantiles").reset_index()

    mo.ui.table(_recalibrate(), selection=None, label="Recalibration of the fine-tuned model, evaluated on 2021-2022")


@app.cell(hide_code=True)
def _(common_runs, get_run_metrics, mo, models):
    # typical, bad and the worst forecasts of the fine-tuned model
    _common = common_runs(models)
    _mae = get_run_metrics(_common["Fine-tuned"])["MAE"].sort_values()
    _options = {
        f"{label} ({_mae.index[int(q * (len(_mae) - 1))]:%Y-%m-%d %H:%M})": _mae.index[int(q * (len(_mae) - 1))]
        for label, q in (("best", 0), ("median", 0.5), ("90th percentile", 0.9), ("worst", 1))
    }
    run_select = mo.ui.dropdown(_options, value=list(_options)[1], label="Forecast (by MAE of the fine-tuned model)")
    run_select
    return (run_select,)


@app.cell(hide_code=True)
def _(COLORS, go, models, run_select):
    def _plot(run_ts):
        fig = go.Figure()
        fc = models["Fine-tuned"].query("run_ts == @run_ts")
        for low, high, alpha in ((0.05, 0.95, 0.15), (0.25, 0.75, 0.3)):
            fig.add_scatter(
                x=[*fc["time"], *fc["time"][::-1]],
                y=[*fc[f"q{high}"], *fc[f"q{low}"][::-1]],
                fill="toself",
                fillcolor=f"rgba(0, 184, 148, {alpha})",
                line=dict(width=0),
                hoverinfo="skip",
                name=f"{high - low:.0%} interval",
            )
        fig.add_scatter(
            x=fc["time"], y=fc["pred"], name="Fine-tuned (median)", line=dict(color=COLORS["Fine-tuned"], width=2)
        )
        for name in ("Zero-shot", "LR"):
            other = models[name].query("run_ts == @run_ts")
            fig.add_scatter(x=other["time"], y=other["pred"], name=name, line=dict(color=COLORS[name], width=2))
        fig.add_scatter(x=fc["time"], y=fc["actual"], name="Measured", line=dict(color="#191919", width=2, dash="dot"))
        fig.update_layout(
            title=f"Forecast from {run_ts:%Y-%m-%d %H:%M}",
            yaxis_title="Water temperature [°C]",
            hovermode="x unified",
        )
        return fig

    _plot(run_select.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 day horizon

    **The covariates only allow it partially**: Meteotest forecasts reach 4-5 days ahead (96h - 120h, depending on when they were fetched), so the last days have to be forecasted without knowing the weather. Chronos-2 can do that by masking the unknown part, LR can't.

    - *Perfect weather*: measurements for all 7 days as if the weather forecast reached that far. Not possible in production with Meteotest.
    - *4 days of weather*: everything after 96h is masked. The fine-tuned model was also trained like that (`weather_horizon=96`).

    With only 4 days of weather, the fine-tuned model is better over the 7 days than LR with perfect weather for all of them. The error does increase quickly from day 5 on though, so a weather forecast that reaches further would be the most effective improvement. Forecasting 7 days instead of 4 hardly makes the first 4 days any worse (0.455 vs. 0.446, same learning rate).
    """)


@app.cell
def _(load_raw, lr, summarize):
    week = {
        "LR (perfect weather)": lr[168],
        "Zero-shot (perfect weather)": load_raw("CHRONOS2-tt-ss-2048-168h"),
        "Zero-shot (4 days of weather)": load_raw("CHRONOS2-tt-ss-2048-168h-weather96h"),
        "Zero-shot (no weather)": load_raw("CHRONOS2-none-2048-168h"),
        "Fine-tuned (perfect weather)": load_raw("CHRONOS2-ft-7d-168h"),
        "Fine-tuned (4 days of weather)": load_raw("CHRONOS2-ft-7d-weather4d-168h"),
    }
    week_summary = summarize(week)
    return week, week_summary


@app.cell(hide_code=True)
def _(COLORS, by_lead_time, mo, px, week, week_summary):
    _df = by_lead_time(week, 24)
    _df["day"] = _df["lead"] // 24
    _fig = px.line(
        _df,
        x="day",
        y="MAE",
        color="model",
        markers=True,
        color_discrete_map=COLORS,
        labels={"day": "Forecast day", "MAE": "Mean absolute error [°C]", "model": "Model"},
        title="Error by forecast day",
    )
    _fig.update_yaxes(rangemode="tozero")
    mo.vstack([_fig, mo.ui.table(week_summary.reset_index(), selection=None)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How it fits into the project

    **Recommendation**: fine-tuned with air temperature, sunshine and the water temperature upstream, 2048h context, lr 3e-6. Upstream only improves the first day, but those are the hours people care about most, and if Thun is missing it can be masked. It's a normal trainer (`Chronos2Trainer`), so everything works like for LR: `scripts/train.py chronos2`, MLflow, the stored model and `scripts/eval.py`.

    **Before it can go to production**

    1. **Evaluate with real weather forecasts.** Everything here uses measured weather. A better model may well depend more on it, so the advantage over LR could be smaller. This is the most important open question.
    2. **Evaluate on test**, once we've decided on a variant. Not done yet on purpose.
    3. **Inference service**: `predict` in `oraku-forecast` raises for probabilistic forecasts, it needs to request the quantiles (or just the median) instead of samples. `compile_data` has to fetch 2048h of data and keep the gaps.
    4. **Recalibrate** if the intervals should be shown, and extend the forecast table with quantiles (see `agnostic-forecast-table`).

    **Costs**: the model is 480 MB (LR: a few KB) and needs torch. Training takes about 5 minutes on an RTX 3080 Ti and needs around 7 GB of GPU memory. Inference for a single forecast works on CPU.

    **Ideas**: train on real weather forecasts once the archive is long enough (`tt_bern_fc`). Training on multiple locations at once is in notebook 34.
    """)


@app.cell(hide_code=True)
def _():
    COLORS = {
        "LR": "#257de0",
        "Zero-shot": "#f47230",
        "Fine-tuned": "#00b894",
        "LR (perfect weather)": "#257de0",
        "Zero-shot (perfect weather)": "#f47230",
        "Zero-shot (4 days of weather)": "#f2a600",
        "Zero-shot (no weather)": "#6a4ce2",
        "Fine-tuned (perfect weather)": "#00b894",
        "Fine-tuned (4 days of weather)": "#ee7fac",
        "Without upstream": "#00b894",
        "With upstream": "#6a4ce2",
        "With perfect upstream forecast": "#f2a600",
    }
    # light = good (low error)
    SEQUENTIAL = ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96"]
    return COLORS, SEQUENTIAL


if __name__ == "__main__":
    app.run()
