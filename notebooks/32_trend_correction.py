import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Trend correction")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Trend correction

    Summary of the ideas and experiments around [issue #17](https://github.com/Joelius300/aare-forecast/issues/17).

    **Problem:** the UI shows a new measurement every 10min (~8min delayed), but the forecast only learns about new water temperatures once per hour. If the trend changes within the hour, the forecast visibly doesn't fit the measurements anymore.

    **Idea:** every 10min, compare the latest measurement with the hourly forecast and shift the next few hours accordingly. No retraining, no 10min model, and the API can keep returning hourly points.

    $$
    \text{corrected}(h) = \text{forecast}(h) + \text{gap} \cdot (1 + a h) \cdot e^{-h/b}
    $$

    - `gap`: latest measurement - hourly forecast at that time (linearly interpolated)
    - `h`: hours since that measurement
    - `a`: how much the gap keeps growing, `b`: how fast the correction fades out (in hours)

    At `h = 0` the correction is exactly the gap, so the line continues from the latest measurement. The daily cycle is already part of the hourly forecast, the correction is only added on top.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    1. **Two parameters are enough.** A free regression per lead time and an additional term for the trend of the last 30min were not noticeably better (the latter is not reproduced here).
    2. **The gap grows before it fades**, because it usually means that the trend is off, not just the level. So fading from the start, as suggested in the issue, corrects too little. (Also, `a_next = a_prev^0.5` with 0.75 gets *larger*: 0.87, 0.93, ...)
    3. **No minimum gap.** Only correcting gaps > 0.25 °C loses nearly all of the benefit, because gaps that large are very rare.
    4. **Penalize harm when fitting.** Without it, a considerable share of the forecasts gets worse after 3-4h. Proposed: **λ = 2**, which makes it a correction for the next 3-4h.
    5. **It can't be made harmless**, only smaller: when the correction hurts after 4h, the gap mostly pointed in the wrong direction. That takes more information (e.g. Thun), not another weighting.
    6. **Always correct the original forecast**, never an already corrected one. Store corrections separately, so the model output can be reconstructed.

    Unless noted otherwise, everything below is computed on **live forecasts of nowcasting_temp-1.3** for Bern (summer 2026), including the actual Meteotest errors and ingestion delays.
    """).callout("info")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import psycopg_pool
    from scipy.optimize import minimize

    from aare.constants import TIME
    from aare_influx.remote_existenz_store import RemoteExistenzStore
    from aare_timescale.postgres import copy_to_df

    return (
        RemoteExistenzStore,
        TIME,
        copy_to_df,
        minimize,
        np,
        pd,
        psycopg_pool,
        px,
    )


@app.cell
def _(np, pd):
    tz = "Europe/Zurich"
    # 1.3 was deployed on 2026-05-17. fixed end to keep the results reproducible.
    start, end = pd.Timestamp("2026-05-18T12:00Z"), pd.Timestamp("2026-09-30T00:00Z")

    FREQ = pd.Timedelta("10min")
    HOUR = pd.Timedelta("1h") // FREQ  # steps per hour
    # ~8min ingestion delay plus some time to run the correction
    DELAY = pd.Timedelta("10min")

    leads = np.array([0.5, 1, 2, 3, 4, 6, 8, 12])  # hours after the latest measurement
    fit_leads = np.isin(leads, [1, 2, 3, 4, 6, 8, 12])
    return DELAY, FREQ, HOUR, end, fit_leads, leads, start, tz


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    Needs the forecasts of the prod database locally (`scripts/pull_db.py`). Measurements come directly from influx, because the mirror only has 1h values.
    """)


@app.cell
async def _(copy_to_df, end, pd, psycopg_pool, start):
    async with (
        psycopg_pool.AsyncConnectionPool(
            "host=127.0.0.1 dbname=aare_oraku user=postgres password=password", open=False
        ) as _pool,
        _pool.connection() as _conn,
    ):
        forecasts = await copy_to_df(
            _conn,
            """SELECT f.run_ts, m.finished_at, f.time, f.temp
            FROM forecast_temp f JOIN forecast_meta m ON f.run_ts = m.run_ts
            WHERE f.location = 'BERN' AND m.status = 'success'
              AND m.model_name = 'nowcasting_temp' AND m.model_version = '1.3'
              AND f.run_ts BETWEEN %(start)s AND %(end)s
              AND f.time <= f.run_ts + interval '16 hours'
            ORDER BY f.run_ts, f.time""",
            dict(start=start - pd.Timedelta("2h"), end=end),
        )

    for _col in ("run_ts", "finished_at", "time"):
        forecasts[_col] = pd.to_datetime(forecasts[_col], utc=True, format="ISO8601")
    return (forecasts,)


@app.cell
def _(FREQ, RemoteExistenzStore, TIME, end, pd, start):
    def _query(location: str) -> pd.Series:
        _period = (start - pd.Timedelta("1D"), end + pd.Timedelta("1D"))
        _df = RemoteExistenzStore().query(_period, f"hydro/temperature:raw_?@{location}")
        return _df.set_index(TIME).iloc[:, 0].resample(FREQ).first()

    measured = _query("bern")
    # only used as truth, a missing latest measurement is not interpolated
    truth = measured.interpolate(limit=3, limit_area="inside")
    thun = _query("thun").interpolate(limit=3, limit_area="inside").reindex(measured.index)
    return measured, thun, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Replay

    For every 10min measurement: take the latest run that was finished when the measurement became available, calculate the gap, and compare the forecast to what happened afterwards.

    Measurements at which the current run started are left out, because their gap is 0 by definition.
    """)


@app.cell
def _(
    DELAY,
    FREQ,
    HOUR,
    end,
    forecasts,
    leads,
    measured,
    np,
    pd,
    start,
    thun,
    truth,
    tz,
):
    # one row per run, one column per forecasted hour
    _by_run = forecasts.groupby("run_ts")
    _first = _by_run["time"].transform("first")
    _hours = forecasts.assign(hour=((forecasts["time"] - _first) / pd.Timedelta("1h")).round().astype(int)).pivot(
        index="run_ts", columns="hour", values="temp"
    )
    # the last known measurement of the run is one step before its first forecast
    _base = _by_run["time"].first() - pd.Timedelta("1h")
    _values = np.column_stack([truth.reindex(_base).to_numpy(), _hours.to_numpy()])

    _times = truth.loc[start:end].index
    _runs = pd.DataFrame({"finished_at": _by_run["finished_at"].first(), "base": _base}).reset_index()
    _runs["row"] = np.arange(len(_runs))
    _cases = pd.merge_asof(
        pd.DataFrame({"time": _times, "available": _times + DELAY}),
        _runs.sort_values("finished_at"),
        left_on="available",
        right_on="finished_at",
    ).dropna()
    # ignore outages
    _cases = _cases[_cases["available"] - _cases["run_ts"] < pd.Timedelta("75min")]
    _cases["offset"] = ((_cases["time"] - _cases["base"]) / FREQ).round().astype(int)
    _cases = _cases[_cases["offset"].between(1, HOUR)]

    def _forecast_at(lead: float):
        """Linear interpolation between the hourly points, like the line in the UI."""
        _steps = _cases["offset"].to_numpy() + round(lead * HOUR)
        _row, _hour, _weight = _cases["row"].to_numpy(int), _steps // HOUR, (_steps % HOUR) / HOUR
        return _values[_row, _hour] * (1 - _weight) + _values[_row, _hour + 1] * _weight

    def _at(series: pd.Series):
        return series.reindex(_cases["time"]).to_numpy()

    _gap = _at(measured) - _forecast_at(0)
    _pred = np.column_stack([_forecast_at(lead) for lead in leads])
    _actual = np.column_stack([_at(truth.shift(-round(lead * HOUR))) for lead in leads])
    _upstream = np.column_stack(
        [_at(thun) - _at(truth), *(_at(thun.diff(round(lag * HOUR))) for lag in (0.5, 1.5, 3, 5))]
    )

    _ok = np.isfinite(np.column_stack([_gap, _pred, _actual, _upstream])).all(axis=1)
    gap, pred, actual, upstream = _gap[_ok], _pred[_ok], _actual[_ok], _upstream[_ok]
    now = _at(measured)[_ok]
    local_time = pd.DatetimeIndex(_cases["time"][_ok]).tz_convert(tz)
    residual = actual - pred  # what an ideal correction would add
    return actual, gap, local_time, now, pred, residual, upstream


@app.cell(hide_code=True)
def _(gap, local_time, mo, np):
    mo.md(
        f"""
    **{len(gap)}** cases from {local_time.min():%Y-%m-%d} to {local_time.max():%Y-%m-%d}.
    The absolute gap is **{np.abs(gap).mean():.3f} °C** on average, {np.quantile(np.abs(gap), 0.95):.3f} °C at the 95% quantile and {np.abs(gap).max():.2f} °C at most.
    Only **{(np.abs(gap) > 0.25).mean():.1%}** are above 0.25 °C.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What happens to the gap?

    The multiple of the current gap that would have been the best correction (least squares through the origin). 1 means the gap stays the same.
    """)


@app.cell(hide_code=True)
def _(gap, leads, local_time, pd, px, residual):
    phases = {"morning 08-13": (8, 13), "peak 13-18": (13, 18), "evening 18-24": (18, 24), "night 00-08": (0, 8)}
    phase = pd.cut(local_time.hour, [0, 8, 13, 18, 24], right=False, labels=[list(phases)[i] for i in (3, 0, 1, 2)])

    def _best_multiple(mask):
        return gap[mask] @ residual[mask] / (gap[mask] @ gap[mask])

    _multiples = pd.DataFrame(
        {"all": _best_multiple(slice(None)), **{name: _best_multiple(phase == name) for name in phases}},
        index=pd.Index(leads, name="lead"),
    )
    _fig = px.line(
        _multiples.reset_index().melt("lead", var_name="time of day", value_name="multiple"),
        x="lead",
        y="multiple",
        color="time of day",
        markers=True,
        labels={"lead": "Lead time [h]", "multiple": "Best multiple of the gap"},
        title="The gap grows for a few hours, especially in the morning",
    )
    _fig.add_hline(y=1, line_dash="dot")
    _fig
    return phase, phases


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fitting

    Two parameters don't need optuna, a simple optimizer takes seconds. The loss is the MAE plus a penalty if the correction makes the forecast worse than it was:

    $$
    \text{loss} = |\text{error after}| + \lambda \cdot \max(|\text{error after}| - |\text{error before}|, 0)
    $$

    Neighbouring 10min points are nearly identical, so a random split would be too optimistic. Instead, every month is corrected with parameters fitted on all the *other* months (leave-one-out cross-validation). "Worse" and "better" mean by more than 0.05 °C.
    """)


@app.cell
def _(fit_leads, gap, leads, local_time, minimize, np, residual):
    def curve(a: float, b: float, hours=leads):
        """Multiple of the gap to add after a number of hours."""
        return (1 + a * hours) * np.exp(-hours / b)

    def fit(mask, harm_penalty: float) -> tuple[float, float]:
        # every third point is enough
        _gap, _residual = gap[mask][::3], residual[mask][::3][:, fit_leads]
        _before = np.abs(_residual)

        def _loss(params):
            _a, _b = params
            if not (-1 <= _a <= 20 and 0.3 <= _b <= 24):
                return 1e3

            _after = np.abs(_residual - np.outer(_gap, curve(_a, _b)[fit_leads]))
            return (_after + harm_penalty * np.maximum(_after - _before, 0)).mean()

        # multiple starting points because of local minima
        _results = [minimize(_loss, x0, method="Nelder-Mead") for x0 in ((2.6, 2.9), (1, 2), (4, 1.2), (2, 5))]
        return tuple(min(_results, key=lambda r: r.fun).x)

    def cross_validate(harm_penalty: float):
        """Corrections for every case, using parameters that were fitted without the month of that case."""
        _correction = np.zeros_like(residual)
        for month in np.unique(local_time.month):
            _test = local_time.month == month
            _correction[_test] = np.outer(gap[_test], curve(*fit(~_test, harm_penalty)))

        return _correction

    return cross_validate, curve, fit


@app.cell
def _(cross_validate, fit):
    HARM_PENALTY = 2.0  # proposed
    corrections = {penalty: cross_validate(penalty) for penalty in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)}
    # final parameters use all the data
    final_params = {penalty: fit(slice(None), penalty) for penalty in corrections}
    correction = corrections[HARM_PENALTY]
    return HARM_PENALTY, correction, corrections, final_params


@app.cell(hide_code=True)
def _(corrections, final_params, leads, mo, np, pd, residual):
    def _row(name: str, correction, params=None):
        _before, _after = np.abs(residual), np.abs(residual - correction)
        _a, _b = (f"{x:.2f}" for x in params) if params else ("", "")
        _row = {"λ": name, "a": _a, "b": _b}
        for lead in (1, 2, 4, 8):
            _i = list(leads).index(lead)
            _change = _after[:, _i] - _before[:, _i]
            _row |= {
                f"MAE {lead}h": f"{_after[:, _i].mean():.3f}",
                f"worse {lead}h": f"{(_change > 0.05).mean():.0%}",
                f"better {lead}h": f"{(_change < -0.05).mean():.0%}",
            }
        return _row

    mo.ui.table(
        pd.DataFrame(
            [
                _row("no correction", 0),
                *(_row(f"{k:g}", c, final_params[k]) for k, c in corrections.items()),
            ]
        ),
        selection=None,
        label="MAE in °C. a and b are fitted on all the data, the metrics are cross-validated.",
    )


@app.cell(hide_code=True)
def _(curve, final_params, np, pd, px):
    _hours = np.linspace(0, 12, 121)
    _fig = px.line(
        pd.DataFrame({f"{k:g}": curve(*p, _hours) for k, p in final_params.items()}, index=_hours)
        .rename_axis("lead")
        .reset_index()
        .melt("lead", var_name="λ", value_name="multiple"),
        x="lead",
        y="multiple",
        color="λ",
        labels={"lead": "Lead time [h]", "multiple": "Multiple of the gap"},
        title="Shape of the correction",
    )
    _fig.update_layout(hovermode="x unified")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The choice of λ is a tradeoff, not an optimum. The first hour is practically the same for all of them. λ = 2 rarely makes the forecast worse after 4h, but gives up a good part of the improvement there, mostly for large gaps where a strong correction would pay off. λ = 1.5 is the middle ground, anything above 2 doesn't do much after 2h.
    """)


@app.cell(hide_code=True)
def _(HARM_PENALTY, mo):
    mo.md(f"""
    ## Checks for λ = {HARM_PENALTY:g}

    ### By time of day

    Fitting separate parameters by time of day mainly helped in the morning (not reproduced here), so it's not worth it for a start. Below is just a showcase of the difference in correction by time of day.
    """)


@app.cell(hide_code=True)
def _(correction, leads, np, pd, phase, phases, px, residual):
    _df = pd.concat(
        [
            pd.DataFrame(
                {"lead": leads, "MAE": np.abs(r[phase == name]).mean(axis=0), "forecast": label, "phase": name}
            )
            for name in phases
            for label, r in (("original", residual), ("corrected", residual - correction))
        ]
    )
    _fig = px.line(
        _df,
        x="lead",
        y="MAE",
        color="forecast",
        facet_col="phase",
        markers=True,
        labels={"lead": "Lead time [h]", "MAE": "MAE [°C]"},
        title="Error by time of the latest measurement",
    )
    _fig.update_yaxes(rangemode="tozero")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("phase=")))
    _fig


@app.cell(hide_code=True)
def _(actual, correction, gap, leads, local_time, mo, now, pd, pred):
    _evening = (local_time.hour >= 18) & (gap > 0.05)

    def _row(lead: int):
        _i = list(leads).index(lead)
        _original, _actual = (x[_evening, _i] - now[_evening] for x in (pred, actual))
        _corrected = _original + correction[_evening, _i]
        _rises = _corrected > 0.1
        return {
            "lead": f"{lead}h",
            "original": f"{_original.mean():+.2f}",
            "corrected": f"{_corrected.mean():+.2f}",
            "actual": f"{_actual.mean():+.2f}",
            "corrected rises > 0.1 °C": int(_rises.sum()),
            "... and it really rose": int((_actual[_rises] > 0).sum()),
        }

    mo.vstack(
        [
            mo.md(
                """
    ### False rises in the evening

    If the forecast is too low while the water is cooling, the correction could turn the line upwards. Average change in °C since the latest measurement, for evenings (from 18:00) where the forecast was more than 0.05 °C too low:
    """
            ),
            mo.ui.table(
                pd.DataFrame([_row(lead) for lead in (1, 2, 3)]), selection=None, label=f"{_evening.sum()} cases"
            ),
        ]
    )


@app.cell(hide_code=True)
def _(correction, corrections, gap, leads, mo, np, pd, residual):
    def _mae(correction):
        return np.abs(residual - correction).mean(axis=0)

    # share of harmful corrections where the gap pointed in the wrong direction
    _i = list(leads).index(4)
    _c = corrections[0.0][:, _i]
    _r = residual[:, _i]
    _harmful = np.abs(_r - _c) > np.abs(_r) + 0.05
    _wrong_way = (np.sign(_r[_harmful]) != np.sign(_c[_harmful])).mean()

    _table = pd.DataFrame(
        {
            "original": _mae(0),
            **{f"only if gap > {t} °C": _mae(np.where(np.abs(gap)[:, None] > t, correction, 0)) for t in (0.25, 0.1)},
            "always": _mae(correction),
        },
        index=[f"{lead:g}h" for lead in leads],
    ).T.map("{:.3f}".format)

    mo.vstack(
        [
            mo.md("### Minimum gap\n\nMAE in °C if only gaps above a threshold are corrected:"),
            mo.ui.table(_table.reset_index(names=""), selection=None),
            mo.md(
                f"""
    ### Why does it hurt sometimes?

    Without a penalty (λ = 0), the gap pointed in the wrong direction in **{_wrong_way:.0%}** of the cases that got worse after 4h, e.g. the forecast is too low now but too high later. The fit can't recognize those cases, it can only make all corrections smaller.
    """
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What else could help

    Two things that don't belong into the correction, but showed up on the way.
    """)


@app.cell(hide_code=True)
def _(gap, leads, local_time, mo, np, pd, residual, upstream):
    def _regression_mae(x):
        """MAE after a separate linear regression per lead time (also leaving one month out)."""
        _out = np.zeros_like(residual)
        for month in np.unique(local_time.month):
            _test = local_time.month == month
            _out[_test] = x[_test] @ np.linalg.lstsq(x[~_test], residual[~_test], rcond=None)[0]
        return np.abs(residual - _out).mean(axis=0)

    _table = pd.DataFrame(
        {
            "MAE original": np.abs(residual).mean(axis=0),
            "MAE regression on gap": _regression_mae(gap[:, None]),
            "MAE regression on gap + Thun": _regression_mae(np.column_stack([gap, upstream])),
            "bias of original (actual - forecast)": residual.mean(axis=0),
        },
        index=[f"{lead:g}h" for lead in leads],
    ).T.map("{:.3f}".format)

    mo.vstack(
        [
            mo.ui.table(_table.reset_index(names=""), selection=None),
            mo.md(
                """
    - **Water temperature in Thun** reaches Bern after roughly 3.5h and is much more useful after a few hours than a stronger correction. In a test on simulated forecasts, it worked better as input of the hourly model than as part of the correction.
    - **The model is biased:** it's too cold on average, increasingly so with the lead time. The reason is unknown and should be looked at separately.
    """
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why not a 10min model?

    Before using the live forecasts, both approaches were compared for Bern on simulated forecasts: simple linear models with *measured* air temperature, trained on the summers 2022-2024, tested on 2025-2026. MAE in °C (not reproduced in this notebook, just vibed along the way):

    | | 30min | 1h | 2h | 4h | 8h |
    |:---|---:|---:|---:|---:|---:|
    | hourly model | 0.065 | 0.100 | 0.167 | 0.271 | 0.382 |
    | hourly model + correction (not penalized) | 0.025 | 0.055 | 0.123 | 0.240 | 0.368 |
    | 10min model | 0.021 | 0.050 | 0.117 | 0.236 | 0.367 |
    | hourly model with Thun + correction | 0.023 | 0.047 | 0.091 | 0.146 | 0.279 |
    | 10min model with Thun | 0.019 | 0.043 | 0.087 | 0.143 | 0.260 |

    The correction gets most of the improvement of a 10min model for a fraction of the work (see notebook 31 for what 10min support would need). A real nowcasting model is still an option, but it has to beat the corrected forecast, not just the hourly one.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Limitations

    - One location, one summer, one model. `a` and `b` must be fitted again for every location and whenever the hourly model changes.
    - λ was chosen by looking at these same results, so the numbers for it are slightly optimistic. No test set.
    - Hardly any extreme cases like the one in the issue (gap > 0.25 °C), so it's hard to say how well those are handled. These happened before the model was retrained and came mostly from the misalignment of the target variable (forecasted hourly mean).
    - Only fitted up to 12h. After that the correction should be practically gone anyway.
    - Lead times are relative to the latest measurement, which is already ~8min old when it's displayed.

    ## Open points for the implementation

    - [ ] Decide on λ and make it (and `a`, `b`) configurable per model and location -> this should be done by a script for each model and location.
    - [ ] Run correction shortly after new measurements are available (roughly :09, :19, ...)
    - [ ] Protect against bad measurements, since they'd be amplified: outlier check and a smooth limit like `c * tanh(gap / c)`. Not tested here.
    - [ ] Store corrections separately from the original forecasts
    - [ ] Adjust the caching in the API, it expects a new forecast every 15min
    - [ ] Monitor MAE **and** the share of forecasts that got worse, also by time of day
    - [ ] Add Thun to the hourly model
    - [ ] Look into the cold bias for model v1.3, but tbh, I'll probably just train another one.
    """)


if __name__ == "__main__":
    app.run()
