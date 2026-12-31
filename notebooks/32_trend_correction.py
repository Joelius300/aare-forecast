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

    Computed for two models, everything on data they weren't trained on, with real Meteotest forecasts and ingestion delays:

    - **LR 1.3**: live forecasts for Bern, 2026-05-17 to 09-30
    - **Chronos-2 global** (`CHRONOS2-global`): simulated forecasts for Bern and Thun, 2026-04-01 to 09-30

    **True for both models:**

    1. **The correction is worth it for the first 2-3h.** With λ = 1, the MAE is 45-48% lower after 1h and about 25% lower after 2h, but only 5-10% after 4h.
    2. **Two parameters are enough.** A free regression per lead time isn't noticeably better.
    3. **The gap grows before it fades**, because it usually means that the trend is off, not just the level. So fading from the start, as suggested in the issue, corrects too little. (Also, `a_next = a_prev^0.5` with 0.75 gets *larger*: 0.87, 0.93, ...)
    4. **No minimum gap.** Only correcting gaps > 0.25 °C loses nearly all of the benefit, because gaps that large are very rare.
    5. **Penalize harm when fitting.** Without it, 16-20% of the forecasts get worse after 3-4h. Proposed: **λ = 1** (previously 2, see "Choice of λ").
    6. **It can't be made harmless**, only smaller: when the correction hurts after 4h, the gap mostly pointed in the wrong direction. That takes more information (e.g. Thun), not another weighting.
    7. **Always correct the original forecast**, never an already corrected one. Store corrections separately, so the model output can be reconstructed.

    **Differences:**

    | | LR 1.3 | Chronos-2 global |
    |:---|:---|:---|
    | MAE of the first forecasted hour (Bern) | 0.063 °C | 0.099 °C, needs the correction more |
    | Average gap (Bern) | 0.032 °C | 0.051 °C |
    | The gap grows to | 3.8x after 4h | 1.7x after 1h (Bern), 1.8x after 2h (Thun) |
    | Corrected (λ = 1), Bern | better up to 1h | better from 2h on |

    So **the parameters belong to a model and location** and have to be fitted again when either changes.
    """).callout("info")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from dataclasses import dataclass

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
        dataclass,
        minimize,
        np,
        pd,
        psycopg_pool,
        px,
    )


@app.cell
def _(mo, np, pd):
    tz = "Europe/Zurich"
    # the water temperature models are for the season (April to September). fixed end to keep the results reproducible.
    start, end = pd.Timestamp("2026-04-01T00:00Z"), pd.Timestamp("2026-09-30T00:00Z")

    FREQ = pd.Timedelta("10min")
    HOUR = pd.Timedelta("1h") // FREQ  # steps per hour
    # ~8min ingestion delay plus some time to run the correction
    DELAY = pd.Timedelta("10min")

    leads = np.array([0.5, 1, 2, 3, 4, 6, 8, 12])  # hours after the latest measurement
    fit_leads = np.isin(leads, [1, 2, 3, 4, 6, 8, 12])

    CONNECTION = "host=127.0.0.1 dbname=aare_oraku user=postgres password=password"
    PROJECT_DIR = mo.notebook_dir().parent
    return (
        CONNECTION,
        DELAY,
        FREQ,
        HOUR,
        PROJECT_DIR,
        end,
        fit_leads,
        leads,
        start,
        tz,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    The forecasts come from one of two kinds of archives:

    - **Live** (`load_live`): what a model really forecasted in production, from the local copy of the prod database (`scripts/pull_db.py`), filtered by model name and version.
    - **Simulated** (`load_simulated`): what a model would have forecasted, from a parquet file as written by `--simulate-runts`. For models that weren't deployed yet, like the global Chronos-2.

    To look at another model, add it to `archives` below. The schedule of the runs always comes from `forecast_meta`, and measurements come directly from influx, because the mirror only has 1h values.

    /// details | How the simulated archive was created

    `CHRONOS2-global` was replayed at the `run_ts` of real runs from April to September 2026, using the Meteotest forecasts archived in postgres at that `run_ts` and only measurements that were available back then (`as_of`, so minus the ingestion delay). Only every 5th hour (covers all times of day equally), and in those only the two runs that are on display while there is a gap to correct (:16 and :46, resp. :15 and :45 before mid-May).

    It was **not** created with `--simulate-runts` directly, because that takes ~4s per run (~2h for these 1945 runs). A throwaway script used the same `get_inference_data` and model, but with all the inputs in memory and batched on the GPU (~1.5min). The result is the same: at most 0.000008 °C difference to `--simulate-runts` (3 runs compared) and 0.000003 °C to the live runs of Chronos-2 (all 6 so far). So this recreates it, just slower (put a subset of the `run_ts` for a quick check):

    ```python
    run_ts = pd.read_parquet(SIMULATED_CHRONOS)["run_ts"].drop_duplicates()
    subprocess.run([
        "uv", "run", "src/oraku-forecast/main.py",
        "--model-path", "data/models/CHRONOS2-global/CHRONOS2-global.json",
        "--simulation-file", "data/simulated_runs/new.parquet",
        "--simulate-runts", *(ts.isoformat() for ts in run_ts),
    ])
    ```

    The measurements aren't archived, so they can differ slightly from what was available live (delayed more than usual or corrected later).
    ///
    """)


@app.cell
async def _(CONNECTION, copy_to_df, end, pd, psycopg_pool, start):
    def _to_utc(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
        return df.assign(**{col: pd.to_datetime(df[col], utc=True, format="ISO8601") for col in cols})

    async def _query(query: str, **params) -> pd.DataFrame:
        async with (
            psycopg_pool.AsyncConnectionPool(CONNECTION, open=False) as pool,
            pool.connection() as conn,
        ):
            return await copy_to_df(conn, query, dict(start=start - pd.Timedelta("2h"), end=end, **params))

    async def load_live(model_name: str, model_version: str) -> pd.DataFrame:
        """Live forecasts of a single model from postgres with the columns run_ts, time, location, temp."""
        _df = await _query(
            """SELECT f.run_ts, f.time, f.location, f.temp
            FROM forecast_temp f JOIN forecast_meta m ON f.run_ts = m.run_ts
            WHERE m.status = 'success'
              AND m.model_name = %(model_name)s AND m.model_version = %(model_version)s
              AND f.run_ts BETWEEN %(start)s AND %(end)s
              AND f.time <= f.run_ts + interval '16 hours'""",
            model_name=model_name,
            model_version=model_version,
        )
        return _to_utc(_df, "run_ts", "time")

    def load_simulated(path) -> pd.DataFrame:
        """Forecasts in the format of --simulate-runts (a column temp_<location> per location), same result as load_live."""
        _df = pd.read_parquet(path).melt(["run_ts", "time"], var_name="location", value_name="temp").dropna()
        _df["location"] = _df["location"].str.removeprefix("temp_").str.upper()
        _df = _to_utc(_df.astype({"run_ts": str, "time": str}), "run_ts", "time")
        return _df[_df["run_ts"].between(start, end) & (_df["time"] <= _df["run_ts"] + pd.Timedelta("16h"))]

    # when a new forecast was available, no matter from which model
    schedule = _to_utc(
        await _query(
            """SELECT run_ts, finished_at FROM forecast_meta
            WHERE status = 'success' AND run_ts BETWEEN %(start)s AND %(end)s"""
        ),
        "run_ts",
        "finished_at",
    ).sort_values("finished_at")
    return load_live, load_simulated, schedule


@app.cell
async def _(PROJECT_DIR, load_live, load_simulated):
    SIMULATED_CHRONOS = PROJECT_DIR / "data/simulated_runs/2026-12-31_CHRONOS2-global_2026-04-to-09_every-5h.parquet"

    LR, CHRONOS = "LR 1.3 (live)", "Chronos-2 global (simulated)"
    archives = {
        LR: await load_live("nowcasting_temp", "1.3"),  # deployed on 2026-05-17
        CHRONOS: load_simulated(SIMULATED_CHRONOS),
    }
    return CHRONOS, LR, archives


@app.cell
def _(FREQ, RemoteExistenzStore, TIME, archives, end, pd, start):
    def _query(location: str) -> pd.Series:
        _period = (start - pd.Timedelta("1D"), end + pd.Timedelta("1D"))
        _df = RemoteExistenzStore().query(_period, f"hydro/temperature:raw_?@{location.lower()}")
        return _df.set_index(TIME).iloc[:, 0].resample(FREQ).first()

    _locations = {"THUN"}.union(*(df["location"].unique() for df in archives.values()))
    measured = {loc: _query(loc) for loc in sorted(_locations)}
    # only used as truth, a missing latest measurement is not interpolated
    truth = {loc: series.interpolate(limit=3, limit_area="inside") for loc, series in measured.items()}
    return measured, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Replay

    For every 10min measurement: take the latest run that was finished when the measurement became available, calculate the gap, and compare the forecast to what happened afterwards.

    Measurements at which the current run started are left out, because their gap is 0 by definition. That's usually one of six (:00), so the improvement over the whole day is a bit smaller than in the tables below.
    """)


@app.cell
def _(
    DELAY,
    FREQ,
    HOUR,
    archives,
    dataclass,
    end,
    leads,
    measured,
    np,
    pd,
    schedule,
    start,
    truth,
    tz,
):
    @dataclass
    class Cases:
        """A row per 10min measurement, a column per lead time."""

        time: pd.DatetimeIndex
        now: np.ndarray
        gap: np.ndarray
        pred: np.ndarray
        actual: np.ndarray
        upstream: np.ndarray

        @property
        def residual(self):
            """What an ideal correction would add."""
            return self.actual - self.pred

        @property
        def local_time(self):
            return self.time.tz_convert(tz)

    def replay(forecasts: pd.DataFrame, location: str) -> Cases:
        _truth, _measured, _thun = truth[location], measured[location], truth["THUN"]

        # one row per run, one column per forecasted hour
        _forecasts = forecasts[forecasts["location"] == location].sort_values(["run_ts", "time"])
        _by_run = _forecasts.groupby("run_ts")
        _first = _by_run["time"].transform("first")
        _hours = _forecasts.assign(hour=((_forecasts["time"] - _first) / pd.Timedelta("1h")).round().astype(int)).pivot(
            index="run_ts", columns="hour", values="temp"
        )
        # the last known measurement of the run is one step before its first forecast
        _base = _by_run["time"].first() - pd.Timedelta("1h")
        _values = np.column_stack([_truth.reindex(_base).to_numpy(), _hours.to_numpy()])

        _times = pd.date_range(start, end, freq=FREQ)
        _cases = pd.merge_asof(
            pd.DataFrame({"time": _times, "available": _times + DELAY}),
            schedule,
            left_on="available",
            right_on="finished_at",
        ).dropna()
        # ignore outages and runs that aren't in the archive
        _cases = _cases[_cases["available"] - _cases["run_ts"] < pd.Timedelta("75min")]
        _runs = pd.DataFrame({"base": _base, "row": np.arange(len(_base))})
        _cases = _cases.merge(_runs, left_on="run_ts", right_index=True).sort_values("time")
        _cases["offset"] = ((_cases["time"] - _cases["base"]) / FREQ).round().astype(int)
        _cases = _cases[_cases["offset"].between(1, HOUR)]

        def _forecast_at(lead: float):
            """Linear interpolation between the hourly points, like the line in the UI."""
            _steps = _cases["offset"].to_numpy() + round(lead * HOUR)
            _row, _hour, _weight = _cases["row"].to_numpy(int), _steps // HOUR, (_steps % HOUR) / HOUR
            return _values[_row, _hour] * (1 - _weight) + _values[_row, _hour + 1] * _weight

        def _at(series: pd.Series):
            return series.reindex(_cases["time"]).to_numpy()

        _now = _at(_measured)
        _gap = _now - _forecast_at(0)
        _pred = np.column_stack([_forecast_at(lead) for lead in leads])
        _actual = np.column_stack([_at(_truth.shift(-round(lead * HOUR))) for lead in leads])
        _upstream = np.column_stack(
            [_at(_thun) - _at(_truth), *(_at(_thun.diff(round(lag * HOUR))) for lag in (0.5, 1.5, 3, 5))]
        )

        _ok = np.isfinite(np.column_stack([_gap, _pred, _actual, _upstream])).all(axis=1)
        _time = pd.DatetimeIndex(_cases["time"][_ok])
        return Cases(_time, _now[_ok], _gap[_ok], _pred[_ok], _actual[_ok], _upstream[_ok])

    # by model and location
    cases = {
        (model, location): replay(df, location)
        for model, df in archives.items()
        for location in sorted(df["location"].unique())
    }

    def label(key: tuple[str, str]) -> str:
        return f"{key[0]}, {key[1].capitalize()}"

    return cases, label


@app.cell(hide_code=True)
def _(cases, label, leads, mo, np, pd):
    def _row(key):
        _c, _abs = cases[key], np.abs(cases[key].gap)
        _bias = dict(zip(leads, _c.residual.mean(axis=0)))
        return {
            "archive": label(key),
            "cases": len(_c.gap),
            "from": f"{_c.time.min():%Y-%m-%d}",
            "mean |gap|": f"{_abs.mean():.3f}",
            "95% quantile": f"{np.quantile(_abs, 0.95):.3f}",
            "max": f"{_abs.max():.2f}",
            "> 0.25 °C": f"{(_abs > 0.25).mean():.1%}",
            "bias 1h": f"{_bias[1]:+.3f}",
            "bias 4h": f"{_bias[4]:+.3f}",
            "bias 12h": f"{_bias[12]:+.3f}",
        }

    gap_table = pd.DataFrame([_row(key) for key in cases])
    mo.ui.table(
        gap_table,
        selection=None,
        label="Gaps in °C. Bias is actual - forecast, so positive means the model is too cold.",
    )
    return (gap_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What happens to the gap?

    The multiple of the current gap that would have been the best correction (least squares through the origin). 1 means the gap stays the same.
    """)


@app.cell(hide_code=True)
def _(cases, label, leads, pd, px):
    PHASES = ["morning 08-13", "peak 13-18", "evening 18-24", "night 00-08"]

    def get_phase(local_time: pd.DatetimeIndex):
        return pd.cut(local_time.hour, [0, 8, 13, 18, 24], right=False, labels=[PHASES[i] for i in (3, 0, 1, 2)])

    def _best_multiple(c, mask):
        return c.gap[mask] @ c.residual[mask] / (c.gap[mask] @ c.gap[mask])

    multiples = pd.concat(
        [
            pd.DataFrame(
                {"lead": leads, "multiple": _best_multiple(c, mask), "time of day": name, "archive": label(key)}
            )
            for key, c in cases.items()
            for name, mask in {"all": slice(None), **{p: get_phase(c.local_time) == p for p in PHASES}}.items()
        ]
    )
    _fig = px.line(
        multiples,
        x="lead",
        y="multiple",
        color="time of day",
        facet_col="archive",
        markers=True,
        labels={"lead": "Lead time [h]", "multiple": "Best multiple of the gap"},
        title="The gap grows for a few hours, much less with Chronos-2",
    )
    _fig.add_hline(y=1, line_dash="dot")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("archive=")))
    _fig
    return PHASES, get_phase, multiples


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fitting

    Two parameters don't need optuna, a simple optimizer takes seconds. The loss is the MAE plus a penalty if the correction makes the forecast worse than it was:

    $$
    \text{loss} = |\text{error after}| + \lambda \cdot \max(|\text{error after}| - |\text{error before}|, 0)
    $$

    Neighbouring 10min points are nearly identical, so a random split would be too optimistic. Instead, every month is corrected with parameters fitted on all the *other* months (leave-one-out cross-validation). "Worse" and "better" mean by more than 0.05 °C. Every model and location is fitted separately.
    """)


@app.cell
def _(fit_leads, leads, minimize, np):
    def curve(a: float, b: float, hours=leads):
        """Multiple of the gap to add after a number of hours."""
        return (1 + a * hours) * np.exp(-hours / b)

    def fit(c, harm_penalty: float, mask=slice(None)) -> tuple[float, float]:
        # every third point is enough
        _gap, _residual = c.gap[mask][::3], c.residual[mask][::3][:, fit_leads]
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

    def cross_validate(c, harm_penalty: float):
        """Corrections for every case, using parameters that were fitted without the month of that case."""
        _correction = np.zeros_like(c.residual)
        for month in np.unique(c.local_time.month):
            _test = c.local_time.month == month
            _correction[_test] = np.outer(c.gap[_test], curve(*fit(c, harm_penalty, ~_test)))

        return _correction

    return cross_validate, curve, fit


@app.cell
def _(cases, cross_validate, fit):
    HARM_PENALTY = 1.0  # proposed
    PENALTIES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    corrections = {(*key, penalty): cross_validate(c, penalty) for key, c in cases.items() for penalty in PENALTIES}
    # final parameters use all the data
    final_params = {(*key, penalty): fit(c, penalty) for key, c in cases.items() for penalty in PENALTIES}
    return HARM_PENALTY, PENALTIES, corrections, final_params


@app.cell(hide_code=True)
def _(PENALTIES, cases, corrections, final_params, label, leads, mo, np, pd):
    def _row(key, penalty: float | None):
        _before = np.abs(cases[key].residual)
        _after = np.abs(cases[key].residual - corrections[*key, penalty]) if penalty is not None else _before
        _a, _b = (f"{x:.2f}" for x in final_params[*key, penalty]) if penalty is not None else ("", "")
        _row = {"λ": "no correction" if penalty is None else f"{penalty:g}", "a": _a, "b": _b}
        for lead in (0.5, 1, 2, 3, 4):
            _i = list(leads).index(lead)
            _change = _after[:, _i] - _before[:, _i]
            _row[f"MAE {lead:g}h"] = f"{_after[:, _i].mean():.3f}"
            if lead >= 1:
                _row |= {
                    f"worse {lead:g}h": f"{(_change > 0.05).mean():.0%}",
                    f"better {lead:g}h": f"{(_change < -0.05).mean():.0%}",
                }
        return _row

    penalty_tables = {label(key): pd.DataFrame([_row(key, p) for p in (None, *PENALTIES)]) for key in cases}
    mo.vstack(
        [
            mo.md("### Choice of λ\n\nMAE in °C. a and b are fitted on all the data, the metrics are cross-validated."),
            mo.ui.tabs({name: mo.ui.table(table, selection=None) for name, table in penalty_tables.items()}),
        ]
    )
    return (penalty_tables,)


@app.cell(hide_code=True)
def _(PENALTIES, cases, curve, final_params, label, np, pd, px):
    _hours = np.linspace(0, 12, 121)
    _fig = px.line(
        pd.concat(
            [
                pd.DataFrame(
                    {
                        "lead": _hours,
                        "multiple": curve(*final_params[*key, p], _hours),
                        "λ": f"{p:g}",
                        "archive": label(key),
                    }
                )
                for key in cases
                for p in PENALTIES
            ]
        ),
        x="lead",
        y="multiple",
        color="λ",
        facet_col="archive",
        labels={"lead": "Lead time [h]", "multiple": "Multiple of the gap"},
        title="Shape of the correction",
    )
    _fig.update_layout(hovermode="x unified")
    _fig.for_each_annotation(lambda a: a.update(text=a.text.removeprefix("archive=")))
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The choice of λ is a tradeoff, not an optimum. The first hour is practically the same for all of them (up to 2), λ only decides what happens from 2h on.

    This notebook used to propose λ = 2 based on LR 1.3 alone. With Chronos-2 the gap fades sooner, so the same λ leaves almost nothing after 3h. **λ = 1** keeps most of the possible improvement after 2h for both models. The price is that 7-9% of the forecasts get worse after 2h instead of 4-6%. If avoiding harm is more important, 2 is still a reasonable choice.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparison of the models

    Bern, and only the measurements for which both archives have a forecast.
    """)


@app.cell(hide_code=True)
def _(CHRONOS, LR, cases, corrections, leads, mo, np, pd):
    _shared = cases[LR, "BERN"].time.intersection(cases[CHRONOS, "BERN"].time)

    def _rows(model: str):
        _c = cases[model, "BERN"]
        _mask = _c.time.isin(_shared)
        _original = np.abs(_c.residual[_mask]).mean(axis=0)
        yield {"model": model, "λ": "no correction"} | {f"{h:g}h": f"{x:.3f}" for h, x in zip(leads, _original)}
        for penalty in (0.0, 1.0, 2.0):
            _mae = np.abs((_c.residual - corrections[model, "BERN", penalty])[_mask]).mean(axis=0)
            yield (
                {"model": model, "λ": f"{penalty:g}"}
                | {f"{h:g}h": f"{x:.3f} ({x / o - 1:+.0%})" for h, x, o in zip(leads, _mae, _original)}
            )

    comparison_table = pd.DataFrame([row for model in (LR, CHRONOS) for row in _rows(model)])
    mo.ui.table(
        comparison_table,
        selection=None,
        label=f"MAE in °C and change by the correction, {len(_shared)} shared cases from {_shared.min():%Y-%m-%d}",
    )
    return (comparison_table,)


@app.cell(hide_code=True)
def _(CHRONOS, LR, cases, corrections, curve, final_params, leads, mo, np, pd):
    def _row(penalty: float):
        _c = cases[CHRONOS, "BERN"]
        _before = np.abs(_c.residual).mean(axis=0)

        def _changes(correction):
            return np.abs(_c.residual - correction).mean(axis=0) / _before - 1

        _own = _changes(corrections[CHRONOS, "BERN", penalty])
        _other = _changes(np.outer(_c.gap, curve(*final_params[LR, "BERN", penalty])))
        return {"λ": f"{penalty:g}"} | {f"{h:g}h": f"{o:+.0%} / {x:+.0%}" for h, o, x in zip(leads, _own, _other)}

    transfer_table = pd.DataFrame([_row(p) for p in (0.0, 1.0, 2.0)])
    mo.vstack(
        [
            mo.md(
                "### Can the parameters be reused?\n\nChange of the MAE of Chronos-2 for Bern, with its own parameters / with the ones fitted on LR 1.3:"
            ),
            mo.ui.table(transfer_table, selection=None),
        ]
    )
    return (transfer_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Chronos-2 is worse in the first hour, but much better afterwards.** Its very first forecasted hour is off by 0.099 °C on average (LR 1.3: 0.063 °C). This isn't caused by the simulation, it's the same in the validation data (April to September 2019-2022): 0.099 vs 0.073 °C.
    - **Without the correction, switching to Chronos-2 would make the first hour slightly worse.** With it, both are about equal there (0.059 vs 0.054 °C after 1h), and Chronos-2 is ahead from 2h on.
    - **The correction can't replace the better model.** After 4h, the original Chronos-2 is much better than the corrected LR 1.3.
    - **Don't reuse the parameters.** Without a penalty, those of LR 1.3 make Chronos-2 worse from 3h on, because they expect the gap to keep growing. With a penalty it's less dramatic, since the correction is short-lived anyway.
    """)


@app.cell(hide_code=True)
def _(CHRONOS, HARM_PENALTY, cases, label, mo):
    archive_picker = mo.ui.dropdown(
        options={label(key): key for key in cases}, value=label((CHRONOS, "BERN")), label="Model and location"
    )
    mo.md(f"""
    ## Checks for λ = {HARM_PENALTY:g}

    {archive_picker}

    ### By time of day

    Fitting separate parameters by time of day mainly helped in the morning for LR 1.3 (not reproduced here), so it's not worth it for a start. Below is just a showcase of the difference in correction by time of day.
    """)
    return (archive_picker,)


@app.cell
def _(HARM_PENALTY, archive_picker, cases, corrections):
    selected = cases[archive_picker.value]
    correction = corrections[*archive_picker.value, HARM_PENALTY]
    correction_unpenalized = corrections[*archive_picker.value, 0.0]
    return correction, correction_unpenalized, selected


@app.cell(hide_code=True)
def _(PHASES, correction, get_phase, leads, np, pd, px, selected):
    _phase, _residual = get_phase(selected.local_time), selected.residual
    _df = pd.concat(
        [
            pd.DataFrame(
                {"lead": leads, "MAE": np.abs(r[_phase == name]).mean(axis=0), "forecast": kind, "phase": name}
            )
            for name in PHASES
            for kind, r in (("original", _residual), ("corrected", _residual - correction))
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
def _(correction, leads, mo, pd, selected):
    _evening = (selected.local_time.hour >= 18) & (selected.gap > 0.05)

    def _row(lead: int):
        _i = list(leads).index(lead)
        _original, _actual = (x[_evening, _i] - selected.now[_evening] for x in (selected.pred, selected.actual))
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

    evening_table = pd.DataFrame([_row(lead) for lead in (1, 2, 3)])
    mo.vstack(
        [
            mo.md(
                """
    ### False rises in the evening

    If the forecast is too low while the water is cooling, the correction could turn the line upwards. Average change in °C since the latest measurement, for evenings (from 18:00) where the forecast was more than 0.05 °C too low:
    """
            ),
            mo.ui.table(evening_table, selection=None, label=f"{_evening.sum()} cases"),
        ]
    )
    return (evening_table,)


@app.cell(hide_code=True)
def _(correction, correction_unpenalized, leads, mo, np, pd, selected):
    _residual = selected.residual

    def _mae(correction):
        return np.abs(_residual - correction).mean(axis=0)

    # share of harmful corrections where the gap pointed in the wrong direction
    _i = list(leads).index(4)
    _c = correction_unpenalized[:, _i]
    _r = _residual[:, _i]
    _harmful = np.abs(_r - _c) > np.abs(_r) + 0.05
    wrong_way = (np.sign(_r[_harmful]) != np.sign(_c[_harmful])).mean()

    min_gap_table = (
        pd.DataFrame(
            {
                "original": _mae(0),
                **{
                    f"only if gap > {t} °C": _mae(np.where(np.abs(selected.gap)[:, None] > t, correction, 0))
                    for t in (0.25, 0.1)
                },
                "always": _mae(correction),
            },
            index=[f"{lead:g}h" for lead in leads],
        )
        .T.map("{:.3f}".format)
        .reset_index(names="")
    )

    mo.vstack(
        [
            mo.md("### Minimum gap\n\nMAE in °C if only gaps above a threshold are corrected:"),
            mo.ui.table(min_gap_table, selection=None),
            mo.md(
                f"""
    ### Why does it hurt sometimes?

    Without a penalty (λ = 0), the gap pointed in the wrong direction in **{wrong_way:.0%}** of the cases that got worse after 4h, e.g. the forecast is too low now but too high later. The fit can't recognize those cases, it can only make all corrections smaller.
    """
            ),
        ]
    )
    return min_gap_table, wrong_way


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What else could help

    Two things that don't belong into the correction, but showed up on the way.
    """)


@app.cell(hide_code=True)
def _(cases, label, leads, mo, np, pd):
    def _regression_mae(c, x):
        """MAE after a separate linear regression per lead time (also leaving one month out)."""
        _out = np.zeros_like(c.residual)
        for month in np.unique(c.local_time.month):
            _test = c.local_time.month == month
            _out[_test] = x[_test] @ np.linalg.lstsq(x[~_test], c.residual[~_test], rcond=None)[0]
        return np.abs(c.residual - _out).mean(axis=0)

    regression_table = pd.DataFrame(
        [
            {"archive": label(key), "": name} | {f"{h:g}h": f"{x:.3f}" for h, x in zip(leads, values)}
            for key, c in cases.items()
            if key[1] == "BERN"  # Thun has no upstream location
            for name, values in {
                "MAE original": np.abs(c.residual).mean(axis=0),
                "MAE regression on gap": _regression_mae(c, c.gap[:, None]),
                "MAE regression on gap + Thun": _regression_mae(c, np.column_stack([c.gap, c.upstream])),
                "bias of original (actual - forecast)": c.residual.mean(axis=0),
            }.items()
        ]
    )

    mo.vstack(
        [
            mo.ui.table(regression_table, selection=None),
            mo.md(
                """
    - **Water temperature in Thun** reaches Bern after roughly 3.5h and is much more useful after a few hours than a stronger correction. In a test on simulated forecasts, it worked better as input of the hourly model than as part of the correction. Chronos-2 already has it as input, so there's less left to gain (after 4h, 12% instead of 24% compared to only the gap). But it's not zero, probably because the model only sees hourly values and those of the last 10min steps are new.
    - **Both models are biased:** they're too cold on average, increasingly so with the lead time, and by a similar amount. The reason is unknown and should be looked at separately. Since it affects two very different models, it could also be the inputs (e.g. the weather forecast) or just this summer.
    """
            ),
        ]
    )
    return (regression_table,)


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

    - One summer, two models, two locations (Thun only with Chronos-2). `a` and `b` must be fitted again for every location and whenever the hourly model changes. Outside of April to September nothing was tested.
    - Live and simulated forecasts are compared with each other. The simulation is practically identical to live runs, except for measurements that were delayed more than usual or corrected later.
    - The simulated archive only contains every 5th hour. Doing the same with LR 1.3 changes the improvement by at most 1 percentage point, so that should be fine.
    - λ was chosen by looking at these same results, so the numbers for it are slightly optimistic. No test set.
    - Similar curves can have quite different `a` and `b`, so compare the curves and not the parameters.
    - Hardly any extreme cases like the one in the issue (gap > 0.25 °C), so it's hard to say how well those are handled. These happened before the model was retrained and came mostly from the misalignment of the target variable (forecasted hourly mean).
    - Only fitted up to 12h. After that the correction should be practically gone anyway.
    - Lead times are relative to the latest measurement, which is already ~8min old when it's displayed.

    ## Open points for the implementation

    This is still an exploration. The real implementation needs a script to find the parameters and changes to the database.

    - [ ] Script that fits `a` and `b` for a model and location, from live or simulated forecasts. A new model has no live forecasts yet, so it has to be simulated first. `--simulate-runts` is too slow for that (~4s per run), it would need batching.
    - [ ] Decide on λ and make it (and `a`, `b`) configurable per model and location
    - [ ] Database: store corrections separately from the original forecasts
    - [ ] Run correction shortly after new measurements are available (roughly :09, :19, ...)
    - [ ] Protect against bad measurements, since they'd be amplified: outlier check and a smooth limit like `c * tanh(gap / c)`. Not tested here.
    - [ ] Adjust the caching in the API, it expects a new forecast every 15min
    - [ ] Monitor MAE **and** the share of forecasts that got worse, also by time of day
    - [x] Add Thun to the hourly model (is an input of Chronos-2 global)
    - [ ] Look into the cold bias, both models have it
    """)


if __name__ == "__main__":
    app.run()
