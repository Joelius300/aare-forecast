# Testing concept

> [!NOTE]
> This is a **proposal**. Nothing described here is installed or implemented yet.
> Goal: a small, cheap test suite that catches regressions in the parts that matter,
> without turning into a maintenance burden for a research-heavy, single-developer repo.

## Principles

1. **Test what is deterministic and what breaks silently.** Metric/evaluation math, time/timezone handling, SQL and caching logic
   produce plausible-looking but wrong numbers when broken. Those are worth testing.
2. **Don't test research code.** Notebooks (`notebooks/`, `reports/`), tuning/training scripts (`scripts/`), plotting (`aare-plotly`),
   model trainers/tuners, and the darts/torch models themselves are explicitly out of scope.
3. **No network, no GPU, no DVC data, no real models.** Tests must run on a fresh checkout with `uv sync` only.
   The `data/` folder is DVC-managed (and models are not in git), so tests must build their own tiny fixtures.
4. **Two layers only:** fast unit tests (seconds, run on every commit) and a handful of e2e tests (tens of seconds, need Docker).
5. **Tests live next to the package they test** (`src/<pkg>/tests/`), plus a top-level `tests/e2e/` for cross-package tests.
   The repo is a uv workspace with many packages, so one shared pytest config at the root is enough.

## What is (not) tested

| Area | Layer | Priority | Notes |
|---|---|---|---|
| `aare_train.evaluation.*` (metrics, historical forecasts, aggregation) | unit | **high** | Pure functions on pandas/darts objects, `evaluate_model` already carries a `# TODO Unit test` |
| `aare.pd_utils`, `aare_train.preparation` (resample, fill, outliers) | unit | high | Pure pandas, easy parametrized tests |
| `oraku_api.latest_cache`, `client_caching`, `oraku_settings` | unit | high | Pure logic, time-dependent (freeze/inject `now`) |
| `oraku_forecast.data.compile_data` (`_fetch_future`, `_prepare_series`, `scale_inference_data`) | unit | medium | Pure once `influx_store` is faked (it is already passed as a parameter to the helpers) |
| `oraku_forecast.external_sources.*` parsing (`bafu_flow`, `meteotest`) | unit | medium | Feed recorded JSON via `httpx.MockTransport` / `respx`, assert resulting DataFrame |
| `aare_timescale` (`select_forecasts`, `TimescaleTable`, `copy_*`) | integration | medium | Needs real Postgres/Timescale, covered by the testcontainer fixture below |
| `oraku_api` routers + `dba.py` | integration | high | `httpx.AsyncClient` + `ASGITransport` against the app with a real DB container |
| `oraku_forecast.main` (inference run + simulation) | e2e | high | Real DB container, fake influx/HTTP, tiny model |
| Dockerfile / entrypoint smoke | e2e (optional) | low | `docker build` + `/health`, run in CI only |
| Notebooks, `scripts/`, `reports/`, `aare-plotly`, trainers, tuners, `timesfm` wrapper, DVC pipeline | **none** | – | Research code, validated by looking at results |
| `aare-influx` query building | none (maybe later) | low | Flux string building could get a snapshot test, but the real value is against a live Influx |

## Tooling

Proposed additions (to the root `dev` dependency group; **not yet installed**):

- `pytest` – runner. `pytest-asyncio` for the async DB/API code (alternatively `anyio`, which FastAPI/httpx already pull in).
- `testcontainers[postgres]` – throwaway `timescale/timescaledb:latest-pg17` container (same image as `docker-compose.yml`).
- `respx` (or `httpx.MockTransport`, no extra dependency) – stub external HTTP (BAFU, Meteotest).
- `time-machine` or `freezegun` – only for `LatestCache` / `client_caching` / run_ts logic. Optional, injecting `now` is cleaner where possible.
- `pytest-cov` – optional, informational only; no coverage gates.

Root `pyproject.toml` config sketch:

```toml
[tool.pytest.ini_options]
testpaths = ["src", "tests"]
asyncio_mode = "auto"
markers = [
    "e2e: needs docker (testcontainers); deselect with -m 'not e2e'",
]
addopts = "-ra --strict-markers"
```

`Justfile` additions:

```just
[group('dev')]
test *ARGS:
  uv run pytest -m "not e2e" {{ARGS}}

[group('dev')]
test-e2e *ARGS:
  uv run pytest -m e2e {{ARGS}}
```

CI (none exists today, no `.github/`): run `just test` on every push, `just test-e2e` on PRs/main
(GitHub-hosted runners have Docker). Pre-commit stays as is, it should **not** run tests.

## Layout

```
src/aare/tests/test_pd_utils.py
src/aare-train/tests/evaluation/test_eval_metric.py
src/aare-train/tests/evaluation/test_evaluation.py
src/aare-train/tests/evaluation/test_historical_forecasts.py
src/oraku-api/tests/test_latest_cache.py
src/oraku-api/tests/test_client_caching.py
src/oraku-api/tests/test_settings.py
src/oraku-forecast/tests/test_compile_data.py
src/oraku-forecast/tests/test_external_sources.py
tests/conftest.py                      # shared fixtures: tiny series, tiny model, params file
tests/e2e/conftest.py                  # timescale container, schema, seeding helpers
tests/e2e/test_inference_e2e.py
tests/e2e/test_api_e2e.py
tests/fixtures/                        # small recorded JSON payloads (bafu, meteotest), a params.yaml
```

Note on pytest module names: several packages will have `tests/` dirs, so either use `--import-mode=importlib`
(recommended, add to `addopts`) or avoid `__init__.py` + duplicate basenames.

## Repo-specific gotchas the tests must work around

These are the things that will bite on the first attempt, found while reading the code:

1. **`oraku_api.oraku_settings.settings` is a module-level singleton** built at import time (and `CityEnum` is derived from it;
   `routers/forecast.py` also bakes `settings.*` into `Query(le=...)` defaults and descriptions at import).
   `connection_string` is required. → Set `ORAKU_CONNECTION_STRING` (and friends) via `os.environ` in a root `conftest.py`
   *before* importing `oraku_api`, pointing at the container; or set it in the session-scoped container fixture and import the app lazily.
   Note `OrakuSettings` also reads `.env` from CWD, which is why pytest should be run from the repo root or the env must be set explicitly.
   Validation logic (`validate_settings`) can be unit tested by instantiating `OrakuSettings(...)` directly.
2. **`aare_train.paths.PROJECT_ROOT`** is derived from CWD (`.dvc` + `uv.lock`) at import, or from `PROJECT_ROOT`.
   `MODELS_FOLDER`, `METRICS_FOLDER`, ... are module constants. → Tests that call `save_model`/`store_results` should set
   `PROJECT_ROOT` to a `tmp_path` early (conftest) or monkeypatch the constants in the modules that imported them
   (`storage.model.MODELS_FOLDER`, `evaluation.evaluation.METRICS_FOLDER`, ...).
3. **`read_params()` / `set_params_file()`** (`aare_train.params`) read the global `params.yaml`; `Feature.__init__` and `resample()` call it.
   Unit tests that touch features/resampling should use a small fixture `params.yaml` via `set_params_file` and not depend on the real one
   (it changes with experiments → brittle). For the e2e inference test, the model's own `*.params.yaml` is what `main` loads, which is a
   feature: the fixture model ships its own params file.
4. **`RemoteExistenzStore()`** hard-codes the production Influx URL/token and `get_inference_data` instantiates it directly
   (`# TODO eww, need to remove these coupling`). → Easiest: `monkeypatch.setattr("oraku_forecast.data.compile_data.RemoteExistenzStore", FakeStore)`
   where `FakeStore.query(period, fields)` returns a deterministic DataFrame with columns `[TIME, *field.name]`.
   Cleaner (small refactor, optional): let `get_inference_data` accept the store as an argument defaulting to `RemoteExistenzStore()`.
5. **`forecast_once`/`make_forecast`** go through `SourceRegistry.configure_sources`, which hardcodes the real URLs.
   → In e2e, patch the `fetch()` of the two sources (or use `respx` on those URLs) so that no real HTTP happens;
   with `simulate_runts`, `use_cached_external=True` skips HTTP entirely and reads the pre-seeded tables, which is the nicest path for simulation tests.
6. **Models are pickled darts objects stored under `data/models/` (DVC, not in git).**
   → Never load a real model in tests. Build a tiny model in a fixture (see below) and write it with `save_model`
   (needs mlflow `run_info` → pass a tiny stub object with `.start_time` etc.; `get_mlflow_info` is the only consumer, check what it reads)
   or, more simply, write the meta json + pickles directly into `tmp_path`.
7. **Timezones.** Darts series are tz-naive UTC, DB is `timestamptz`, API converts to `Europe/Zurich`,
   `hf_to_table` relocalizes with `tz`. DST transitions (late March / late October) are exactly where this breaks → dedicated tests (see below).
8. **`ProcessPoolExecutor` path** in `historical_forecasts(parallel=...)` pickles the model; test it once with `parallel=2` on a trivial naive model,
   keep everything else single-process. (Spawn-start on CI/macOS would need the model class importable, which naive darts models are.)

9. **The testable service code lives in top-level `main.py` scripts, not in the packages.** `forecast_once`, `make_forecast`, `predict`,
   `persist_forecast_file`, `main_unwrapped` are in `src/oraku-forecast/main.py`; the FastAPI `app` is in `src/oraku-api/main.py`.
   Neither is importable as `oraku_forecast`/`oraku_api`, and both are called `main`, so importing both in one session (the pipeline smoke test) collides in `sys.modules`
   even with `--import-mode=importlib`. Also, `src/oraku-forecast/main.py` runs `datetime.now` and heavy imports at module level (harmless), and `oraku-api/main.py` calls `setup_logging` at import.
   Options: (a) load by path under unique names (`importlib.util.spec_from_file_location("oraku_forecast_main", ...)`), or
   (b, **preferred**) a small refactor moving the logic into the packages (`oraku_forecast/service.py`, `oraku_api/app.py`) and leaving `main.py` as a thin entry-point wrapper.
   This is the one production-code change the concept recommends; do it before step 4 of the rollout.

## Unit tests (focused)

### Shared fixtures (`tests/conftest.py`)

- `hourly_series`: factory producing a deterministic darts `TimeSeries` (e.g. `20 + 3*sin(2π t/24) + 0.01 t`) with a configurable
  start/length/gaps. No randomness, or a fixed seed.
- `naive_model`: `GlobalNaiveSeasonal(input_chunk_length=24, output_chunk_length=1)` (or `GlobalNaiveAggregate`), the same classes
  `scripts/establish_baselines.py` already uses. They only need a trivial `.fit(...)` (no learning), are tiny and fully deterministic, supports
  `historical_forecasts(retrain=False)`, and are picklable. This is the stand-in for "a model" everywhere.
- `params_file`: writes a minimal `params.yaml` into `tmp_path` and activates it via `set_params_file`.

### `aare_train.evaluation` (the core of "simulation + evaluation")

All with the naive model + synthetic series, so expected numbers can be computed by hand/numpy:

- **`EvalMetric`**: `from_series` on a perfect forecast → MAE = RMSE = 0; constant offset `c` → MAE = |c|, RMSE = |c|;
  `to_dict`/`from_dict`/`from_row` round trip; `__repr__` with and without std.
- **`get_err`, `get_dpd`, `get_run_metrics`** on a hand-built DataFrame (2 runs × 48 h): known err, daily peak differences per
  *local* day, per-run aggregation, RMSE = sqrt(mean(err²)). Include a naive-tz input → expects the assertion in `get_dpd`.
- **`hf_to_table`**: shape, `run_ts = first time - run_ts_delta`, tz awareness; **DST case** (forecast spanning 2025-03-30 / 2025-10-26 in
  `Europe/Zurich`) keeps one row per hour and `get_dpd` groups by local date correctly.
- **`join_true_data`**: from list of series and from DataFrame; error when >1 non-time column or missing `actual`.
- **`get_median_and_samples`**: even and odd number of runs (documented: even → worse median), best/worst index, `month_filter`
  including the "starts in December, ends in January" exclusion, `metric` switching (MAE/RMSE/MADPD).
- **`_find_section` / `EvalForecast`**: lookback truncation at the start of a slice, error when no slice contains `end`,
  `add_metrics` flag. (There is an `assert new_start < end` that is only reachable with weird input → one test pins the behaviour.)
- **`historical_forecasts`**: number of forecasts for given length/stride/horizon (closed-form), `ValueError` on empty val,
  non-transferable model, bad `future_cov` list length; `_validate_parallel` truth table (`"auto"`, `True`, `False`, `1`, `2`, bool-vs-int quirk).
  One test with `parallel=2` that results equal the sequential result **and are in the original series order** (order reconstruction is easy to break).
- **`evaluate_model` end-to-end (still unit-level)**: naive model on a series with a known gap (so `extract_subseries` yields 2 slices) →
  assert aggregated metrics against a numpy reference implementation computed in the test, `get_raw=True` returns the raw frame with the expected columns.
  This is the single most valuable regression test of the evaluation code.
- **`store_results`**: writes the three files to `tmp_path`, refuses to overwrite without `override=True`, JSON reloads into `EvalMetric`.
- Optionally a **golden-master** test: evaluate `SNAIVE` on a committed 30-day CSV and compare against committed metric JSON with `pytest.approx`.
  This guards against accidental changes (e.g. darts upgrade) but must be re-baselined deliberately; keep it to one model.

### Simulation of inference runs (`oraku_forecast`)

- **`_fetch_future` / `_prepare_series` / `get_inference_data`** with a `FakeStore` and a hand-built `external_data` dict:
  - future values come from external data only for `time >= run_ts`, the past from influx (`min_future_lag < 0`) and the seam has no gap/duplicate;
  - missing external source → `ValueError` naming the source;
  - gaps → `ValueError("There are (unfillable) gaps…")`;
  - past covariates requested → `NotImplementedError`;
  - the trailing partial data point from influx (08:40 example in the code comments) is dropped by `resample`.
- **`scale_inference_data`**: no scalers → identity; scalers present but a key missing → assertion; scaled values invertible.
- **`predict`**: naive model + identity scaler → correct number of rows, `time` column, inverse transform applied; stochastic output → `ValueError`.
- **`persist_forecast_file`**: with and without `simulation_file`, creates parent dirs, parquet round trip.
- **`args.parse_cli_args`**: naive `--simulate-runts` become tz-aware; `--simulation-file` without runts fails. Needs `sys.argv`/env monkeypatching;
  note that it also loads `dev_config.yaml` by default, which has `model-path`/`connection-string` → test must not depend on that file existing
  in future (pass all args explicitly).
- **`_fetch_external_from_cache`** (the 1-second `run_ts` tolerance query) is only exercised against a real database; it is covered by the simulation e2e test, including the tolerance edges (±1 s hits, +2 s misses).

### External sources

Record one real payload each (`tests/fixtures/bafu_flow_2135.json`, `meteotest_mdx.json`, anonymized/trimmed to a few hours) and test
`fetch()` + `prepare()` through a mocked transport: column names, tz-aware `time`, `NAME_TRANSLATIONS` mapping, `None`-mapped locations dropped,
`raise_for_status` on 500, unknown location in constructor → `ValueError`.

### `oraku_api` pure logic

- **`LatestCache`**: `fresh` false when empty; fresh/stale around `expected_interval - tolerance`; older `update` ignored with warning; newer replaces.
  Make `now` controllable (`time-machine`) rather than sleeping.
- **`client_caching`**: `max-age` computation (`run_ts + interval - now - tolerance`), `must-revalidate` branch when ≤ 0, `Last-Modified` format,
  `response_still_fresh` with sub-second `run_ts` (sec precision), tz handling (CET run_ts vs UTC header).
- **`OrakuSettings`**: the three `ValueError` rules; env-var prefix parsing (`ORAKU_AVAILABLE_CITIES='["bern","thun"]'`).
- **`variables`/`dto`**: trivial, covered indirectly by API tests.

## Integration/e2e tests

Both e2e tests share one **session-scoped Timescale container** and run in a few seconds each after the container is up (~5–10 s once, image pulled).

### Shared container fixture (`tests/e2e/conftest.py`)

```python
# sketch, not final
@pytest.fixture(scope="session")
def timescale():
    with PostgresContainer("timescale/timescaledb:latest-pg17", dbname="aare_oraku") as pg:
        yield pg  # use pg.get_connection_url() / build psycopg conninfo from host+port

@pytest.fixture
async def db_pool(timescale):
    # fresh state per test: truncate (not drop) forecast, forecast_meta, bafu_flow, meteotest after each test
    ...
```

- The Timescale image is the same as in `docker-compose.yml` → hypertables (`make_hypertable`) are exercised for real; a plain `postgres` image would hide failures there.
- Isolation: truncate tables between tests rather than recreate the container. Schema creation reuses the production code
  (`ForecastTable.ensure_table_exists()` etc.), so a schema change that breaks the API queries is detected.
- Skip cleanly when Docker is unavailable (`pytest.skip` in the fixture) so `pytest` on a laptop without Docker still works.

### E2E 1: inference (`test_inference_e2e.py`)

Goal: "the forecast service still produces and stores a forecast end to end".

Setup:
1. Build **tiny fixture models** in a session fixture (fit on a few days of synthetic data, written to `tmp_path`):
   - *target-only*: `GlobalNaiveSeasonal(24, 1)` after a trivial `.fit(series)` (naive models need a fit call for dimensions, but learn nothing) with
     `features = {"targets": ["temp_bern"]}`. Neither external sources nor `MEAS_TRANS` are involved, so this covers DB + model load + predict + persistence.
   - *with covariate*: naive models don't take covariates, so use a `LinearRegressionModel(lags=24, lags_future_covariates=(0, 24)-ish, output_chunk_length=…)` fitted on synthetic data
     with one future feature (e.g. `tt_bern`). This covers the external-source merge and is the only variant for which cached-external/simulation scenarios are meaningful.
   - Write the meta with `serialize_model_info` (not by hand: `model_cls` is a class object) and make sure `origin.mlflow.{run_name,exp_id,run_id}` are filled,
     because `forecast_meta` has them `NOT NULL`. `save_model` can be used with a stub `run_info` exposing `run_name`, `experiment_id`, `run_id`, `start_time` (ms).
2. `monkeypatch` `RemoteExistenzStore` with the fake store (deterministic series ending at `run_ts`).
3. Patch the external source `fetch()` methods to return fixture frames (or `respx`).

Scenarios:
- **Live run**: call `main_unwrapped(CliArgs(...))` with the container connection string and fixed `now` (patch `datetime` or pass via a small seam).
  Assert: `forecast` has `horizon` rows with `temp_bern` ≈ expected naive values (exact for naive models), `forecast_meta` row has `status='success'`,
  `finished_at` set, `error IS NULL`, model name/version/service_version correct; external tables were populated with `run_ts`.
- **Failure run**: fake store raises / external source returns 500 → `status='failure'`, `error` populated, **no** rows in `forecast`, function does not raise
  (this is the documented contract of `forecast_once`).
- **Simulation run**: pre-seed the external tables with `run_ts = T` rows, call with `simulate_runts=[T, T+1d]` and `simulation_file=tmp_path/out.parquet`.
  Assert the parquet has `2 * horizon` rows, `run_ts` column matches, **no HTTP calls were made**, **nothing was written to `forecast`/`forecast_meta`**,
  and (covariate model only) one run_ts without cached data is skipped with a warning while others succeed; all failing → `ValueError`. With the target-only model nothing depends on cached data, so these two cases cannot occur there.
  Regression-guard idea: the notebook-23 claim "simulation with the same input data is accurate to <1e-6 °C" can be turned into a real test:
  live run at T, then simulate T from the cached tables with the same fake influx data, then `assert_allclose(live, sim, atol=1e-6)`.
  That is the strongest single check that the simulation path stays faithful to the live path.

Out of scope: real Influx, real BAFU/Meteotest, real trained models, mlflow.

### E2E 2: API (`test_api_e2e.py`)

Goal: "the API still serves what the forecast service wrote".

Setup:
- Set `ORAKU_CONNECTION_STRING` (+ `ORAKU_LOGGING_LEVEL=WARNING`, no Loki) in env **before** importing `main` from `src/oraku-api` (see gotcha 1).
  `main.py` runs `setup_logging` at import → with empty Loki URL this should be a no-op; verify.
- Create tables with the production `ensure_table_exists()` methods, seed with plain SQL/`TimescaleTable.insert`:
  - `forecast` (two runs at different `run_ts`, 48 h each, `temp_bern`),
  - `forecast_meta` (matching `run_ts`, model name/version),
  - `bafu_flow` for the flow endpoint (needs `last_updated`, `location='2135'`).
- Drive the app with `httpx.AsyncClient(transport=ASGITransport(app=app))` **inside** the lifespan (`asgi-lifespan`'s `LifespanManager`,
  or `with TestClient(app)` from Starlette, which runs lifespan automatically; the latter needs no extra dependency and is sync-friendly). Pool and caches then live in `request.state` as in prod.

Scenarios (each a few lines):
- `GET /health` (also `HEAD`) → 200 `{"status": "OK", age}` with a recent seeded run; 500 `{"status": "NOK"}` when the newest run is older than
  `unhealthy_age_sec` (stale cache → DB fetch path) and when no run exists within `maximum_forecast_age` (`age=9999999`).
- `GET /config` (boilerplate router) → matches the settings.
- `GET /forecast/temperature` → 200, `format=column` default, `len(data.time) == default_horizon`, strictly increasing hourly times, `last_updated` = newest seeded `run_ts`,
  times in `Europe/Zurich` offset; `Cache-Control: public, max-age=…` and `Last-Modified` present.
- `format=row` → list of `{time, value}`; `model_info=true` → `{name, version}` from `forecast_meta`.
- `from=<between the two runs>` → returns the *older* run (the `DISTINCT ON (time) … ORDER BY run_ts DESC` logic); `from` in the future → 400;
  `horizon > maximum_horizon` → 400 or 422 (pydantic `le` fires first, pin whichever is real); `from` older than `maximum_forecast_age` → 200 with `last_updated: null` and empty data.
- `If-Modified-Since == Last-Modified` → 304 with `Cache-Control: no-cache`.
- **Server cache**: request twice, delete rows in between, second response still served (cache hit); `from=` request bypasses the cache.
  (The cache is process-global state → build the app fresh per test or reset `latest_caches`; in the lifespan they are recreated per app start, so a fixture that enters the lifespan per test is enough.)
- `GET /forecast/flow` with seeded `bafu_flow` → `model_info=true` returns `BAFU-Hochwasser` with the date as version.
- Invalid `city` → 422.

### Combined "pipeline" smoke test (optional, cheap once the above exist)

Run E2E-1's live run, then query E2E-2's `/forecast/temperature` on the same container and assert the values round-trip.
This is the real regression test for schema or timezone drift between writer and reader, and it is just ~15 lines on top of the two.

### Docker image smoke test (optional, CI only)

`docker build -f src/oraku-api/Dockerfile .` + run with the container's network + `curl /health`. Slow (minutes) and catches only packaging/uv-lock/entrypoint issues. Reasonable as a nightly/PR job, not in the default flow. The `Justfile` already has `build-*` recipes to reuse.

## Suggested rollout order

1. Tooling: add `pytest` (+`pytest-asyncio`), config in root `pyproject.toml`, `just test`. One trivial passing test to prove the wiring (including `--import-mode=importlib` and gotcha 2: `PROJECT_ROOT` in tmp).
2. `aare_train.evaluation` unit tests (biggest value, no infrastructure needed).
3. `LatestCache`/`client_caching`/`OrakuSettings` unit tests (quick wins).
4. Move service logic out of the `main.py` scripts into the packages (gotcha 9); `compile_data`, `predict`, `persist_forecast_file` + external source unit tests.
5. Testcontainers fixture + E2E 2 (API) – read-only code path, simplest to seed.
6. E2E 1 (inference + simulation) and the pipeline smoke test.
7. CI workflow. Docker smoke test only if packaging problems actually recur.

## Conventions

- Arrange numbers so the expected values are derivable by reading the test (constant offsets, sine with known period). No snapshots of floats unless `pytest.approx` with a tolerance is used.
- No sleeping; inject/freeze time. No network, ever (`respx` in strict mode, or a `pytest-socket`-style autouse guard, to make accidental real calls fail loudly).
- Don't mock darts. Use the tiny real naive models, they are fast and make the tests meaningful.
- When a test needs a DB, it is marked `e2e` and uses the shared container fixture; unit tests must never import the `oraku_api` app or touch `settings` (import-time side effects).
- Keep the whole default `just test` under ~30 s; e2e under ~2 min.
- Bug found → add the failing test first, then fix (the only "rule" worth enforcing).
