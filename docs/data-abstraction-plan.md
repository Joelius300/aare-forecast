# Data abstraction plan

## Problem

- `FieldRequest` lives in `aare-influx`, so every feature depends on the Influx package.
- `FeatureSet` (training/eval) and `get_inference_data` (inference) construct `RemoteExistenzStore()` directly (the two `TODO decouple` sites).
- Future covariates are routed by `MEAS_TRANS` (`smn -> meteotest`) and the past/future splice is hard-wired in `_fetch_future`, so training and simulation can't reuse it.
- Simulation reads covariates from the `meteotest` table but everything else from live Influx without any as-of cut-off, so inputs differ from the original live run.
- Simulation loads every registered source's table, even those the model doesn't use.

## Design

Four small concepts: **logical sources** (named roles), **`DataSource`** (sync protocol), **`Input`** (what a feature declares), and **a wiring dict** (role name -> concrete source) chosen per entry point.

### 1. `FieldRequest` moves into `aare` (core)

Pure move. It stays a pure identity of a variable (`smn/tt:mean_1h@bern`), with no source information. `aare-influx` depends on `aare`; features don't know about Influx any more. `FieldRequest.name` and its accepted collision risk are unchanged.

### 2. `DataSource` protocol (in `aare`, sync)

```python
class DataSource(Protocol):
    def query(self, period: Period, fields: Sequence[FieldRequest], as_of: datetime | None = None) -> pd.DataFrame: ...
```

Returns a `TIME` column plus one column per `field.name`. `as_of=None` means "latest available" (inference). When set, a source returns only what would have been known at `as_of`.

### 3. Logical sources and `Input`

Features no longer say "Influx"; they say which **logical source** each input comes from:

```python
@dataclass(frozen=True)
class Input:
    field: FieldRequest
    source: str   # logical source name
```

The names describe the content, not where it comes from:

```python
Input(tt_bern, "measured")                # observations only: targets, past covariates
Input(tt_bern, "forecast")                # forecasts only, including earlier runs for the past
Input(tt_bern, "measured_then_forecast")  # observations for the past, forecast for the future (current setup)
```

`Feature.required_fields` becomes `Feature.inputs: list[Input]`. `cleanup()` / `transform()` / `make()` are **unchanged**, since the framework hands each feature a single DataFrame with the usual `field.name` columns (see step 5).

### 4. Wiring: logical source -> concrete `DataSource`, per entry point

Splicing past and future is itself a `DataSource`, so neither features nor the assembly code know about it:

```python
class SplicedSource:  # implements DataSource
    def __init__(self, past: DataSource, future: DataSource, split_at: datetime): ...
    # query(): rows < split_at from `past`, rows >= split_at from `future`; `as_of` is passed to both
```

```python
# live inference (oraku-forecast/main.py), built once per run
meteotest = ForecastTableSource(pool, "meteotest")
sources = {
    "measured": influx_store,
    "forecast": meteotest,
    "measured_then_forecast": SplicedSource(past=influx_store, future=meteotest, split_at=run_ts),
}
```

- This is how inference swaps individual sources independently from training: same logical names, different concrete sources.
- An entry point only has to wire the names its model uses (see section 6).
- Model metadata stores the set of logical source names the model's features need (replacing nothing; just added). On load, the entry point checks that its wiring provides each of them and fails early otherwise. This catches a missing name, not a name wired to the wrong source.
- No registry or config-file loading. Wiring is a few lines of code per entry point. A `build_sources(...)` helper per entry point is fine.

### 5. Fetch and assemble (one shared function in `aare-train` or `aare`)

```python
def fetch_inputs(features, sources, period, as_of=None) -> dict[str, DataFrame]:
    # group all inputs by logical source -> one query() per source (Influx is hit once for all its fields)

def feature_frame(feature, frames) -> DataFrame:
    # take each input's column from frames[input.source]
```

- Frames are namespaced per logical source, so `tt_bern` from "measured" and `tt_bern` from "forecast" never collide, even in the same model.
  Features stay unique though and must specify which logical source their
  fields come from.
- `FeatureSet` and `get_inference_data` both call these two functions, so training, eval, simulation and inference share one path. This replaces `_fetch_future`, `_fetch_target`, `_pull_influx` and `FeatureSet._fetch_all`.
- Periods may differ per logical source (inference: "measured" = `[run_ts - lag, run_ts]`, the two forecast names = `[run_ts - lag, run_ts + horizon]`), so `period` can be a dict keyed by logical source.
- The run_ts of archived forecasts only matters inside the source (resolved via `as_of`/`agg` at retrieval, then dropped).

### 6. Two supported shapes of a future covariate

**A: perfect forecast training (current behaviour).** One feature, `Input(tt, "measured_then_forecast")`. Training uses only measurements; inference takes measurements before `run_ts` and the forecast from `run_ts` on.

```python
# training
sources = {"measured": influx_store, "measured_then_forecast": influx_store}
# inference
sources = {"measured": influx_store,
           "measured_then_forecast": SplicedSource(past=influx_store, future=meteotest, split_at=run_ts)}
```

**B: training on measurements and archived forecasts (new possibility).** Two features: a past covariate `Input(tt, "measured")` and a future covariate `Input(tt, "forecast")`. The model sees the same two kinds of data in training and inference, and nothing is spliced.

```python
# training
sources = {"measured": influx_store, "forecast": ParquetSource("archive/meteotest.parquet")}
# inference
sources = {"measured": influx_store, "forecast": ForecastTableSource(pool, "meteotest")}
```

- Register A and B as separate feature names in `FEATURES` (e.g. `tt_bern` vs `tt_bern_fc`), so you can switch between them in `params.yaml`. A model using both needs all the names they use.
- B's past covariate is currently rejected by `_assert_no_past` in inference; it then works naturally because the "measured" frame is fetched like any other.
- At inference, B's past part of the forecast window needs *earlier* forecast runs, which are already in the Timescale table (every live run is inserted by `load_external_data`). So read the forecast via `ForecastTableSource` after the new run is inserted, with `as_of = run_ts`. This is the same code path as simulation.
- B's training series is flattened from overlapping runs (section 8), so its lead times are not the same as at inference, where the future part comes from one run.
- A cannot train on archived forecasts: each training window has its own "now", so there is no single `split_at` (would need to fetch and prepare data completely differently). Use B for that.

### 7. `as_of` and ingestion delays (measurement sources)

- `as_of` is **unset at inference** (latest data) and **set in simulation and training/eval**.
- A measurement source (Influx wrapper now, archive later) holds a per-variable ingestion-delay mapping, plain dict keyed by `(measurement, field)`, e.g. `{("smn", "tt"): 10min, ("hydro", "temperature"): 20min}`. It must also allow for a default ingestion delay for the entire source or an entire measurement (hierarchical). A point at `T` is returned only if `as_of >= T + delay`. **The filter must run before aggregation/downsampling**, so for Influx it is pushed into the per-field Flux query: after `getField(...)` and before `aggregateWindow`, add `|> filter(fn: (r) => r._time <= <as_of - delay>)`. Delay is per field, which the existing one-pipeline-per-field query builder allows. Consequence: with a mid-bucket `as_of`, the last aggregated bucket is built from partial data, like in live inference; the existing trailing-point `resample` handling stays the same for both.
- Forecast sources (`ParquetSource`, `ForecastTableSource`) use `as_of` to only consider forecast runs with `run_ts <= as_of`.
- Simulation then no longer sees influx data that wasn't available at the simulated `run_ts`, which is the input drift documented in `main.py`.

### 8. Aggregating overlapping historical forecasts (kept minimal)

Archived forecasts are long-form `(run_ts, time, value)` with overlapping runs. `ParquetSource` / `ForecastTableSource` take an `agg` callable `(long_df, as_of) -> series per time`, defaulting to "latest run with `run_ts <= as_of`". A couple of one-liner variants (`latest_run_before(hours)`, `mean_of_runs(n)`, `fixed_lead(hours)`) could be added later in one file. Nothing more is built now.

### 9. Lazy fetching in simulation

The needed logical sources are just `{inp.source for f in features for inp in f.inputs}`. Only those are built and queried. A `SplicedSource` depends on `run_ts`, so simulation builds it per simulated run. Production keeps fetching and archiving every external source; that step is independent of model inputs.

### 10. Cleanup that falls out of this

- Delete `external_sources/translations.py` (`MEAS_TRANS`).
- Remove both `TODO decouple` sites.
- `external_data: dict[str, DataFrame]` + `get_inference_data` merge into `fetch_inputs` + `feature_frame`.
- Revisit `AareDataset` (deprecated): delete if nothing uses it, but notebooks must keep working too if possible.

## Phases

1. **Move `FieldRequest` to `aare`.** Pure refactor of imports (features, `aare-influx`, `oraku-influx2pg`, `compile_data`).
2. **Protocol, `Input`, `fetch_inputs` / `feature_frame`, injection.** All features declare `Input(..., "measured")` (future covariates switch name in step 3); `FeatureSet` takes `sources`; behaviour unchanged. Removes the `FeatureSet` TODO.
3. **`SplicedSource` + inference port.** Add `SplicedSource`, move future covariates to `"measured_then_forecast"`, port `get_inference_data` onto the shared functions, wrap the Meteotest table as `ForecastTableSource`, delete `MEAS_TRANS` and `_fetch_future`. Removes the `compile_data` TODO. Add lazy simulation fetch.
4. **`as_of` + ingestion delays** on the Influx wrapper; simulation passes `as_of=run_ts`.
5. **`ParquetSource` + `agg` strategies**, plus the Chronos-style feature variants (shape B) and a training script wiring for them.
6. **Archive source** for measurements (reuses the ingestion-delay mapping from step 4).

## Decided from review

- Sync interface.
- As-of is approximated via per-variable ingestion delay; `as_of` set in training/simulation, unset at inference.
- `agg_fn` / `freq` stay on `FieldRequest`; naming collisions are accepted by design.
- Per-individual-source swapping between training and inference; breaking changes OK.
- Flattening overlapping forecasts is a pluggable `agg` callable, not a big investment.
- Splicing is a `DataSource` (`SplicedSource`), not a property of `Input`. It is wired only at inference/simulation; training wires the same name to one source, explicitly.
- `as_of` may optionally be set in training/eval too (it only trims the tail, mirroring the real-time ingestion delay at inference); default unset, controlled by a parameter.
- As-of filtering happens before aggregation (see section 7).
