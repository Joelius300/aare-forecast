# Adding a location

> This was mostly AI generated during implementation. It's correct and seems comprehensive, but wording is sloppy and some parts are redundant I believe. Will revisit when actually adding more locations.

Checklist for forecasting the water temperature of another city. `xyz` is its lowercase alias, e.g. `thun`. Thun was the
first one after Bern, so [notebook 34](../notebooks/34_multi-location.py) is a good example for the data and evaluation parts.
Background and open tasks are in [#21](https://github.com/Joelius300/aare-forecast/issues/21).

## 1. Is there enough data?

- [ ] Water temperature (hydro) since when? With the current split, everything before 2019-02 is for training. Interlaken,
      Brienz and Biel only start in 2018-03, so they have less than one year.
- [ ] Is there a weather station (smn) close by that measures everything the model needs, and since when?
- [ ] Does Meteotest have a forecast for it? Hagneck has none, only `BIELERSEE` is close.

## 2. Register it

- [ ] `LOC_ALIAS` and its ids in `constants.py`. All aare.guru cities are already there.
- [ ] `UPSTREAM_LOCATIONS`, but only if there is no lake in between. Otherwise leave it out and the feature gets masked.
- [ ] `METEOTEST_LOCATIONS` (our name to theirs).
- [ ] `SourceRegistry` in the forecast service: is the location actually fetched, from Meteotest and BAFU (flow)? Do this early, because forecasts are only archived from then on.

## 3. Cleanup

**Nothing warns you if this is missing**: without a `temp_xyz` section in `params.yaml` there is no outlier removal and no
interpolation. Don't just copy the values from another city, look at the data first:

- [ ] Plot the entire raw series, then zoom in on everything odd. Compare it with a neighbouring station and the air
      temperature: if only one of them jumps, it's probably the sensor.
- [ ] `low_cutoff` / `high_cutoff`: look at the lowest and highest values of every year. What's still plausible?
- [ ] `diff_threshold`: count the hourly changes above a few candidates **per year**. Many in some years and almost none in
      others means sensor faults (Thun). A similar number every year, e.g. in spring, is probably real, so set it higher.
- [ ] Constant values (also exactly 0) and long faulty periods. The outlier detection misses those, so remove them by hand in
      `WaterTemp.cleanup`.
- [ ] Offsets: does the mean difference to the neighbouring station change between years? Thun is about 1 °C off in 2020
      and 2021. If you can't correct it, at least write it down, because it also affects the evaluation.
- [ ] `interpolate`: hide some known values and compare the methods. Cubic works for Bern, but overshoots for Thun.
- [ ] Plot raw against cleaned, and check how much is missing per year and whether real peaks in summer were removed.
- [ ] Other features: `tt` and `ss` have defaults for all locations, `flow` too, but its `low_cutoff` of 30 m³/s is too high
      for Interlaken and Brienz. Fixes for single periods in the `Flow` and `Wind` classes only apply to Bern.

## 4. Train and evaluate

- [ ] Add it to `general.locations` in `params.yaml` (not as the first one, that's the default) and its outputs (`LOCF-xyz`
      etc.) to the baseline stages in `dvc.yaml`. Then run `just repro`, and `dvc push` when you push.
- [ ] Before training, see how well the current model transfers: `uv run scripts/eval.py CHRONOS2-global --locations xyz`
- [ ] Train the global model with all locations (`scripts/train.py ... --locations bern thun xyz`), with more than one seed.
- [ ] Compare it on the validation data with the baselines, the linear model and a model for only this location. Look at the
      first 12 hours separately too, and at whether **the other cities got worse**.
- [ ] Only use the test data for the final model.

## 5. Test the service and API locally

- [ ] Run `just forecast --force` and `just api`. Is `status` in `forecast_meta` `success`, and are there 96 rows for every city?
- [ ] Do the values fit the latest measurements, i.e. is there no jump at the start of the forecast?
- [ ] Add it to `available_cities` in `oraku_settings.py`. The list is used for temperature **and** flow, and there is no BAFU flow forecast for Brienz (= must change that once Brienz is added).
- [ ] Check `/health` and both forecast endpoints with `?city=xyz`.
- [ ] Do the same with docker (`just forecast-docker`, `just api-docker`).

## 6. Deploy and monitor

- [ ] Order: model and forecast service, wait for a run, then the API. Otherwise its health check fails, see
      [deployment.md](deployment.md#adding-a-city).
- [ ] `ORAKU_FIELDS` of influx2pg: add `hydro/temperature:first_1h@xyz` (and flow etc.), otherwise there are no measurements to
      compare the forecasts with.
- [ ] The error tables (`accuracy_views.sql`, `peak_error.sql`) include every location with forecasts and mirrored measurements, so
      nothing to change there. Check that the new one shows up in both.
- [ ] Grafana: check that the dashboards and alerts separate or filter by location.
- [ ] After a few weeks, compare the live accuracy with the evaluation. That one used measured weather, so expect it to be worse.

## 7. Docs

- [ ] [models.md](models.md): new version with its locations and accuracy per city
- [ ] Landing page of the API (`static/index.html`): cities and accuracy
- [ ] Evaluation report (`reports/model-eval.py`)
- [ ] This checklist, if something was missing or is outdated
