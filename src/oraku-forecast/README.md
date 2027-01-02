# Oraku forecast service

Scheduled service responsible for creating forecasts using a trained model and storing them in a database.

A model can forecast multiple locations (see `locations` in its json). They are independent of each other: if one of them
fails, the others are still stored and the run gets the status `partial` in `forecast_meta`, with the reason in `error`.

## When is a forecast made?

The service is started every few minutes (see `deploy/app.json`), but only makes a forecast if there is something new:

1. Fetch the external sources (Meteotest, BAFU) and check the time of the latest measurements in influx that the model needs.
2. Store the external forecasts of every location that changed. They are always stored as a whole, with the `run_ts` of the
   run that first got them.
3. Compare the state of the sources and locations that the model uses with the last run that made a forecast (with the same
   model, horizon and service version). If none of them changed, stop without loading the model.
4. Make the forecast and store the state of all sources in `forecast_sources`, one row per run, source and location. This
   includes the ones the model doesn't use for completeness and option to faithfully simulate forecasts later.

So `meteotest` and `bafu_flow` can contain a `run_ts` without a forecast, if only something changed that the model doesn't use.
Measurements are checked per variable, but Meteotest only per location, because all its variables change together as far as the data shows.

What `state` means depends on the source:

- `meteotest` and `bafu_flow`: the `run_ts` in the table of the same name.
- Measurements from influx, e.g. `hydro/temperature:first_1h`: the time of the latest one that has an influence on the hourly value. Most of
  the measurements (every 10 minutes) don't, so they don't trigger a forecast either.

For example, to get the weather forecasts that a run used:

```sql
SELECT m.*
FROM forecast_sources s
JOIN meteotest m ON m.run_ts = s.state AND m.location = s.location
WHERE s.source = 'meteotest' AND s.run_ts = '...'
```

A source that can't be fetched doesn't trigger anything. If a forecast fails, the next run tries again. If it only fails for
some locations (`partial`), the next try is when something changes.

## Running locally

Make sure a local database is running, i.e. run `docker compose up` in the project root.

### Directly in venv

```bash
just forecast          # only makes a forecast if there is new data
just forecast --force  # always makes one
```

### In docker

Make sure to build the image first with

```bash
just build-service
```

Then copy the model you want to `model_mount` and start the container.

Linux:

```bash
docker run -e ORAKU_CONNECTION_STRING="host=172.17.0.1 dbname=aare_oraku user=postgres password=password" -e ORAKU_LOGGING_LEVEL=DEBUG -e ORAKU_MODEL_PATH="/models/CHRONOS2-global/CHRONOS2-global.json" --mount type=bind,src=$PWD/model_mount,dst=/models aare-oraku-forecast:latest
```

<https://stackoverflow.com/questions/48546124/what-is-the-linux-equivalent-of-host-docker-internal>

Windows:

```bash
docker run -e ORAKU_CONNECTION_STRING="host=host.docker.internal dbname=aare_oraku user=postgres password=password" -e ORAKU_LOGGING_LEVEL=DEBUG -e ORAKU_MODEL_PATH="/models/CHRONOS2-global/CHRONOS2-global.json" --mount type=bind,src=$PWD/model_mount,dst=/models aare-oraku-forecast:latest
```
