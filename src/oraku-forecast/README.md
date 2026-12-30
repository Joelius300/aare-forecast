# Oraku forecast service

Scheduled service responsible for creating forecasts using a trained model and storing them in a database.

A model can forecast multiple locations (see `locations` in its json). They are independent of each other: if one of them
fails, the others are still stored and the run gets the status `partial` in `forecast_meta`, with the reason in `error`.

## Running locally

Make sure a local database is running, i.e. run `docker compose up` in the project root.

### Directly in venv

```bash
just forecast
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
