# Backup

Backups are handled by the dokku instance, this is only about manually getting the data
just to be sure or to analyze it locally. See also the `scripts/pull_db.py` script.

## Manual backup / data extraction

Enter dokku shell

```bash
ssh -t "dokku@$DOKKU_HOST" shell
```

Temporarily expose database and note port

```
postgres:expose aare-oraku-forecast
```

Grab db password for example from

```
config:get aare-oraku-forecast ORAKU_CONNECTION_STRING
```

In another terminal on the host, use psql and/or pg_dump to get the data.
Must adjust port and user here and provide password when prompted.

```bash
pg_dump -h "$DOKKU_HOST" -p port -U user -d aare_oraku_forecast -Fc -Z 9 -f aare_oraku_forecast.dump
```

```bash
psql -h "$DOKKU_HOST" -p port -U user -d aare_oraku_forecast
```

When working with \copy and timescaledb don't forget to use a subquery and not just a table name.
```
\copy (select * from forecast_temp) to 'forecast_temp.csv' with csv header
```

Don't forget to unexpose the postgres database again before closing the dokku shell!

```bash
postgres:unexpose aare-oraku-forecast
```