WITH forecast_days AS (
  SELECT
    time_bucket(
      '1 day',
      time,
      timezone := 'Europe/Zurich'
    ) AS day,
    run_ts,
    time,
    -- prepare for forecast having a more generic layout with a location column
    temp_bern as temp,
    'BERN' as location
  FROM forecast
),
ranked AS (
  SELECT
    day,
    run_ts,
    location,
    time,
    temp,
    MAX(temp) OVER (
      PARTITION BY run_ts, location, day
    ) AS peak_temp
  FROM forecast_days
)
-- TODO after doing notebook 30, check if you could get first, median and last time of peak (i.e. where > max-0.05)?
SELECT DISTINCT ON (run_ts, location, day)
  run_ts,
  location,
  day,
  temp AS peak_temp,
  time AS peak_time
FROM ranked
WHERE ranked.temp = ranked.peak_temp
ORDER BY
  run_ts,
  location,
  day,
  time
LIMIT 100;
