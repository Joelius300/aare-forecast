-- Accuracy of the forecasted daily temperature peak, from the perspective of someone looking at the forecast at a
-- specific time of day (06:30, 09:30, 12:30, 15:30). Used by grafana-peak-accuracy-dashboard.json.
--
-- Definitions:
-- - day        = calendar day in Europe/Zurich
-- - peak       = highest hourly temperature of the day; if it's reached multiple times, the first one counts
--                (same as in peak_accuracy.sql, see also notebook 30)
-- - look time  = when the person looks at the forecast. They see the latest run started before that. If that run is
--                older than 3 hours (outage), the day is skipped for this look time.
-- - ignored    = days where the actual or the forecasted peak is before the look time (nothing left to forecast)

-- 1. create error table. One row per day and look time, so tiny; no need for a hypertable or compression.
CREATE TABLE forecast_peak_error (
    day                 date NOT NULL,
    look_time           time NOT NULL,  -- local time (Europe/Zurich)
    location            text NOT NULL,
    run_ts              timestamptz NOT NULL,  -- the run that was visible at look_time
    forecast_peak_time  timestamptz NOT NULL,
    forecast_peak_temp  float NOT NULL,
    actual_peak_time    timestamptz NOT NULL,
    actual_peak_temp    float NOT NULL,
    temp_err            float NOT NULL,  -- absolute, in °C
    time_err            float NOT NULL,  -- absolute, in hours

    PRIMARY KEY (location, look_time, day)
);

-- 2. create procedure to calculate the peak errors of all finished days within the lookback, for all locations that have
-- forecasts and measurements in mirror_hydro (see ORAKU_FIELDS of influx2pg)
CREATE OR REPLACE PROCEDURE refresh_forecast_peak_error(job_id INT DEFAULT NULL, config JSONB DEFAULT NULL)
LANGUAGE plpgsql
AS $$
DECLARE
    tz constant text := 'Europe/Zurich';
    look_times constant time[] := ARRAY['06:30', '09:30', '12:30', '15:30'];
    max_run_age constant interval := interval '3 hours';
    max_missing_hours constant int := 2;  -- skip days with more missing measurements, their peak isn't reliable
    lookback interval;
    first_day date;
    today date;
BEGIN
    -- Read lookback interval from config JSON
    lookback := COALESCE(
        (config->>'lookback')::interval,
        interval '7 days'
    );
    -- always process entire local days; today is excluded because its actual peak isn't final yet
    first_day := ((now() - lookback) AT TIME ZONE tz)::date;
    today := (now() AT TIME ZONE tz)::date;

    -- the scheduled job and a manual call could overlap; run them one after the other (reading is still possible)
    LOCK TABLE forecast_peak_error IN SHARE ROW EXCLUSIVE MODE;

    -- delete and re-insert instead of upserting, because late measurements can also cause a day to become ignored
    DELETE FROM forecast_peak_error e
    WHERE e.day >= first_day;

    INSERT INTO forecast_peak_error (
        day,
        look_time,
        location,
        run_ts,
        forecast_peak_time,
        forecast_peak_temp,
        actual_peak_time,
        actual_peak_temp,
        temp_err,
        time_err
    )
    WITH days AS (
        SELECT
            d::date AS day,
            d AT TIME ZONE tz AS day_start,
            (d + interval '1 day') AT TIME ZONE tz AS day_end
        FROM generate_series(first_day::timestamp, today - interval '1 day', interval '1 day') AS d
    ),
    actual_peaks AS (
        SELECT
            d.day,
            d.day_start,
            d.day_end,
            a.location,
            (array_agg(a.time ORDER BY a.temperature DESC, a.time))[1] AS peak_time,
            max(a.temperature) AS peak_temp
        FROM days d
        INNER JOIN mirror_hydro a
            ON a.time >= d.day_start
           AND a.time < d.day_end
        WHERE a.temperature IS NOT NULL
          AND a.time >= first_day::timestamp AT TIME ZONE tz  -- redundant, but allows excluding chunks
        GROUP BY d.day, d.day_start, d.day_end, a.location
        -- days have 23 or 25 hours when switching to/from daylight saving time
        HAVING count(*) >= extract(epoch FROM d.day_end - d.day_start) / 3600 - max_missing_hours
    )
    SELECT
        a.day,
        l.look_time,
        a.location,
        r.run_ts,
        f.peak_time,
        f.peak_temp,
        a.peak_time,
        a.peak_temp,
        abs(f.peak_temp - a.peak_temp) AS temp_err,
        abs(extract(epoch FROM f.peak_time - a.peak_time)) / 3600 AS time_err
    FROM actual_peaks a
    CROSS JOIN unnest(look_times) AS l(look_time)
    CROSS JOIN LATERAL (
        SELECT (a.day + l.look_time) AT TIME ZONE tz AS look_ts
    ) AS look
    -- latest run that was available at look time
    CROSS JOIN LATERAL (
        SELECT fc.run_ts
        FROM forecast_temp fc
        WHERE fc.location = a.location
          AND fc.run_ts <= look.look_ts
          AND fc.run_ts > look.look_ts - max_run_age
          AND fc.time >= a.day_start
          AND fc.time < a.day_end
        ORDER BY fc.run_ts DESC
        LIMIT 1
    ) AS r
    -- peak of that day according to that run
    CROSS JOIN LATERAL (
        SELECT fc.time AS peak_time, fc.temp AS peak_temp
        FROM forecast_temp fc
        WHERE fc.location = a.location
          AND fc.run_ts = r.run_ts
          AND fc.time >= a.day_start
          AND fc.time < a.day_end
        ORDER BY fc.temp DESC, fc.time
        LIMIT 1
    ) AS f
    WHERE a.peak_time >= look.look_ts
      AND f.peak_time >= look.look_ts;
END;
$$;

-- 3. schedule job to automatically refresh errors. Only finished days are considered, so hourly is more than enough.
SELECT add_job(
    'refresh_forecast_peak_error',
    schedule_interval => interval '1 hour',
    initial_start => now(),
    config => jsonb_build_object(
        'lookback', '7 days'
    )
);

-- 4. run once with all data
CALL refresh_forecast_peak_error(config => jsonb_build_object(
    'lookback', (now() - '2026-01-01T00:00:00')::text
));

-- 5. Query it like so. Always filter or group by location, otherwise the errors of all locations are mixed.
SELECT
    location,
    look_time,
    count(*) AS days,
    percentile_cont(0.5) within group (order by temp_err) as "temp_err_p50",
    percentile_cont(0.8) within group (order by temp_err) as "temp_err_p80",
    percentile_cont(0.95) within group (order by temp_err) as "temp_err_p95",
    percentile_cont(0.5) within group (order by time_err) as "time_err_p50",
    percentile_cont(0.8) within group (order by time_err) as "time_err_p80",
    percentile_cont(0.95) within group (order by time_err) as "time_err_p95"
FROM forecast_peak_error
GROUP BY location, look_time
ORDER BY location, look_time;
