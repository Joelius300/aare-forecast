-- One-time migration from the forecast table (one column per variable and location, i.e. temp_bern) to
-- forecast_temp (location as a field).
--
-- 1. run this script; the old services keep working because the forecast table is not changed
-- 2. deploy the new forecast service and API
-- 3. run this script again to also copy the runs made by the old service in the meantime (it can be run any number of times)
-- 4. recreate the error tables and drop the old table manually, see the end of this script

BEGIN;

-- no new forecasts while migrating (reading is still possible)
LOCK TABLE forecast IN SHARE MODE;

-- 1. create new table, must be identical to ForecastTable in the forecast service
CREATE TABLE IF NOT EXISTS forecast_temp
(
    run_ts   timestamptz NOT NULL,
    time     timestamptz NOT NULL,
    location text        NOT NULL,
    temp     real        NOT NULL,
    PRIMARY KEY (run_ts, location, time)
);

SELECT create_hypertable('forecast_temp', by_range('time', INTERVAL '7 days'), if_not_exists => TRUE);

-- 2. copy data
INSERT INTO forecast_temp (run_ts, time, location, temp)
SELECT run_ts, time, 'BERN', temp_bern
FROM forecast
ON CONFLICT (run_ts, location, time) DO NOTHING;

-- 3. abort if anything is missing or different
DO $$
DECLARE
    bad bigint;
BEGIN
    SELECT count(*) INTO bad
    FROM forecast f
    LEFT JOIN forecast_temp t
        ON t.run_ts = f.run_ts
       AND t.time = f.time
       AND t.location = 'BERN'
    WHERE t.temp IS DISTINCT FROM f.temp_bern;

    IF bad > 0 THEN
        RAISE EXCEPTION '% forecast rows were not migrated correctly', bad;
    END IF;
END;
$$;

COMMIT;

ANALYZE forecast_temp;

-- Manual steps after deployment:

-- Recreate the error tables from the new table: run this to drop them including their procedures and jobs, then run
-- steps 1-4 of both accuracy_views.sql and peak_error.sql (includes calculating all errors since 2026-01-01).
-- SELECT delete_job(job_id) FROM timescaledb_information.jobs
-- WHERE proc_name IN ('refresh_forecast_temp_error', 'refresh_forecast_peak_error');
-- DROP PROCEDURE refresh_forecast_temp_error, refresh_forecast_peak_error;
-- DROP TABLE forecast_temp_error;
-- DROP TABLE forecast_peak_error;

-- Once nothing uses the old table anymore, e.g. grafana (fails if there are any views left that depend on it):
-- DROP TABLE forecast;
