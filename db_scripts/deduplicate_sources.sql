-- One-time migration to store external forecasts (meteotest, bafu_flow) only once instead of for every run of the forecast
-- service. Which version was the current one for which run is stored in forecast_sources instead. No data is lost: the
-- rows a run stored are the ones in e.g. meteotest where meteotest.run_ts = forecast_sources.state (and same location).
--
-- 1. deploy the new forecast service and wait for a run; from then on, it only stores what changed
-- 2. run this script (once, a second time fails without changing anything). The service can't store anything and waits
--    in the meantime, reading is possible until the tables are swapped at the end. Needs free disk space for the new tables.
-- 3. deploy the new API, it needs forecast_sources to find the current flow forecast
-- 4. drop the old tables manually, see the end of this script

BEGIN;

SET LOCAL work_mem = '256MB';
SET LOCAL max_parallel_workers_per_gather = 4;
SET LOCAL enable_parallel_hash = off;  -- would need more shared memory than docker containers have by default
SET LOCAL enable_nestloop = off;  -- would look up every single run in every chunk

CREATE TABLE IF NOT EXISTS forecast_sources
(
    run_ts    timestamptz NOT NULL,
    source    text        NOT NULL,
    location  text        NOT NULL,
    state     timestamptz NOT NULL,
    PRIMARY KEY (run_ts, source, location)
);

-- no new runs while migrating (reading is still possible)
LOCK TABLE meteotest, bafu_flow, forecast_sources IN SHARE ROW EXCLUSIVE MODE;

-- 1. find the version for every run, i.e. the first of all the consecutive runs that got the exact same forecast.
-- the sum of the hashes doesn't depend on the order of the rows, so there's no need to sort everything.
-- not a temp table because those can't be read by parallel workers.
CREATE UNLOGGED TABLE source_versions AS
WITH hashed AS (
    SELECT 'meteotest' AS source, location, run_ts, count(*) AS n,
           sum(hash_record_extended(ROW(time, tt, ff, rr, dd, rh, ss, tt_error, ff_error, rad_error), 0)) AS hash
    FROM meteotest
    GROUP BY location, run_ts
    UNION ALL
    SELECT 'bafu_flow', location, run_ts, count(*),
           sum(hash_record_extended(ROW(time, last_updated, flow, flow_min, flow_max, flow_q25, flow_q75), 0))
    FROM bafu_flow
    GROUP BY location, run_ts
), compared AS (
    SELECT source, location, run_ts,
           (n, hash) IS DISTINCT FROM (lag(n) OVER w, lag(hash) OVER w) AS is_new
    FROM hashed
    WINDOW w AS (PARTITION BY source, location ORDER BY run_ts)
)
SELECT source, location, run_ts,
       max(run_ts) FILTER (WHERE is_new) OVER (PARTITION BY source, location ORDER BY run_ts) AS version
FROM compared;

ANALYZE source_versions;

-- 2. reference the version for all existing runs. the time of the latest measurements isn't known for them.
INSERT INTO forecast_sources (run_ts, source, location, state)
SELECT run_ts, source, location, version
FROM source_versions
ON CONFLICT (run_ts, source, location) DO NOTHING;

-- the new service might already have referenced something that's about to be removed
UPDATE forecast_sources f
SET state = v.version
FROM source_versions v
WHERE f.source = v.source
  AND f.location = v.location
  AND f.state = v.run_ts
  AND v.version <> v.run_ts;

-- 3. copy one of each version to new tables (much faster than deleting the others, and the space is actually freed)
CREATE TABLE meteotest_new (LIKE meteotest INCLUDING DEFAULTS);
SELECT create_hypertable('meteotest_new', by_range('time', INTERVAL '7 days'));

INSERT INTO meteotest_new
SELECT t.*
FROM meteotest t
JOIN source_versions v ON v.source = 'meteotest' AND v.location = t.location AND v.run_ts = t.run_ts
WHERE v.version = v.run_ts;

ALTER TABLE meteotest_new ADD PRIMARY KEY (run_ts, location, time);
ANALYZE meteotest_new;

CREATE TABLE bafu_flow_new (LIKE bafu_flow INCLUDING DEFAULTS);
SELECT create_hypertable('bafu_flow_new', by_range('time', INTERVAL '7 days'));

INSERT INTO bafu_flow_new
SELECT t.*
FROM bafu_flow t
JOIN source_versions v ON v.source = 'bafu_flow' AND v.location = t.location AND v.run_ts = t.run_ts
WHERE v.version = v.run_ts;

ALTER TABLE bafu_flow_new ADD PRIMARY KEY (run_ts, location, time);
ANALYZE bafu_flow_new;

-- 4. abort if anything is missing or different. the counting is not done in the DO block because it couldn't be parallel there.
CREATE UNLOGGED TABLE migration_errors AS
SELECT 'meteotest rows not migrated correctly' AS problem, count(*) AS n
FROM meteotest o
JOIN source_versions v ON v.source = 'meteotest' AND v.location = o.location AND v.run_ts = o.run_ts
LEFT JOIN meteotest_new n ON n.run_ts = v.version AND n.location = o.location AND n.time = o.time
WHERE n.run_ts IS NULL
   OR (n.tt, n.ff, n.rr, n.dd, n.rh, n.ss, n.tt_error, n.ff_error, n.rad_error)
      IS DISTINCT FROM
      (o.tt, o.ff, o.rr, o.dd, o.rh, o.ss, o.tt_error, o.ff_error, o.rad_error)
UNION ALL
SELECT 'bafu_flow rows not migrated correctly' AS problem, count(*) AS n
FROM bafu_flow o
JOIN source_versions v ON v.source = 'bafu_flow' AND v.location = o.location AND v.run_ts = o.run_ts
LEFT JOIN bafu_flow_new n ON n.run_ts = v.version AND n.location = o.location AND n.time = o.time
WHERE n.run_ts IS NULL
   OR (n.last_updated, n.flow, n.flow_min, n.flow_max, n.flow_q25, n.flow_q75)
      IS DISTINCT FROM
      (o.last_updated, o.flow, o.flow_min, o.flow_max, o.flow_q25, o.flow_q75)
UNION ALL
SELECT 'references to a version that does not exist', count(*)
FROM forecast_sources f
WHERE (f.source = 'meteotest'
       AND NOT EXISTS (SELECT FROM meteotest_new n WHERE n.run_ts = f.state AND n.location = f.location))
   OR (f.source = 'bafu_flow'
       AND NOT EXISTS (SELECT FROM bafu_flow_new n WHERE n.run_ts = f.state AND n.location = f.location));

DO $$
DECLARE
    problems text;
BEGIN
    SELECT string_agg(n || ' ' || problem, ', ') INTO problems FROM migration_errors WHERE n > 0;

    IF problems IS NOT NULL THEN
        RAISE EXCEPTION 'Migration failed: %', problems;
    END IF;
END;
$$;

DROP TABLE source_versions, migration_errors;

-- 5. swap the tables
ALTER TABLE meteotest RENAME TO meteotest_old;
ALTER TABLE meteotest_old RENAME CONSTRAINT meteotest_pkey TO meteotest_old_pkey;
ALTER INDEX meteotest_time_idx RENAME TO meteotest_old_time_idx;
ALTER TABLE meteotest_new RENAME TO meteotest;
ALTER TABLE meteotest RENAME CONSTRAINT meteotest_new_pkey TO meteotest_pkey;
ALTER INDEX meteotest_new_time_idx RENAME TO meteotest_time_idx;

ALTER TABLE bafu_flow RENAME TO bafu_flow_old;
ALTER TABLE bafu_flow_old RENAME CONSTRAINT bafu_flow_pkey TO bafu_flow_old_pkey;
ALTER INDEX bafu_flow_time_idx RENAME TO bafu_flow_old_time_idx;
ALTER TABLE bafu_flow_new RENAME TO bafu_flow;
ALTER TABLE bafu_flow RENAME CONSTRAINT bafu_flow_new_pkey TO bafu_flow_pkey;
ALTER INDEX bafu_flow_new_time_idx RENAME TO bafu_flow_time_idx;

COMMIT;

ANALYZE forecast_sources;

-- Manual steps after deployment:

-- Once everything works:
-- DROP TABLE meteotest_old;
-- DROP TABLE bafu_flow_old;
