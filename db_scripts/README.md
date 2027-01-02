# Manual db scripts

Collection of useful or required db scripts that don't fit into the code.
There is no migration framework, one-time migrations are just scripts too:

- `migrate_forecast_temp.sql`: moves the data from `forecast` to `forecast_temp`. See the comments in the
  script for the order of deployment. Not needed for new databases.
- `deduplicate_sources.sql`: stores the external forecasts (`meteotest`, `bafu_flow`) only once instead of for every run, and
  adds the references to them (`forecast_sources`). See the comments in the script for the order of deployment. Not needed for
  new databases.
- `accuracy_views.sql` and `peak_error.sql`: errors of the forecasts for all locations. If the tables were created before they
  supported multiple locations, recreate them as described at the end of `migrate_forecast_temp.sql`. Everything in them is
  calculated from other tables.
