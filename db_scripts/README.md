# Manual db scripts

Collection of useful or required db scripts that don't fit into the code.
There is no migration framework, one-time migrations are just scripts too:

- `migrate_forecast_temp.sql`: moves the data from `forecast` to `forecast_temp`. See the comments in the
  script for the order of deployment. Not needed for new databases.
