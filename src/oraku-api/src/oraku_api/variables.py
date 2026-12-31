# keys are external names exposed via api for all forecasted variables that can be requested.
# values are the internal names used for table names, features, etc.
VARIABLES_EXT2INT = {
    "temperature": "temp",
    "flow": "flow",
    # e.g. air_temperature = tt
}

# quantiles returned in addition to the median by (internal) variable: bounds of the 50% and 80% confidence bands.
# must be stored by the forecast service (see --quantiles) and have matching fields in the DTOs (e.g. value_q25).
VARIABLE_QUANTILES = {
    "temp": (0.1, 0.25, 0.75, 0.9),
}

VARIABLES_EXTERNAL = tuple(VARIABLES_EXT2INT.keys())
VARIABLES_INTERNAL = tuple(VARIABLES_EXT2INT.values())
