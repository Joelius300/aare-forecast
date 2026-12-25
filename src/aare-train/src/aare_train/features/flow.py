import pandas as pd

from aare.constants import LOC_BERN
from aare_train.features.base.single_field_feature import SingleFieldFeature
from aare_train.preparation import remove_period
from aare.data_source import MEASURED_THEN_FORECAST, Input
from aare.field_request import FieldRequest


class Flow(SingleFieldFeature):
    # Flow (hydro) can currently only be used as a past covariate (or target) during inference, NOT as a future covariate.
    #
    # All forecasts are read from a single source, Meteotest, which only covers meteorological variables. Flow needs a
    # hydrological forecast instead. We already archive one from BAFU on every run, but it's not available as model input.
    # To use flow as a future covariate (flow_bern or flow_bern_fc), the following would be needed:
    # - Forecasts have to come from a different source (at least) depending on the measurement: hydro from BAFU, smn from Meteotest.
    # - Our locations have to be mapped to the ones in the BAFU forecasts. E.g. there is no flow forecast for Brienz.
    # - A run must fail if the BAFU forecast is needed but couldn't be fetched (also if it's just the needed location),
    #   otherwise an outdated forecast could be used without noticing. Models that don't need it shouldn't be affected.
    # - The BAFU forecast has to reach far enough. It's usually only updated once per day, so it must cover the horizon
    #   plus its own age.
    # - Training on flow_bern_fc also requires an export of the archived BAFU forecasts. Training on flow_bern doesn't,
    #   because it only uses measurements (perfect forecast), so it already works and only fails during inference.

    NAME = "flow"

    def __init__(self, loc: str | int, source: str = MEASURED_THEN_FORECAST):
        super().__init__(self.loc_name(loc, source), Input(FieldRequest("hydro", "flow", "1h", "first", loc), source))

    def _remove_faulty_periods(self, df: pd.DataFrame) -> pd.DataFrame:
        # the periods below are for just for bern. once we want flow from other locations, rethink this.
        if self.field.location != str(LOC_BERN):
            return df

        df = df.copy()

        # seems to be the only part where the cleanup fails and interpolation makes everything worse
        remove_period(df, "23.05.2015T12:00:00Z", "26.05.2015T16:00:00Z", self.field.name)

        # these are very picky, I just saw them when fixing the big one above, but I can't fix thing like this
        #  during inference, so I'll leave it as is.
        # remove_period(df, "29.06.2015T00:00:00Z", "29.06.2015T05:00:00Z", self.field.name)
        # remove_period(df, "29.06.2015T07:00:00Z", "29.06.2015T11:00:00Z", self.field.name)
        # these don't get removed?!?
        # remove_period(df, "01.07.2015T10:00:00Z", "02.07.2015T00:00:00Z", self.field.name)
        # remove_period(df, "02.07.2015T07:00:00Z", "02.07.2015T11:00:00Z", self.field.name)
        # On 08.05.2016 there's another fuckup

        return df

    def cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._remove_faulty_periods(df)
        df = self.remove_outliers(df)
        df = self.interpolate(df)

        return df
