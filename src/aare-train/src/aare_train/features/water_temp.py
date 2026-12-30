import numpy as np
import pandas as pd
from typing_extensions import override

from aare.constants import LOC_THUN
from aare.data_source import MEASURED_THEN_FORECAST, Input
from aare.field_request import FieldRequest
from aare.pd_utils import between
from aare_train.features.base.single_field_feature import SingleFieldFeature
from aare_train.preparation import remove_period


class WaterTemp(SingleFieldFeature):
    NAME = "temp"

    def __init__(self, loc: str | int, source: str = MEASURED_THEN_FORECAST):
        super().__init__(
            self.loc_name(loc, source), Input(FieldRequest("hydro", "temperature", "1h", "first", loc), source)
        )

    @override
    def cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.field.location == str(LOC_THUN):
            df = df.copy()
            # broken sensor: around 14 °C for more than a week, then constantly 0. too long to be detected as outliers.
            remove_period(df, "2020-02-26T00:00:00Z", "2020-03-14T00:00:00Z", self.field.name)
            # stuck between 17 and 26 °C for hours at a time, while the real temperature was at most 16.6 °C
            stuck = between(df, "2020-04-28T00:00:00Z", "2020-05-14T00:00:00Z") & (df[self.field.name] > 17)
            df.loc[stuck, self.field.name] = np.nan

        return super().cleanup(df)
