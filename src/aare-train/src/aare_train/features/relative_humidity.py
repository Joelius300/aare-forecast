from aare.data_source import MEASURED_THEN_FORECAST, Input
from aare.field_request import FieldRequest
from aare_train.features.base.single_field_feature import SingleFieldFeature


class RelativeHumidity(SingleFieldFeature):
    NAME = "rh"

    def __init__(self, loc: str | int, source: str = MEASURED_THEN_FORECAST):
        super().__init__(self.loc_name(loc, source), Input(FieldRequest("smn", "rh", "1h", "first", loc), source))
