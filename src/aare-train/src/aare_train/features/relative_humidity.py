from aare_train.features.base.single_field_feature import SingleFieldFeature
from aare.data_source import MEASURED_THEN_FORECAST
from aare.field_request import FieldRequest


class RelativeHumidity(SingleFieldFeature):
    NAME = "rh"
    DEFAULT_SOURCE = MEASURED_THEN_FORECAST

    def __init__(self, loc: str | int, source: str | None = None):
        super().__init__(self.loc_name(loc, source), self.input(FieldRequest("smn", "rh", "1h", "first", loc), source))
