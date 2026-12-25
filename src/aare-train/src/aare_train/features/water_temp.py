from aare_train.features.base.single_field_feature import SingleFieldFeature
from aare.field_request import FieldRequest


class WaterTemp(SingleFieldFeature):
    NAME = "temp"

    def __init__(self, loc: str | int, source: str | None = None):
        super().__init__(
            self.loc_name(loc, source), self.input(FieldRequest("hydro", "temperature", "1h", "first", loc), source)
        )
