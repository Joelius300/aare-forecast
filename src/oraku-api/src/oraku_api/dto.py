from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, RootModel


class ModelInfo(BaseModel):
    name: str
    version: str


class ForecastDataFormat(StrEnum):
    ROW = "row"
    COLUMN = "column"


class ForecastMetadata(BaseModel):
    last_updated: datetime | None
    """Exact time the forecast was made (=last updated) or null if no forecast was returned."""
    variable: str
    model: ModelInfo | None
    city: str
    format: ForecastDataFormat


class ForecastSingleRow(BaseModel):
    time: datetime
    value: float
    """Median if the forecast has quantiles."""
    # quantiles are null if they weren't stored for that forecast, and omitted for variables without quantiles (flow)
    value_q10: float | None = None
    value_q25: float | None = None
    value_q75: float | None = None
    value_q90: float | None = None


class ForecastColumnData(BaseModel):
    time: list[datetime] = []
    value: list[float] = []
    """Median if the forecast has quantiles."""
    # same as in ForecastSingleRow
    value_q10: list[float | None] = []
    value_q25: list[float | None] = []
    value_q75: list[float | None] = []
    value_q90: list[float | None] = []


class ForecastRowData(RootModel[list[ForecastSingleRow]]):
    @staticmethod
    def empty():
        # noinspection PyArgumentList
        return ForecastRowData([])


class ForecastPayload(BaseModel):
    data: ForecastColumnData | ForecastRowData
    metadata: ForecastMetadata


class Config(BaseModel):
    timezone: str
    maximum_forecast_age: str
    """Amount of time to look back when searching for a forecast at a given time = maximum age"""
    default_horizon: int
    maximum_horizon: int
    available_cities: list[str]


class Health(BaseModel):
    status: str
    age: int
    """Age of the oldest forecast (maximum of all cities) in seconds, 9999999 if there is none for at least one city."""
    ages: Mapping[str, int | None]
    """Age of the latest forecast in seconds by city, null if there is none."""
