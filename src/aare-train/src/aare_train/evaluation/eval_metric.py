from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import ClassVar, cast

import numpy as np
from darts import TimeSeries
from darts.metrics import mae, rmse


@dataclass
class EvalMetric:
    """Collection of applicable metrics for point forecasts on the temperature. MAE has prio."""

    METRICS: ClassVar = dict(mae=mae, rmse=rmse)

    mae: float
    """
    The mean absolute error of all the points on the forecast.
    
    If these are the aggregate metrics for many forecast, it's the MEDIAN of all those MAE.
    """
    rmse: float
    """
    The root mean squared error of all the points on the forecast.

    If these are the aggregate metrics for many forecast, it's the MEDIAN of all those RMSE.
    """

    madpd: float
    """
    The mean absolute daily peak difference of all days in the forecast.

    If these are the aggregate metrics for many forecast, it's the MEDIAN of all those MADPD.
    """

    # Currently only std of many different forecasts, NOT std for the different point-errors within a forecast
    mae_std: float | None = None
    """STD of MAE, if this is an aggregated metric over many forecasts."""
    rmse_std: float | None = None
    """STD of RMSE, if this is an aggregated metric over many forecasts."""
    madpd_std: float | None = None
    """STD of MADPD, if this is an aggregated metric over many forecasts."""

    def __repr__(self):
        return (
            f"MAE: {self.mae:.3f}{f' (STD: {self.mae_std:.2f})' if self.mae_std is not None else ''}"
            " / "
            f"RMSE: {self.rmse:.3f}{f' (STD: {self.rmse_std:.2f})' if self.rmse_std is not None else ''}"
            " / "
            f"MADPD: {self.madpd:.3f}{f' (STD: {self.madpd_std:.2f})' if self.madpd_std is not None else ''}"
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_series(cls, actual: TimeSeries, forecast: TimeSeries):
        """Returns a fully calculated set of metrics for a ground truth and forecast."""
        metrics = {key: cast(float, metric(actual, forecast)) for (key, metric) in cls.METRICS.items()}

        return EvalMetric(**metrics)

    @classmethod
    def from_row(cls, values: np.ndarray, std: np.ndarray | None = None):
        return EvalMetric(
            mae=values[0],
            rmse=values[1],
            madpd=values[2],
            mae_std=std[0] if std is not None else None,
            rmse_std=std[1] if std is not None else None,
            madpd_std=std[2] if std is not None else None,
        )

    @classmethod
    def mean(cls, metrics: "Sequence[EvalMetric]"):
        """Mean of the metrics over multiple locations, every one has the same weight. Without STD."""
        return EvalMetric(
            mae=sum(m.mae for m in metrics) / len(metrics),
            rmse=sum(m.rmse for m in metrics) / len(metrics),
            madpd=sum(m.madpd for m in metrics) / len(metrics),
        )

    @classmethod
    def from_dict(cls, value: dict[str, float]):
        return EvalMetric(**value)
