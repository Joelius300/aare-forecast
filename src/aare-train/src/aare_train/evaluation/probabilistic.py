"""
Metrics for probabilistic (quantile) forecasts, calculated from the raw metrics of evaluate_model.

If the model has a quantile likelihood, the raw metrics contain a column per quantile (e.g. q0.05), in addition to the
median in 'pred'. Point forecasts are treated as a distribution with all of its mass on that point.
"""

import numpy as np
import pandas as pd

QUANTILE_PREFIX = "q"


def get_quantile_col_name_float(quantile: float) -> str:
    """
    Get the name of the quantile column with the quantile staying as float to allow for parsing it back again.
    Same as darts but without the trailing zeros. E.g. 'q0.05'
    """
    return f"{QUANTILE_PREFIX}{quantile:g}"


def get_quantile_columns(hf_df: pd.DataFrame) -> dict[float, str]:
    """Get the quantile columns from historical forecasts by their quantile in ascending order, empty if it's a point forecast."""
    quantiles: dict[float, str] = {}
    for col in hf_df.columns:
        try:
            quantiles[float(str(col).removeprefix(QUANTILE_PREFIX))] = col
        except ValueError:
            continue

    return dict(sorted(quantiles.items()))


def get_crps(hf_df: pd.DataFrame) -> pd.Series:
    """
    Approximate the continuous ranked probability score of every point (in °C, lower is better).
    It's equal to the absolute error for point forecasts, so it can be compared with the MAE of those.
    """
    quantiles = get_quantile_columns(hf_df)
    if not quantiles:
        return (hf_df["actual"] - hf_df["pred"]).abs()

    levels = np.array(list(quantiles))
    err = hf_df["actual"].to_numpy()[:, None] - hf_df[list(quantiles.values())].to_numpy()
    pinball = np.maximum(levels * err, (levels - 1) * err)
    # CRPS = 2 * integral of the pinball loss over all quantiles. every quantile represents everything closest to it.
    edges = np.concatenate([[0], (levels[1:] + levels[:-1]) / 2, [1]])

    return pd.Series(2 * pinball @ np.diff(edges), index=hf_df.index)


def get_prob_metrics(hf_df: pd.DataFrame, intervals: tuple[float, ...] = (0.5, 0.8, 0.9)) -> dict[str, float]:
    """
    Get the metrics over all forecasts:
    - crps: median of the mean CRPS per forecast (same aggregation as MAE)
    - coverage_X: share of measurements in the central X% interval, should be X%
    - width_X: mean width of the central X% interval in °C (sharpness), the narrower the better if the coverage is good

    Intervals without matching quantiles are skipped.
    """
    metrics = {"crps": float(get_crps(hf_df).groupby(hf_df["run_ts"]).mean().median())}

    quantiles = {round(q, 4): col for q, col in get_quantile_columns(hf_df).items()}
    for interval in intervals:
        low, high = round((1 - interval) / 2, 4), round((1 + interval) / 2, 4)
        if low not in quantiles or high not in quantiles:
            continue

        lower, upper = hf_df[quantiles[low]], hf_df[quantiles[high]]
        metrics[f"coverage_{interval * 100:g}"] = float(hf_df["actual"].between(lower, upper).mean())
        metrics[f"width_{interval * 100:g}"] = float((upper - lower).mean())

    return metrics


def get_calibration(hf_df: pd.DataFrame) -> pd.Series:
    """Get the share of measurements below every predicted quantile. Perfectly calibrated if they are identical."""
    return pd.Series(
        {q: float((hf_df["actual"] <= hf_df[col]).mean()) for q, col in get_quantile_columns(hf_df).items()},
        name="observed",
    ).rename_axis("quantile")
