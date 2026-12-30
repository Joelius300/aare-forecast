import logging
from collections.abc import Mapping

import torch
from darts import TimeSeries
from darts.models.forecasting.forecasting_model import ForecastingModel

from aare.data_source import DataSource
from aare_train.evaluation.evaluation import evaluate_model, store_results
from aare_train.features.registry import FEATURES
from aare_train.fetching.feature_set import FeatureSet
from aare_train.params import Params
from aare_train.paths import FORECAST_SAMPLES_FOLDER, METRICS_FOLDER

logger = logging.getLogger(__name__)


def result_name(name: str, location: str, params: Params, use_test: bool = False) -> str:
    """
    Name for the results of a model that isn't trained for specific locations. The default location is left out because
    there are existing results without it (e.g. the ones on test and those in the published report).
    """
    if location != params["general"]["locations"][0]:
        name += f"-{location}"

    return name + "-test" if use_test else name


def evaluation_pipeline_uni(
    models: Mapping[str, ForecastingModel],
    params: Params,
    sources: Mapping[str, DataSource],
    use_test: bool = False,
) -> None:
    """
    Evaluate all specified models on the validation (or test) data of every location and write the results to the
    pre-defined folders, see result_name.
    """
    general_params = params["general"]
    forecast_horizon = general_params["forecast_horizon"]
    stride = params["validation"]["stride"]
    min_lookback_hours = params["validation"]["min_lookback_hours"]
    season = general_params["season_start"], general_params["season_end"]
    tz = general_params["timezone"]

    # mostly to suppress the torch notice, darts has bad support for this
    torch.set_float32_matmul_precision("medium")

    METRICS_FOLDER.mkdir(exist_ok=True)
    FORECAST_SAMPLES_FOLDER.mkdir(exist_ok=True)

    data: dict[str, list[TimeSeries]] = {}
    for loc in general_params["locations"]:
        target = FEATURES[FEATURES.localize(general_params["target"], loc)]
        fs = FeatureSet(target, sources=sources, split_params=params["split"])
        data[loc] = (fs.get_test() if use_test else fs.get_val())[0]

    for name, model in models.items():
        for loc, target_data in data.items():
            metrics, samples, raw_metrics = evaluate_model(
                model,
                target_data,
                forecast_horizon,
                stride,
                min_lookback_hours,
                tz=tz,
                month_filter=season,
                get_raw=True,
            )
            logger.info(f"{name} for {loc}: {metrics}")

            store_results(result_name(name, loc, params, use_test), metrics, raw_metrics, samples, override=True)
