import importlib
import json
import logging
from pathlib import Path, PosixPath, WindowsPath
from typing import Any, NotRequired, TypedDict, cast

from darts.models.forecasting.forecasting_model import GlobalForecastingModel
from darts.utils.likelihood_models.base import Likelihood
from torch.nn import Module

from aare_train.fetching.feature_identifiers import FeatureIdentifiers

logger = logging.getLogger(__name__)


class MlFlowInfo(TypedDict):
    run_name: str
    exp_id: str
    run_id: str


# no import of mlflow in aare-train, at least if possible. maybe skinny if forced.
def get_mlflow_info(run_info: Any) -> MlFlowInfo:
    return {
        "run_name": str(run_info.run_name),
        "exp_id": run_info.experiment_id,
        "run_id": run_info.run_id,
    }


class OriginInfo(TypedDict):
    mlflow: MlFlowInfo
    train_time: str  # isoformat
    last_commit: str | None


class AareModel(TypedDict):
    """Info about an aare model, needed for inference."""

    name: str
    version: str
    model_cls: type[GlobalForecastingModel]
    model_path: str
    scalers_path: str
    params_path: str
    features: FeatureIdentifiers  # location-independent (temp instead of temp_bern) if there are locations
    locations: NotRequired[list[str]]  # locations the model was trained on, missing if the features contain them
    sources: NotRequired[list[str]]  # names of the logical sources the features need, missing for older models
    hparams: dict[str, Any]
    hparams_internal: dict[str, Any]  # darts exposes the params for the underlying model
    origin: OriginInfo


def _get_class_by_name(name: str):
    module_name, class_name = name.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


class _ClassEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, type):
            return o.__module__ + "." + o.__qualname__
        elif isinstance(o, (Path, PosixPath, WindowsPath)):
            return str(o)
        elif isinstance(o, (Likelihood, Module)):
            return repr(o)  # only informational, part of the internal params of torch models

        return super().default(o)


def _class_decoder(obj: dict[str, Any]):
    # treat all keys with *_cls as type and import the referenced class
    for key, value in obj.items():
        if key.endswith("_cls") and isinstance(value, str):
            try:
                cls = _get_class_by_name(value)
                obj[key] = cls
                logger.debug(f"Successfully imported '{value}': {cls}")
            except (ImportError, AttributeError):
                # leave it as string if class can't be imported but print warning
                logger.warning(f"Could not import class '{value}' stored in property '{key}'")

    return obj


def serialize_model_info(path: str | Path, model: AareModel, indent: int = 2) -> None:
    """Write a model info dict to a json file."""
    with open(str(path), "wt") as file:
        json.dump(model, file, cls=_ClassEncoder, indent=indent)


def load_model_info(path: str | Path) -> AareModel:
    """Read a model info dict from json and import specified model type."""
    with open(str(path), "rt") as file:
        info = json.load(file, object_hook=_class_decoder)

    return cast(AareModel, info)
