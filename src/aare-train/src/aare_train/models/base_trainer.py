import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, ClassVar, Literal, cast, overload

import mlflow
from darts import TimeSeries
from darts.models.forecasting.sklearn_model import SKLearnModel
from darts.models.forecasting.torch_forecasting_model import TorchForecastingModel
from matplotlib import pyplot as plt
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import MLFlowLogger

from aare.data_source import DataSource
from aare_train.compat.types import DataTransformers
from aare_train.darts_utils import (
    assert_no_past_cov_leak,
    exclude_short_series,
    get_data_stats,
    get_model_min_len,
    model_needs_fc,
)
from aare_train.evaluation.eval_metric import EvalMetric
from aare_train.evaluation.evaluation import evaluate_model, filter_months
from aare_train.evaluation.probabilistic import get_prob_metrics, get_quantile_columns
from aare_train.features.registry import FEATURES
from aare_train.fetching.feature_identifiers import (
    FeatureIdentifiers,
    all_feature_names,
    features_by_location,
    is_masked,
)
from aare_train.fetching.feature_set import FeatureSet, SeriesGroup, pool
from aare_train.normalization import get_scalers
from aare_train.params import Params

logger = logging.getLogger(__name__)

ModelType = TorchForecastingModel | SKLearnModel


class BaseTrainer(ABC):
    """Base class for model trainers that abstracts common training and evaluation logic."""

    KEEP_GAPS: ClassVar[bool] = False
    """Whether the model can deal with missing values (NaN). Otherwise the data is split into subseries without any."""
    OPTIONAL_COVARIATES: ClassVar[bool] = False
    """Whether the model supports future covariates but doesn't need them."""

    def __init__(
        self,
        params: Params,
        features: FeatureIdentifiers,
        sources: Mapping[str, DataSource],
        as_of: datetime | None = None,
        locations: Sequence[str] | None = None,
    ):
        """
        :param locations: Locations to train on if the features are location-independent (temp instead of temp_bern).
          A single global model is trained on the series of all of them, but it's evaluated separately for each one.
        """
        self.has_past_features = bool(features.get("past"))
        localized = features_by_location(features, locations)
        self._assert_not_only_masked(localized)
        # data by location, the only one is None if the features already contain their location
        self._train: dict[str | None, SeriesGroup] = {}
        self._val: dict[str | None, SeriesGroup] = {}
        for loc, feats in localized.items():
            ds = FeatureSet(
                targets=FEATURES.get_many(feats["targets"]),
                future=FEATURES.get_many(feats.get("future")),
                past=FEATURES.get_many(feats.get("past")),
                sources=sources,
                split_params=params["split"],
                as_of=as_of,
                keep_gaps=self.KEEP_GAPS,
            )
            self._train[loc] = ds.get_train()
            self._val[loc] = ds.get_val()

        self.tz = params["general"]["timezone"]
        self.horizon = params["general"]["forecast_horizon"]
        self.stride = params["validation"]["stride"]
        self.min_lookback_hours = params["validation"]["min_lookback_hours"]
        self.season = params["general"]["season_start"], params["general"]["season_end"]

        self.hparams_general = {
            "horizon": self.horizon,
            "val_stride": self.stride,
            "split_train": params["split"]["train_split"],
            "split_val": params["split"]["val_split"],
            "split_test": params["split"]["test_split"],
            "features_targets": features["targets"],
            "features_future": features.get("future", []),
            "features_past": features.get("past", []),
        }
        if locations:
            self.hparams_general["locations"] = locations

    def _assert_not_only_masked(self, localized: Mapping[str | None, FeatureIdentifiers]):
        """Raise if there are features without any values that the model can't deal with or that are entirely useless."""
        names = {loc: all_feature_names(feats) for loc, feats in localized.items()}
        masked = {loc: [is_masked(name) for name in feats] for loc, feats in names.items()}
        if not self.KEEP_GAPS and any(any(m) for m in masked.values()):
            raise ValueError(
                f"{type(self).__name__} doesn't support missing values, so it can't use features that don't exist at "
                + f"every location, like the ones from upstream: {names}"
            )
        # masks are in the same order for every location
        if any(all(at_locations) for at_locations in zip(*masked.values(), strict=True)):
            raise ValueError(f"At least one feature doesn't exist at any of the locations: {names}")

    @staticmethod
    def _prefix_dict(vals: Mapping[str, Any], prefix: str):
        prefix = prefix.removesuffix("_")
        return {prefix + "_" + key: value for key, value in vals.items()}

    @staticmethod
    def get_add_encoders(add_day_enc: bool, add_year_enc: bool) -> dict[str, dict[str, list[str]]] | None:
        """Get the add_encoders configuration for cyclic temporal features."""
        if not add_day_enc and not add_year_enc:
            return None

        enc = []
        if add_day_enc:
            enc.append("hour")
        if add_year_enc:
            enc.append("day_of_year")

        return {"cyclic": {"future": enc}}

    def get_trainer_params(
        self,
        model_name: str,
        early_stopping_var: str | None = "val_loss",
        early_stopping_patience: int = 5,
        log_every_n_steps: int = 50,
    ):
        """Get pytorch lightning trainer parameters for torch models."""
        run = mlflow.active_run()
        assert run is not None, "no active mlflow run"
        mlflow_logger = MLFlowLogger(
            model_name,
            # they fucked up their default which is evaluated at the import of the module, so set_tracking_uri is ignored
            # https://github.com/Lightning-AI/pytorch-lightning/discussions/11197#discussioncomment-9164713
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
            run_id=run.info.run_id,  # pyright: ignore[reportUnknownArgumentType]
        )

        callbacks: list[Callback] = []
        if early_stopping_var:
            callbacks.append(EarlyStopping(early_stopping_var, patience=early_stopping_patience))

        return {
            "logger": mlflow_logger,
            "callbacks": callbacks,
            "log_every_n_steps": log_every_n_steps,
        }

    def log_params_prefix(self, params: Mapping[str, Any], prefix: str):
        """Log all params in a dict with an added prefix"""
        mlflow.log_params(self._prefix_dict(params, prefix))

    def log_metrics_prefix(self, metrics: Mapping[str, Any], prefix: str):
        """Log all metrics in a dict with an added prefix"""
        mlflow.log_metrics(self._prefix_dict(metrics, prefix))

    def _get_scalers(
        self, target: list[TimeSeries], pc: list[TimeSeries] | None, fc: list[TimeSeries] | None
    ) -> DataTransformers:
        """Fit the scalers on the training data. Can be empty if the model doesn't need any."""
        return get_scalers(target, train_pc_subs=pc, train_fc_subs=fc)

    def _get_fit_kwargs(self) -> dict[str, Any]:
        """Additional arguments for fitting the model."""
        return {}

    @abstractmethod
    def build_model(self, **hparams: Any) -> ModelType:
        """Build and return the model with given hyperparameters."""

    @overload
    def fit(self, model: ModelType, evaluate: Literal[True] = True) -> tuple[DataTransformers, EvalMetric]:
        pass

    @overload
    def fit(self, model: ModelType, evaluate: Literal[False]) -> tuple[DataTransformers, None]:
        pass

    def fit(self, model: ModelType, evaluate: bool = True) -> tuple[DataTransformers, EvalMetric | None]:
        """Fit the model on training data with validation."""
        mlflow.log_params(self.hparams_general)

        train_target, train_pc, train_fc = pool(self._train.values())
        val_target, val_pc, val_fc = pool(self._val.values())
        scalers = self._get_scalers(train_target, train_pc, train_fc)

        assert (train_fc is not None) == (val_fc is not None), "train has fc but val does not, or vice versa"
        if not self.OPTIONAL_COVARIATES:
            assert model_needs_fc(model) == (train_fc is not None), "future covariates not in line with model support"
        if train_pc is not None:
            if not model.supports_past_covariates:
                raise ValueError(f"{type(model).__name__} does not support past covariates")
            # also checked during evaluation, but fail before spending time on training
            assert_no_past_cov_leak(model, self.horizon)

        orig_series_n_subs = len(train_target)
        orig_series_len = sum(len(x) for x in train_target)
        min_len = get_model_min_len(model)
        if min_len < 1:
            raise ValueError(f"Invalid min_len for training in {min_len}")

        # Some training series might be too short for the model if it needs 4 days (horizon) for val and 1 day lookback (input)
        # Previously, I believed this only applied to RNNModels because it's handled automatically for non-AR models via the extreme_lags
        # which are in turn just derived from output_chunk_length, etc. but that does not seem to be the case.
        train_target = exclude_short_series(train_target, min_len)
        train_pc = exclude_short_series(train_pc, min_len)
        train_fc = exclude_short_series(train_fc, min_len)
        val_target = exclude_short_series(val_target, min_len)
        val_pc = exclude_short_series(val_pc, min_len)
        val_fc = exclude_short_series(val_fc, min_len)

        data_stats = get_data_stats(train_target, val_target)
        data_stats["sub_series_dropped"] = orig_series_n_subs - cast(int, data_stats["train_n_subs"])
        data_stats["sub_series_dropped_len"] = orig_series_len - cast(int, data_stats["train_len_total"])

        self.log_params_prefix(data_stats, "data")

        scaler_target = scalers.get("series")
        scaler_pc = scalers.get("past_covariates")
        scaler_fc = scalers.get("future_covariates")
        if scalers:
            assert scaler_target is not None, "target scaler is none"
            assert (train_pc is None) == (scaler_pc is None)
            assert (train_fc is None) == (scaler_fc is None)

        def _scale(scaler: Any, series: list[TimeSeries] | None):
            return scaler.transform(series) if scaler and series else series

        fit_args = dict(
            series=_scale(scaler_target, train_target),
            past_covariates=_scale(scaler_pc, train_pc),
            future_covariates=_scale(scaler_fc, train_fc),
            **self._get_fit_kwargs(),
        )

        if isinstance(model, TorchForecastingModel):
            # torch models do validation during training, sklearn models don't
            fit_args |= dict(
                val_series=_scale(scaler_target, val_target),
                val_past_covariates=_scale(scaler_pc, val_pc),
                val_future_covariates=_scale(scaler_fc, val_fc),
            )

        model.fit(**fit_args)  # pyright: ignore[reportArgumentType, reportUnknownMemberType]

        metrics = None
        if evaluate:
            metrics = self._evaluate_locations(model, min_len, scalers)

        return scalers, metrics

    def _evaluate_locations(self, model: ModelType, min_len: int, scalers: DataTransformers) -> EvalMetric:
        """
        Evaluate the model on the validation data of every location. If there are multiple, they are logged with their
        location (eval_bern_mae) and the mean over all locations is returned and logged as usual (eval_mae).
        """
        metrics: list[EvalMetric] = []
        for loc, group in self._val.items():
            prefix = f"eval_{loc}" if len(self._val) > 1 else "eval"
            target, pc, fc = (exclude_short_series(series, min_len) for series in group)
            assert target is not None, "no target"
            metrics.append(self._evaluate(model, target, pc, fc, scalers, prefix))
            logger.info(f"Metrics for {loc or 'the target'}: {metrics[-1]}")

        if len(metrics) == 1:
            return metrics[0]

        mean = EvalMetric.mean(metrics)
        if mlflow.active_run() is not None:
            self.log_metrics_prefix({k: v for k, v in mean.to_dict().items() if v is not None}, "eval")

        return mean

    def _evaluate(
        self,
        model: ModelType,
        val_target: list[TimeSeries],
        val_pc: list[TimeSeries] | None,
        val_fc: list[TimeSeries] | None,
        scalers: DataTransformers,
        prefix: str = "eval",
    ) -> EvalMetric:
        """Evaluate the model on validation data and optionally log metrics and the sample figure to mlflow."""
        metrics, samples, raw_metrics = evaluate_model(
            model,
            val_target,
            self.horizon,
            self.stride,
            self.min_lookback_hours,
            past_cov=val_pc,
            future_cov=val_fc,
            data_transformers=scalers,
            tz=self.tz,
            month_filter=self.season,
            get_raw=True,
            # TODO only evaluate on the data that makes sense if season is set (performance optimization)
            # TODO parallelization
            # TODO allow storing artifacts like the raw metrics
        )

        metrics_dict = metrics.to_dict()
        run = mlflow.active_run()

        if run is not None:
            self.log_metrics_prefix({k: v for k, v in metrics_dict.items() if v is not None}, prefix)
            if get_quantile_columns(raw_metrics):
                in_season = filter_months(raw_metrics, self.season)
                self.log_metrics_prefix(get_prob_metrics(in_season), prefix)
            sample_fig = samples.plot(str(run.info.run_name))  # pyright: ignore[reportUnknownMemberType]
            mlflow.log_figure(sample_fig, artifact_file=f"samples{prefix.removeprefix('eval')}.png")
            plt.close(sample_fig)  # otherwise it's kept in memory, well done matplotlib

        return metrics
