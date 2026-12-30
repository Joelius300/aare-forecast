import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal

import torch
from darts import TimeSeries
from darts.utils.likelihood_models.torch import QuantileRegression
from typing_extensions import override

from aare.constants import RANDOM_SEED
from aare.data_source import DataSource
from aare_train.compat.types import DataTransformers
from aare_train.fetching.feature_identifiers import FeatureIdentifiers
from aare_train.models.base_trainer import BaseTrainer, ModelType
from aare_train.params import Params
from aare_train.wrappers.chronos2 import MaskedChronos2Model

FinetuneType = Literal["none", "head", "last", "full"]

# need to be a subset of the quantiles it was pre-trained with. includes the 50%, 80% and 90% intervals.
DEFAULT_QUANTILES = (0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95)


class Chronos2Trainer(BaseTrainer):
    """
    Trainer to fine-tune the pre-trained Chronos-2 foundation model, or use it as is (zero-shot).

    Missing values are masked, so gaps in the target or covariates don't have to be cut out of the data. All covariates
    are optional.
    """

    KEEP_GAPS = True
    OPTIONAL_COVARIATES = True

    def __init__(
        self,
        params: Params,
        features: FeatureIdentifiers,
        sources: Mapping[str, DataSource],
        as_of: datetime | None = None,
        locations: Sequence[str] | None = None,
    ):
        super().__init__(params, features, sources, as_of, locations)
        self._hub_model_name = params["chronos2"]["hub_model_name"]
        self._train_stride = 1
        self._is_finetuning = False
        # for the checkpoints during training, over 1 GB each. deleted together with the trainer.
        self._work_dir = tempfile.TemporaryDirectory(prefix="chronos2_")

    @override
    def build_model(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        *,
        context_length: int = 2048,
        min_context_length: int = 168,
        output_chunk_length: int | None = None,
        weather_horizon: int | None = None,
        finetune: FinetuneType = "full",
        lr: float = 3e-6,
        weight_decay: float = 0.01,
        batch_size: int = 8,
        accumulate_grad_batches: int = 4,
        max_n_epochs: int = 1,
        train_stride: int = 7,
        val_check_interval: float = 0.25,
        early_stopping_patience: int = 4,
        precision: str = "bf16-mixed",
        seed: int = RANDOM_SEED,
        quantiles: Sequence[float] | None = DEFAULT_QUANTILES,
        model_name: str = "Chronos2",
        pl_trainer_kwargs: dict[str, Any] | None = None,
    ) -> ModelType:
        """
        :param min_context_length: Forecast as soon as this much context is available, the rest is masked.
        :param weather_horizon: Mask future covariates after this many hours, because weather forecasts only reach a few days
          ahead. Applies to training and all forecasts of the model.
        :param finetune: Which parameters to train. 'head' = only the output layer, 'last' = also the last 3 of the 12
          encoder blocks, 'none' = zero-shot.
        :param accumulate_grad_batches: Multiplies the effective batch size without needing more GPU memory.
        :param train_stride: Hours between training samples. Should be coprime with 24 so that all hours are used.
        :param seed: Order of the training samples and dropout, to see how much the results vary between trainings.
        :param val_check_interval: Validate after this fraction of an epoch, because it overfits quickly.
        """
        patterns: dict[FinetuneType, bool | dict[str, list[str]]] = {
            "none": False,
            "head": {"unfreeze": ["output_patch_embedding.*"]},
            "last": {"unfreeze": ["output_patch_embedding.*", *(f"encoder.block.{i}.*" for i in (9, 10, 11))]},
            "full": True,
        }
        self._train_stride = train_stride
        self._is_finetuning = finetune != "none"

        hparams_model: dict[str, Any] = {
            "input_chunk_length": (min(min_context_length, context_length), context_length),
            # forecast everything at once by default instead of auto-regressively. also required for quantiles.
            "output_chunk_length": output_chunk_length or self.horizon,
            "future_covariates_limit": weather_horizon,
            "hub_model_name": self._hub_model_name,
            "batch_size": batch_size,
            "n_epochs": max_n_epochs,
            "optimizer_cls": torch.optim.AdamW,
            "optimizer_kwargs": dict(lr=lr, weight_decay=weight_decay),
            "random_state": seed,
        }
        self.log_params_prefix(
            hparams_model
            | dict(
                finetune=finetune,
                train_stride=train_stride,
                precision=precision,
                quantiles=quantiles,
                accumulate_grad_batches=accumulate_grad_batches,
            ),
            "model",
        )

        if pl_trainer_kwargs is None:
            pl_trainer_kwargs = self.get_trainer_params(model_name, early_stopping_patience=early_stopping_patience)
            pl_trainer_kwargs |= dict(
                precision=precision,
                val_check_interval=val_check_interval,
                gradient_clip_val=1.0,
                accumulate_grad_batches=accumulate_grad_batches,
            )

        return MaskedChronos2Model(
            **hparams_model,
            likelihood=QuantileRegression(list(quantiles)) if quantiles else None,
            enable_finetuning=patterns[finetune],
            pl_trainer_kwargs=pl_trainer_kwargs,
            # to restore the best weights after training, they aren't needed afterwards
            save_checkpoints=self._is_finetuning,
            work_dir=self._work_dir.name,
        )

    @override
    def _get_scalers(
        self, target: list[TimeSeries], pc: list[TimeSeries] | None, fc: list[TimeSeries] | None
    ) -> DataTransformers:
        # Chronos-2 normalizes every context by itself, and darts can't inverse transform quantiles
        return {}

    @override
    def _get_fit_kwargs(self) -> dict[str, Any]:
        return dict(stride=self._train_stride, load_best=self._is_finetuning)
