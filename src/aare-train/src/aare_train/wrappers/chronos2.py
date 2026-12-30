"""Chronos-2 with support for missing values during fine-tuning."""

import os
from dataclasses import replace
from typing import Any

import torch
from darts.models import Chronos2Model
from darts.models.forecasting.chronos2_model import _Chronos2Module
from darts.models.forecasting.forecasting_model import ForecastingModel
from darts.models.forecasting.pl_forecasting_module import PLForecastingModule
from darts.utils.data.torch_datasets.utils import InputChunkLength, PLModuleInput, PLModuleOutput, TorchTrainingSample
from darts.utils.likelihood_models.torch import QuantileRegression
from darts.utils.serialization import add_safe_globals
from typing_extensions import override


class MaskedChronos2Module(_Chronos2Module):
    """Chronos-2 masks NaNs in all of its inputs, but the loss in darts turns NaN if there are any in the labels."""

    # not an argument of __init__ because darts inspects its signature to know what to load from the config
    future_covariates_limit: int | None = None

    @override
    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["future_covariates_limit"] = self.future_covariates_limit

    @override
    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_load_checkpoint(checkpoint)
        self.future_covariates_limit = checkpoint.get("future_covariates_limit")

    @override
    def forward(self, x_in: PLModuleInput, *args: Any, **kwargs: Any) -> PLModuleOutput:
        if self.future_covariates_limit is not None and x_in.future_covariates is not None:
            future = x_in.future_covariates.clone()
            future[:, self.future_covariates_limit :] = torch.nan
            x_in = replace(x_in, future_covariates=future)

        return super().forward(x_in, *args, **kwargs)

    @override
    def _compute_loss(
        self, output: PLModuleOutput, target: torch.Tensor, criterion: Any, sample_weight: torch.Tensor | None
    ) -> torch.Tensor:
        observed = ~torch.isnan(target)
        if not observed.any():
            return output.prediction.sum() * 0  # still needs a graph for the backward pass

        # same as in darts: training always uses all the pre-trained quantiles, validation only the specified ones
        likelihood = self._finetuning_likelihood if self.training else self.likelihood
        if likelihood is None:
            if sample_weight is not None:
                raise ValueError("Sample weights are only supported with a likelihood")
            return criterion(output.prediction.squeeze(dim=-1)[observed], target[observed])

        # normalize because the likelihood takes the mean over everything, including what's masked
        weight = observed.to(output.prediction.dtype) / observed.float().mean()
        if sample_weight is not None:
            weight = weight * sample_weight

        return likelihood.compute_loss(output.prediction, torch.nan_to_num(target, nan=0.0), weight)


class MaskedChronos2Model(Chronos2Model):
    """Chronos2Model from darts that can also be fine-tuned on series with missing values (NaN)."""

    def __init__(
        self,
        input_chunk_length: InputChunkLength,
        output_chunk_length: int,
        output_chunk_shift: int = 0,
        likelihood: QuantileRegression | None = None,
        hub_model_name: str = "amazon/chronos-2",
        hub_model_revision: str | None = None,
        local_dir: str | os.PathLike[str] | None = None,
        future_covariates_limit: int | None = None,
        **kwargs: Any,
    ):
        """
        :param future_covariates_limit: Only use this many steps of the future covariates and mask the rest, because
          weather forecasts don't reach as far ahead as we might want to forecast.
        """
        super().__init__(
            input_chunk_length,
            output_chunk_length,
            output_chunk_shift,
            likelihood,
            hub_model_name,
            hub_model_revision,
            local_dir,
            **kwargs,
        )
        self._future_covariates_limit = future_covariates_limit

    @override
    def _create_model(self, train_sample: TorchTrainingSample) -> PLForecastingModule:
        module = self.hf_connector.load_model(
            module_class=MaskedChronos2Module, pl_module_params=self.pl_module_params or {}
        )
        assert isinstance(module, MaskedChronos2Module)
        module.future_covariates_limit = self._future_covariates_limit
        return module


# otherwise darts refuses to load saved models because it doesn't know these classes
add_safe_globals([MaskedChronos2Model, MaskedChronos2Module])


def supports_missing_values(model: ForecastingModel) -> bool:
    """Whether the model can forecast from inputs (target and covariates) with missing values (NaN)."""
    return isinstance(model, Chronos2Model)
