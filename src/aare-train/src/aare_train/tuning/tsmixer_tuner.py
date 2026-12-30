from collections.abc import Mapping, Sequence

from optuna import Trial
from typing_extensions import override

from aare.data_source import DataSource
from aare_train.evaluation.eval_metric import EvalMetric
from aare_train.fetching.feature_identifiers import FeatureIdentifiers
from aare_train.models.tsmixer_trainer import TSMixerTrainer
from aare_train.params.params_types import Params
from aare_train.tuning.base_tuner import BaseTuner, ModelType


class TSMixerTuner(BaseTuner):
    def __init__(
        self,
        model_name: str,
        params: Params,
        features: FeatureIdentifiers,
        sources: Mapping[str, DataSource],
        batch_size: int,
        max_n_epochs: int,
        locations: Sequence[str] | None = None,
    ):
        super().__init__(model_name, params, features, sources, locations)
        self.batch_size = batch_size
        self.max_n_epochs = max_n_epochs

    @override
    def create_trainer(self):
        return TSMixerTrainer(self.params, self.features, self.sources, locations=self.locations)

    @override
    def get_model(self, trial: Trial) -> ModelType:
        # suggest hyperparameters
        input_chunk_length = trial.suggest_int("input_chunk_length", 1, 48, step=6)
        output_chunk_length = trial.suggest_int("output_chunk_length", 1, 48, step=6)
        hidden_size = trial.suggest_int("hidden_size", 1, 256, log=True)
        ff_size = trial.suggest_int("ff_size", 1, 256, log=True)
        num_blocks = trial.suggest_int("num_blocks", 1, 10)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 1e-7, 1e-1, log=True)
        add_day_enc = trial.suggest_categorical("add_day_enc", [True, False])
        add_year_enc = trial.suggest_categorical("add_year_enc", [True, False])

        # get pruning-enabled trainer kwargs
        pl_trainer_kwargs = self.get_trainer_params(trial, self.model_name)

        # build model via trainer
        return self.trainer.build_model(
            input_chunk_length=input_chunk_length,
            output_chunk_length=output_chunk_length,
            hidden_size=hidden_size,
            ff_size=ff_size,
            num_blocks=num_blocks,
            dropout=dropout,
            lr=lr,
            batch_size=self.batch_size,
            max_n_epochs=self.max_n_epochs,
            add_day_enc=add_day_enc,
            add_year_enc=add_year_enc,
            model_name=self.model_name,
            pl_trainer_kwargs=pl_trainer_kwargs,
        )

    @override
    def get_optim_vars(self, metrics: EvalMetric, model: ModelType):
        # this is what will be minimized by optuna
        return metrics.mae

    @override
    def initial_trials(self):
        small = {
            "input_chunk_length": 24,
            "output_chunk_length": 24,
            "hidden_size": 16,
            "ff_size": 16,
            "num_blocks": 1,
            "dropout": 0,
            "lr": 1e-4,
            "add_day_enc": False,
            "add_year_enc": False,
        }
        medium = {
            "input_chunk_length": 24,
            "output_chunk_length": 24,
            "hidden_size": 64,
            "ff_size": 64,
            "num_blocks": 2,
            "dropout": 0.1,
            "lr": 1e-4,
            "add_day_enc": False,
            "add_year_enc": False,
        }

        yield small
        yield medium
