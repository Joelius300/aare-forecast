from collections.abc import Mapping, Sequence

from optuna import Trial
from typing_extensions import override

from aare.data_source import DataSource
from aare_train.evaluation.eval_metric import EvalMetric
from aare_train.fetching.feature_identifiers import FeatureIdentifiers
from aare_train.models.gru_trainer import GRUTrainer
from aare_train.params.params_types import Params
from aare_train.tuning.base_tuner import BaseTuner, ModelType


class GRUTuner(BaseTuner):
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
        return GRUTrainer(self.params, self.features, self.sources, locations=self.locations)

    @override
    def get_model(self, trial: Trial) -> ModelType:
        # suggest hyperparameters
        input_chunk_length = trial.suggest_int("input_chunk_length", 1, 48)
        hidden_dim = trial.suggest_int("hidden_dim", 1, 256, log=True)
        n_rnn_layers = trial.suggest_int("n_rnn_layers", 1, 10)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 1e-7, 1e-1, log=True)
        add_day_enc = trial.suggest_categorical("add_day_enc", [True, False])
        add_year_enc = trial.suggest_categorical("add_year_enc", [True, False])

        # get pruning-enabled trainer kwargs
        pl_trainer_kwargs = self.get_trainer_params(trial, self.model_name)

        # build model via trainer
        return self.trainer.build_model(
            input_chunk_length=input_chunk_length,
            hidden_dim=hidden_dim,
            n_rnn_layers=n_rnn_layers,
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
        # TODO also minimize nr of params? will need a optim_direction property in base_tuner when doing multi-obj
        # TODO also minimize other metrics like mean abs peak diff and time-weighted (day&year) MAE/RMSE
        #  An interesting combo might be RMSE (penalizes larger errors more than smaller ones, can lead to flatter forecasts if timing is hard)
        #  together with MADPD (very forgiving on timing but magnitude is important).
        return metrics.mae

    @override
    def initial_trials(self):
        small = {
            "input_chunk_length": 1,
            "hidden_dim": 16,
            "n_rnn_layers": 1,
            "dropout": 0,
            "lr": 1e-4,
            "add_day_enc": False,
            "add_year_enc": False,
        }
        medium = {
            "input_chunk_length": 24,
            "hidden_dim": 32,
            "n_rnn_layers": 2,
            "dropout": 0.05,
            "lr": 1e-4,
            "add_day_enc": False,
            "add_year_enc": False,
        }

        yield small
        yield medium
        yield medium | {"lr": 1e-3}
        yield medium | {"lr": 1e-5}
