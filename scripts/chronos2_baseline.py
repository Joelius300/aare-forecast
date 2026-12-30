import logging
import sys

from darts.models import Chronos2Model

from aare_train.evaluation.pipeline import evaluation_pipeline_uni
from aare_train.fetching.training_sources import build_training_sources
from aare_train.params import read_params


def main():
    params = read_params()
    chronos_params = params["chronos2"]
    models = {
        # zero-shot, i.e. fitting only loads the pre-trained weights. Deterministic (median) without a likelihood.
        "CHRONOS2": Chronos2Model(
            input_chunk_length=chronos_params["input_chunk_length"],
            # predict the full horizon at once instead of auto-regressively
            output_chunk_length=params["general"]["forecast_horizon"],
            hub_model_name=chronos_params["hub_model_name"],
            enable_finetuning=False,
        ),
    }

    use_test = len(sys.argv) >= 2 and sys.argv[1] == "--test"
    evaluation_pipeline_uni(models, params, build_training_sources(), use_test)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
