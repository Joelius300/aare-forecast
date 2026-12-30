"""
Evaluate zero-shot Chronos-2 with different covariates and context lengths.

Missing values are masked instead of cut out, so all combinations are evaluated on exactly the same forecasts. They are
probabilistic, the point metrics are those of the median.
"""

import argparse
import logging
from dataclasses import dataclass, field

import pandas as pd
import torch
from darts import TimeSeries
from darts.utils.likelihood_models.torch import QuantileRegression

from aare_train.evaluation.evaluation import evaluate_model, filter_months, store_results
from aare_train.evaluation.probabilistic import get_prob_metrics
from aare_train.features.registry import FEATURES
from aare_train.fetching.feature_set import FeatureSet
from aare_train.fetching.training_sources import build_training_sources
from aare_train.models.chronos2_trainer import DEFAULT_QUANTILES
from aare_train.params import read_params
from aare_train.paths import METRICS_FOLDER
from aare_train.wrappers.chronos2 import MaskedChronos2Model

logger = logging.getLogger(__name__)

# Every forecast has at least this many hours of context. Longer contexts use what's available up to their maximum,
# otherwise they'd be evaluated on fewer forecasts. Same as in the trainer, so fine-tuned models get the same forecasts.
MIN_CONTEXT = 168

PAST_FEATURES = ["flow_bern_meas"]
FUTURE_FEATURES = ["tt_bern", "ss_bern", "rr_bern", "rh_bern", "wind_bern", "flow_bern"]


@dataclass
class Covariates:
    """Names of the components (not features) to use."""

    past: list[str] = field(default_factory=list)
    future: list[str] = field(default_factory=list)


WIND = ["wind_x_bern", "wind_y_bern"]
FLOW = ["flow_bern_meas"]  # there is no flow forecast during inference, so it can only be a past covariate

COVARIATES = {
    "none": Covariates(),
    "tt": Covariates(future=["tt_bern"]),
    "tt-ss": Covariates(future=["tt_bern", "ss_bern"]),
    "tt-rr": Covariates(future=["tt_bern", "rr_bern"]),
    "tt-rh": Covariates(future=["tt_bern", "rh_bern"]),
    "tt-wind": Covariates(future=["tt_bern", *WIND]),
    "tt-flow": Covariates(past=FLOW, future=["tt_bern"]),
    "tt-ss-flow": Covariates(past=FLOW, future=["tt_bern", "ss_bern"]),
    "all": Covariates(past=FLOW, future=["tt_bern", "ss_bern", "rr_bern", "rh_bern", *WIND]),
    # upper bound with a perfect flow forecast, not possible during inference
    "tt-flowfc": Covariates(future=["tt_bern", "flow_bern"]),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate zero-shot Chronos-2 with covariates (on val data)")
    parser.add_argument("--covariates", nargs="+", choices=list(COVARIATES), default=list(COVARIATES))
    parser.add_argument("--context-lengths", nargs="+", type=int, default=[168, 512, 2048])
    parser.add_argument(
        "--weather-horizon",
        type=int,
        default=None,
        help="Mask future covariates after this many hours, e.g. 96 because Meteotest forecasts don't always reach further",
    )
    parser.add_argument(
        "--horizon", type=int, default=None, help="Forecast horizon, will take dvc param if not specified"
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Also store the full results of each combination like the other evaluations (CHRONOS2-<covs>-<context>)",
    )
    parser.add_argument("--test", dest="use_test", action="store_true", help="Use test data")
    return parser.parse_args()


def select(series: list[TimeSeries] | None, components: list[str]) -> list[TimeSeries] | None:
    return [s[components] for s in series] if series and components else None


def main():
    args = parse_args()
    if min(args.context_lengths) < MIN_CONTEXT:
        raise ValueError(f"Context lengths must be at least {MIN_CONTEXT}")

    params = read_params()
    general = params["general"]
    season = general["season_start"], general["season_end"]
    horizon = args.horizon or general["forecast_horizon"]

    fs = FeatureSet(
        FEATURES[general["target"]],
        past=FEATURES.get_many(PAST_FEATURES),
        future=FEATURES.get_many(FUTURE_FEATURES),
        sources=build_training_sources(),
        split_params=params["split"],
        keep_gaps=True,
    )
    targets, pc, fc = fs.get_test() if args.use_test else fs.get_val()

    torch.set_float32_matmul_precision("medium")

    suffix = f"-{horizon}h" if args.horizon else ""
    suffix += f"-weather{args.weather_horizon}h" if args.weather_horizon else ""
    suffix += "-test" if args.use_test else ""
    results = []
    for context in args.context_lengths:
        for name in args.covariates:
            covs = COVARIATES[name]
            model = MaskedChronos2Model(
                input_chunk_length=(MIN_CONTEXT, context),
                output_chunk_length=horizon,
                future_covariates_limit=args.weather_horizon,
                hub_model_name=params["chronos2"]["hub_model_name"],
                likelihood=QuantileRegression(list(DEFAULT_QUANTILES)),
                enable_finetuning=False,
                # keeps memory in check, every covariate is another series for the model
                batch_size=16 if context > 2048 else 64,
                pl_trainer_kwargs={"enable_progress_bar": False, "enable_model_summary": False},
            )
            metrics, samples, raw_metrics = evaluate_model(
                model,
                targets,
                horizon,
                params["validation"]["stride"],
                params["validation"]["min_lookback_hours"],
                past_cov=select(pc, covs.past),
                future_cov=select(fc, covs.future),
                tz=general["timezone"],
                month_filter=season,
                get_raw=True,
            )
            prob_metrics = get_prob_metrics(filter_months(raw_metrics, season))
            print(f"{name} @ {context}h: {metrics} / CRPS: {prob_metrics['crps']:.3f}", flush=True)
            results.append({"covariates": name, "context": context, **metrics.to_dict(), **prob_metrics})

            if args.store:
                store_results(f"CHRONOS2-{name}-{context}{suffix}", metrics, raw_metrics, samples, override=True)

    df = pd.DataFrame(results)
    df.to_csv(METRICS_FOLDER / f"CHRONOS2-covariates{suffix}.csv", index=False)
    for metric in ("mae", "rmse", "madpd", "crps", "coverage_80"):
        print(f"\n{metric.upper()}")
        print(df.pivot(index="covariates", columns="context", values=metric).loc[args.covariates].round(3).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    main()
