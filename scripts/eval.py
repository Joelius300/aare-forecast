import argparse
import logging
from dataclasses import dataclass
from datetime import datetime

from darts.models.forecasting.forecasting_model import GlobalForecastingModel

from aare_train.compat.types import DataTransformers
from aare_train.evaluation.evaluation import evaluate_model, filter_months, store_results
from aare_train.evaluation.probabilistic import get_prob_metrics, get_quantile_columns
from aare_train.features.registry import FEATURES
from aare_train.fetching.feature_identifiers import FeatureIdentifiers, features_by_location
from aare_train.fetching.feature_set import FeatureSet
from aare_train.fetching.training_sources import build_training_sources
from aare_train.params import read_params
from aare_train.storage.model import load_model
from aare_train.wrappers.chronos2 import supports_missing_values

logger = logging.getLogger(__name__)

MODEL_NAME_SEP = "-"
NOW_SUFFIX = "__NOW__"

params = read_params(ensure_dvc=True)


@dataclass
class EvalArgs:
    model_name: str
    model_version: str | None
    stride: int
    horizon: int
    store: bool
    override: bool
    suffix: str
    use_test: bool
    # todo start and end times, can/should be used to see how much worse the model is when using weather forecasts
    #  instead of true measurement data.
    min_lookback_hours: int
    season: tuple[int, int]
    tz: str
    forecast_archive: str | None
    as_of: datetime | None
    locations: list[str] | None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a model (on val data unless specified otherwise)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
      uv run scripts/eval.py nowcasting_temp-dev

      uv run scripts/eval.py nowcasting_temp-1.3 --stride 1 --test

      # how well does a model that was only trained on bern work for thun?
      uv run scripts/eval.py CHRONOS2-dev --locations thun
""",
    )

    parser.add_argument(
        "model",
        help="Model including name and version, e.g. nowcasting_temp-dev",
    )
    parser.add_argument(
        "--locations",
        nargs="+",
        default=None,
        help="Locations to evaluate, will take the ones the model was trained on if not specified. The results are stored "
        + "per location (e.g. LR-dev-bern). Only for models with location-independent features.",
    )
    parser.add_argument(
        "--stride",
        help="Evaluation stride, will take dvc param if not specified",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--horizon",
        help="Forecast horizon, will take dvc param if not specified",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--no-store",
        dest="store",
        default=True,
        action="store_false",
        help="Don't store results to disk",
    )
    parser.add_argument(
        "--override",
        dest="override",
        default=False,
        action="store_true",
        help="Override files even if version is not dev",
    )
    parser.add_argument(
        "--suffix",
        nargs="?",
        const=NOW_SUFFIX,  # value when flag is present but no argument
        default=None,  # when flag is not present at all
        help="Optional suffix for stored results. If flag is provided without value, the current time is used.",
    )
    parser.add_argument(
        "--test",
        dest="use_test",
        default=False,
        action="store_true",
        help="Use test data as specified in dvc params. Implies --suffix test.",
    )

    parser.add_argument(
        "--forecast-archive",
        default=None,
        help="Parquet file with archived Meteotest forecasts, needed for pure forecast features (e.g. tt_bern_fc)",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        type=datetime.fromisoformat,
        help="Only use data that was available at this time. Interpreted as local time if no timezone is specified.",
    )

    args = parser.parse_args()
    name, version = (
        args.model.split(MODEL_NAME_SEP, maxsplit=1) if (MODEL_NAME_SEP in args.model) else (args.model, None)
    )

    if args.stride is None:
        args.stride = params["validation"]["stride"]

    if args.horizon is None:
        args.horizon = params["general"]["forecast_horizon"]

    min_lookback_hours = params["validation"]["min_lookback_hours"]
    season = params["general"]["season_start"], params["general"]["season_end"]
    tz = params["general"]["timezone"]
    # todo: add from/to resp. period

    if args.use_test:
        if args.suffix is None or args.suffix == NOW_SUFFIX:
            args.suffix = "test"
        else:
            raise ValueError("You may not provide a suffix when doing test eval.")

    suffix = args.suffix if args.suffix != NOW_SUFFIX else datetime.now().strftime("%Y%m%dT%H%M%S")

    return EvalArgs(
        name,
        version,
        args.stride,
        args.horizon,
        args.store,
        args.override,
        suffix,
        args.use_test,
        min_lookback_hours,
        season,
        tz,
        args.forecast_archive,
        args.as_of.astimezone() if args.as_of else None,
        args.locations,
    )


def evaluate_location(
    args: EvalArgs,
    name: str,
    features: FeatureIdentifiers,
    model: GlobalForecastingModel,
    scalers: DataTransformers | None,
):
    fs = FeatureSet(
        FEATURES.get_many(features["targets"]),
        past=FEATURES.get_many(features.get("past")),
        future=FEATURES.get_many(features.get("future")),
        sources=build_training_sources(args.forecast_archive),
        as_of=args.as_of,
        split_params=params["split"],  # todo remove, see below
        keep_gaps=supports_missing_values(model),
    )

    # todo: always use from/to, potentially populated from the split_params, but always use get()
    if args.use_test:
        targets, pc, fc = fs.get_test()
    else:
        targets, pc, fc = fs.get_val()

    metrics, samples, raw_metrics = evaluate_model(
        model,
        targets,
        args.horizon,
        args.stride,
        args.min_lookback_hours,
        past_cov=pc,
        future_cov=fc,
        tz=args.tz,
        month_filter=args.season,
        data_transformers=scalers,
        get_raw=True,
    )

    test_data_disclaimer = " (ON TEST DATA)" if args.use_test else ""
    print(f"Evaluation of {name}{test_data_disclaimer}:")
    print(metrics)  # could also use fancy tools to make a table etc. but eh
    if get_quantile_columns(raw_metrics):
        prob_metrics = get_prob_metrics(filter_months(raw_metrics, args.season))
        print(" / ".join(f"{name}: {value:.3f}" for name, value in prob_metrics.items()))

    if not args.store:
        return

    if args.suffix:
        name += f"-{args.suffix}"

    store_results(name, metrics, raw_metrics, samples, override=args.override or args.model_version == "dev")


def main():
    args = parse_args()
    meta, model, scalers = load_model(name=args.model_name, version=args.model_version)
    if args.locations and not meta.get("locations"):
        raise ValueError("The features of this model contain their location, so it can't be evaluated on other ones")

    name = (args.model_name + MODEL_NAME_SEP + args.model_version) if args.model_version else args.model_name
    for location, features in features_by_location(meta["features"], args.locations or meta.get("locations")).items():
        name_full = f"{name}-{location}" if location else name
        evaluate_location(args, name_full, features, model, scalers)


if __name__ == "__main__":
    main()
