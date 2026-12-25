from collections.abc import Iterable, Mapping
from datetime import datetime

import pandas as pd

from aare.constants import TIME
from aare.data_source import DataSource, Period
from aare.field_request import FieldRequest
from aare.pd_utils import join_many
from aare_train.features.base.feature import Feature
from aare_train.preparation import resample


def required_sources(features: Iterable[Feature]) -> set[str]:
    """Get the names of all logical sources that are needed to make the features."""
    return {inp.source for feature in features for inp in feature.inputs}


def assert_sources_wired(required: Iterable[str], sources: Mapping[str, DataSource]):
    """Raise if a required logical source is not wired to a concrete one. Can't detect a wrongly wired source."""
    missing = set(required) - set(sources)
    if missing:
        raise ValueError(
            f"Missing logical source(s) {', '.join(sorted(missing))}; only got {', '.join(sorted(sources)) or 'none'}"
        )


def fetch_inputs(
    features: Iterable[Feature],
    sources: Mapping[str, DataSource],
    period: Period | Mapping[str, Period],
    as_of: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Fetch the inputs of all features with a single query per logical source. Sources that aren't needed are not queried.
    The period can be specified per logical source. Returns a dataframe per logical source, see feature_frame.
    """
    fields_by_source: dict[str, list[FieldRequest]] = {}
    for inp in dict.fromkeys(inp for feature in features for inp in feature.inputs):
        fields_by_source.setdefault(inp.source, []).append(inp.field)

    assert_sources_wired(fields_by_source, sources)

    return {
        name: sources[name].query(period[name] if isinstance(period, Mapping) else period, fields, as_of=as_of)
        for name, fields in fields_by_source.items()
    }


def feature_frame(feature: Feature, frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble the resampled dataframe with all the inputs of a feature from the result of fetch_inputs."""
    columns_by_source: dict[str, list[str]] = {}
    for inp in feature.inputs:
        columns_by_source.setdefault(inp.source, []).append(inp.field.name)

    parts = [frames[source][[TIME, *columns]] for source, columns in columns_by_source.items()]

    return resample(join_many(*parts, on=TIME))
