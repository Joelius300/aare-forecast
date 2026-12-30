from collections.abc import Sequence
from typing import NotRequired, TypedDict

from aare_train.features.registry import FEATURES, MASKED


class FeatureIdentifiers(TypedDict):
    targets: Sequence[str]
    future: NotRequired[Sequence[str]]
    past: NotRequired[Sequence[str]]


def all_feature_names(features: FeatureIdentifiers) -> list[str]:
    return [*features["targets"], *(features.get("past") or []), *(features.get("future") or [])]


def localize_features(features: FeatureIdentifiers, location: str) -> FeatureIdentifiers:
    """Add the location to location-independent features (temp, tt, temp_upstream), see FeatureRegistry.localize."""

    def _localize(names: Sequence[str] | None) -> list[str]:
        return [FEATURES.localize(name, location) for name in names or []]

    localized: FeatureIdentifiers = {
        "targets": _localize(features["targets"]),
        "past": _localize(features.get("past")),
        "future": _localize(features.get("future")),
    }
    if any(is_masked(name) for name in localized["targets"]):
        raise ValueError(f"Cannot forecast {features['targets']} for '{location}', there is no upstream location")

    return localized


def is_masked(name: str) -> bool:
    """Whether the feature only consists of missing values, e.g. because there is no upstream location."""
    return name.endswith(f"_{MASKED}")


def features_by_location(
    features: FeatureIdentifiers, locations: Sequence[str] | None
) -> dict[str | None, FeatureIdentifiers]:
    """
    Get the features for every location. If there are no locations, the features already contain their location
    (temp_bern) and are returned as is, with None as location.
    """
    if not locations:
        return {None: features}

    return {loc: localize_features(features, loc) for loc in locations}
