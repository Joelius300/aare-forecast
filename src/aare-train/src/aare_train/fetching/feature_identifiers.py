from collections.abc import Sequence
from typing import TypedDict, NotRequired


class FeatureIdentifiers(TypedDict):
    targets: Sequence[str]
    future: NotRequired[Sequence[str]]
    past: NotRequired[Sequence[str]]


def all_feature_names(features: FeatureIdentifiers) -> list[str]:
    return [*features["targets"], *(features.get("past") or []), *(features.get("future") or [])]
