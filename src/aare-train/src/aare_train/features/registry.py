import re
from collections.abc import Callable, Sequence
from typing import Any, cast, overload

import numpy as np
from darts.dataprocessing.transformers import Mapper

from aare.locations import LOC_ALIAS, get_upstream
from aare_train.features.air_temp import AirTemp
from aare_train.features.base.feature import SOURCE_SUFFIXES, Feature
from aare_train.features.base.transformed_feature import MapperFuncType, TransformedFeature
from aare_train.features.flow import Flow
from aare_train.features.rainfall import Rainfall
from aare_train.features.relative_humidity import RelativeHumidity
from aare_train.features.sunshine import Sunshine
from aare_train.features.water_temp import WaterTemp
from aare_train.features.wind import Wind


def _get_ma_transform(n: str) -> MapperFuncType:
    return lambda ts: ts.window_transform(
        {
            "function": "mean",
            "mode": "rolling",
            "window": int(n),
            "center": False,
        },
        keep_names=True,
    )


UPSTREAM = "upstream"
"""Used instead of a location to refer to the next location upstream, see FeatureRegistry.localize."""
MASKED = "masked"
"""Suffix for a feature that only consists of missing values."""


class FeatureRegistry:
    """
    Stateless feature registry to create feature instances by name (including suffixes).
    Use like a dict with [] or call get_many(...).

    Without a source suffix, features consist of measurements for the past and forecasts for the future (tt_bern).
    To use only forecasts (fc) or only measurements (meas), add a suffix after the location (tt_bern_fc, tt_bern_meas_log).

    To use the same features for different locations, leave out the location and use localize (tt, tt_fc_log, temp_upstream).
    """

    def __init__(self, additional_features: list[type[Feature]] | None = None):
        self._supported_features: list[type[Feature]] = [
            WaterTemp,
            Flow,
            AirTemp,
            Sunshine,
            Rainfall,
            RelativeHumidity,
            Wind,
        ]

        if additional_features:
            self._supported_features.extend(additional_features)

        self._supported_locations = {loc.lower() for loc in LOC_ALIAS}
        self._feature_lookup = {cls.base_name(): cls for cls in self._supported_features}

        self._simple_transformers: dict[str, MapperFuncType] = {
            "sq": lambda ts: ts**2,
            "cube": lambda ts: ts**3,
            # note: signed sqrt = sign(x) * sqrt(abs(x))
            "sqrt": Mapper(lambda x: np.sign(x) * abs(x) ** 0.5),
            "log": Mapper(lambda x: np.sign(x) * np.log(np.abs(x) + 1)),
            "diff": lambda ts: ts.diff(),
            "abs": lambda ts: abs(ts),
            "neg": lambda ts: -ts,
            MASKED: lambda ts: ts * np.nan,
        }

        self._regex_transformers: dict[str, Callable[[Any], MapperFuncType]] = {
            r"^ma(\d+)$": _get_ma_transform,
        }

    def _get_regex_transformer(self, split: str) -> MapperFuncType | None:
        for pattern, factory in self._regex_transformers.items():
            search = re.search(pattern, split)
            if search:
                return factory(*search.groups())

        return None

    def localize(self, specifier: str, location: str) -> str:
        """
        Add the location to a location-independent feature: tt -> tt_bern, tt_fc_log -> tt_bern_fc_log.

        Features can also be from the next location upstream: temp_upstream -> temp_thun (for bern). If there is none,
        it's a feature with the same components but only missing values: temp_upstream -> temp_thun_masked (for thun).
        """
        base, *suffixes = specifier.split("_")
        if location not in self._supported_locations:
            raise ValueError(f"Unknown location '{location}'")
        if used := self._supported_locations.intersection(suffixes):
            raise ValueError(f"'{specifier}' is not location-independent, it already contains '{used.pop()}'")

        if suffixes and suffixes[0] == UPSTREAM:
            suffixes = suffixes[1:]
            if upstream := get_upstream(location):
                location = upstream
            else:
                suffixes.append(MASKED)  # masked is one of the simple transformers that simply blanks out everything

        return "_".join([base, location, *suffixes])

    def create_feature(self, specifier: str):
        splits = specifier.split("_")

        transformers: list[tuple[str, MapperFuncType]] = []
        location: str | None = None
        source: str | None = None
        base_feature_name: str | None = None
        for split in reversed(splits):
            if split in self._simple_transformers:
                transformers.append((split, self._simple_transformers[split]))
            elif transformer := self._get_regex_transformer(split):
                transformers.append((split, transformer))
            elif split in SOURCE_SUFFIXES:
                if source:
                    raise ValueError(f"Duplicate source suffix found in '{specifier}'")
                source = SOURCE_SUFFIXES[split]
            elif split in self._supported_locations:
                if location:
                    raise ValueError(
                        f"Duplicate location found: '{split}', but already found '{location}' in '{specifier}'"
                    )
                location = split
            elif split in self._feature_lookup:
                if base_feature_name:
                    raise ValueError(
                        f"Duplicate base feature found: '{split}', but already found '{base_feature_name}' in '{specifier}'"
                    )

                base_feature_name = split
            else:
                raise ValueError(
                    f"Could not determine what the part '{split}' is in '{specifier}' "
                    f"(not transformer, source, location or base feature)"
                )

        if not base_feature_name:
            raise ValueError(f"Missing base feature in '{specifier}'")
        if not location:
            raise ValueError(f"Missing location in '{specifier}'")

        feature_cls = self._feature_lookup[base_feature_name]
        # all classes in this dict can be created with just a location
        feature_maker = cast(Callable[..., Feature], feature_cls)
        feature = feature_maker(location, source) if source else feature_maker(location)  # if not, it will raise here
        for name, transformer in reversed(transformers):
            feature = TransformedFeature(feature, f"_{name}", transformer)

        # otherwise the same feature could be used under multiple names, e.g. tt_bern_log_fc and tt_bern_fc_log
        if source and feature.name != specifier:
            raise ValueError(f"Invalid use of a source suffix in '{specifier}', did you mean '{feature.name}'?")

        return feature

    def _get_item(self, item: str):
        assert isinstance(item, str), "item is not a str"
        return self.create_feature(item)

    def __getitem__(self, item: str):
        return self._get_item(item)

    @overload
    def get_many(self, feature_keys: None) -> None:
        pass

    @overload
    def get_many(self, feature_keys: Sequence[str]) -> list[TransformedFeature | Feature]:
        pass

    def get_many(self, feature_keys: Sequence[str] | None) -> list[TransformedFeature | Feature] | None:
        """Get a list of features. Equiv to [reg[f] for f in features] but handles None -> None"""
        if not feature_keys:
            return None

        # don't overload getitem because then it's typed as returning a union and that's annoying
        return [self._get_item(key) for key in feature_keys]


FEATURES = FeatureRegistry()
"""FeatureRegistry singleton for convenience as that's the way it's been used when it was just a dict."""
