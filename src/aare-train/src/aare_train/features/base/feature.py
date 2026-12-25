from abc import ABC, abstractmethod
import pandas as pd
from darts import TimeSeries

from aare_train.params import read_params
from aare.data_source import FORECAST, MEASURED, Input
from aare.field_request import FieldRequest

SOURCE_SUFFIXES = {
    "fc": FORECAST,
    "meas": MEASURED,
}
"""Suffixes to read a feature from another logical source than its default, e.g. tt_bern_fc."""


class Feature(ABC):
    """
    A feature is a transformation of 1 or more fields from a source like InfluxDB or an external source.
    Most features are just a single field from influx, see SingleFieldFeature for that.
    Features handle cleanup and preparation of the relevant data.
    Features will be registered with a good string name so they can be used easily for hyperparameter tuning and
    testing out different models with different inputs easily.

    Example:
        feature_set:
        - temp_bern
        - tt_bern
        - tt_bern_log
        - tt_bern_cube
    """

    DEFAULT_SOURCE: str = MEASURED
    """The logical source this feature is read from, unless another one is explicitly requested."""

    def __init__(self, name: str, inputs: Input | list[Input]):
        # name is kept generic since not all features are necessarily bound to a location.
        # however, most features will be [bound to a location] so their names should reflect that,
        # e.g. temp_bern and temp_thun should be different instances but the same class,
        # unless they require different cleanup etc. -> IDEA: use the same class but when looking for
        # cleanup params allow 'temp_bern' to override values of 'temp', then you don't need extra classes
        self._name = name
        self._inputs = inputs if isinstance(inputs, list) else [inputs]
        feature_params = read_params()["features"]

        self.base_params = feature_params.get(self.base_name(), {})
        """Params specified in the features section of params.yaml under the base_name of this feature (e.g. tt)"""
        plain_name = name
        for suffix in SOURCE_SUFFIXES:
            plain_name = plain_name.removesuffix(f"_{suffix}")
        self.params = self.base_params | feature_params.get(plain_name, {}) | feature_params.get(name, {})
        """Params specified in the features section of params.yaml under the actual of this feature (e.g. tt_bern) combined with the base_params. tt_bern_fc inherits from tt_bern."""

    @classmethod
    def base_name(cls) -> str:
        """
        The base name of this feature without location identifier or similar.
        Tries to read the 'NAME' constant on the subclass. Allowed: [a-z0-9] (no underscore!)
        """
        name = getattr(cls, "NAME", None)
        if not name:
            raise ValueError(f"The feature '{cls}' does not specify a 'NAME' constant (or override base_name).")

        assert isinstance(name, str), "name isn't a string"
        if not name.isascii() or not name.isalnum() or not name.islower():
            # FYI guard is ignored when base_name is overridden
            raise ValueError(f"Base name of a feature must be non-empty, lowercase & ASCII alphanumeric. Got: {name}")

        return name

    @classmethod
    def loc_name(cls, loc: str | int, source: str | None = None):
        """
        Return the base name together with a location, since this is often how you want to identify.
        Includes a suffix for the logical source if it's not the default one.
        """
        return cls.base_name() + f"_{loc}" + cls.source_suffix(source)

    @classmethod
    def source_suffix(cls, source: str | None) -> str:
        """The suffix (including underscore) for a logical source, empty for the default source."""
        if source is None or source == cls.DEFAULT_SOURCE:
            return ""

        return "_" + next(suffix for suffix, name in SOURCE_SUFFIXES.items() if name == source)

    @classmethod
    def input(cls, field: FieldRequest, source: str | None = None) -> Input:
        """Create an input from the specified logical source, or the default source of this feature."""
        return Input(field, source or cls.DEFAULT_SOURCE)

    @property
    def name(self) -> str:
        """The name for this feature. Allowed: [a-z0-9_] but note that _ carries special meaning!"""
        return self._name

    @property
    def inputs(self) -> list[Input]:
        """The fields required to construct the feature and which logical source they must be fetched from."""
        return self._inputs

    @abstractmethod
    def cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean up the raw data needed for the feature. Includes imputation.
        Must not manipulate the original input df. The input df may contain more
        columns than needed. The output df must have the needed columns, but doesn't
        have to have the same columns as the input. The frequency / number of rows must
        not be changed in this transformation.
        """
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> TimeSeries:
        """
        Transform the original, cleaned data into the feature TimeSeries.
        Functional transformations like taking the root should be done here.
        """
        pass

    def make(self, df: pd.DataFrame) -> TimeSeries:
        """Makes the feature by first calling cleanup, then transform."""
        return self.transform(self.cleanup(df))
