import logging
from collections.abc import Sequence
from typing import Any, ClassVar, override

import httpx
import numpy as np
import pandas as pd

from oraku_forecast.external_sources.external_source import ExternalSource

logger = logging.getLogger(__name__)


class MeteoTestSource(ExternalSource):
    """Fetch forecasts from Meteotest (internal Meteotest service)"""

    # see METEOTEST_LOCATIONS for the mapping to our internal names
    SUPPORTED_LOCATIONS: ClassVar[set[str]] = {
        "AARAU",
        "BERN",
        "BRIENZ",
        "BRUGG",
        "BIEL",
        "OLTEN",
        "RINGGENBERG",
        "SOLOTHURN",
        "THUN",
        "BIELERSEE",
    }

    def __init__(self, url: str, locations: Sequence[str]):
        self.url: str = url
        self.locations: Sequence[str] = locations

        invalid_locs = set(locations) - self.SUPPORTED_LOCATIONS
        if invalid_locs:
            raise ValueError("Passed unknown/unsupported locations: " + ", ".join(invalid_locs))

    @override
    async def fetch(self) -> pd.DataFrame:
        async with httpx.AsyncClient() as client:
            r = await client.get(self.url)
            r.raise_for_status()

        body = r.json()
        mos = body["payload"]["mos"]

        dfs: list[pd.DataFrame] = []
        for loc in self.locations:
            if loc not in mos:
                logger.warning(f"Attempted to get MeteoTest location '{loc}', but it was not in the response!")
                continue

            df = self._to_df(mos[loc])
            df["location"] = loc
            dfs.append(df)

        df = pd.concat(dfs, axis="index", ignore_index=True)

        return df

    @staticmethod
    def _to_df(data: dict[str, Any]):
        df = pd.DataFrame.from_dict(data, orient="index", dtype=np.float32)
        # timestamps from meteotest are naive but should be interpreted as UTC
        df.index = pd.to_datetime(df.index).tz_localize("UTC")
        df = df.reset_index(names="time")

        return df
