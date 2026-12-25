from abc import ABC, abstractmethod

import pandas as pd


class ExternalSource(ABC):
    @abstractmethod
    async def fetch(self) -> pd.DataFrame:
        """Fetch the data into a semi-raw format suitable for storage."""
        pass
