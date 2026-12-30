from datetime import timedelta

from oraku_api.latest_cache import LatestCache
from oraku_api.oraku_settings import OrakuSettings
from oraku_api.variables import VARIABLES_INTERNAL

CachesType = dict[tuple[str, str], LatestCache]
"""Cache by (internal) variable and city."""


# the server side cache is only for the default request of every city, so default horizon and no or very recent 'from'
def init_latest_caches(settings: OrakuSettings) -> CachesType:
    # maybe integrating more tightly into fetching process like a wrapper makes sense so that for example the health
    # endpoint can easily update all caches and return a status without manually calling fetch_forecast for each.
    # also, this would directly support setting different caching policies for different variable and cities if needed.
    return {
        (var, city): LatestCache(
            timedelta(seconds=settings.expected_interval_sec), timedelta(seconds=settings.cache_tolerance_sec)
        )
        for var in VARIABLES_INTERNAL
        for city in settings.available_cities
    }
