from importlib.metadata import PackageNotFoundError, version

try:
    # cannot derive distribution name from import name (__package__) unfortunately
    __version__ = version("aare-oraku-influx2pg")
except PackageNotFoundError:
    __version__ = "0.0.0"
