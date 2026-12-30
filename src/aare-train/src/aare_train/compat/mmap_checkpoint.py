import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import torch


@contextmanager
def mmap_checkpoints() -> Generator[None]:
    """
    Memory-map local torch checkpoints that are loaded inside this context, instead of reading them into memory.

    Lightning keeps the entire checkpoint in memory while it creates the module and copies the weights to it, so they
    are in there twice. The kernel can evict mapped pages if memory gets tight, but not those of a regular read. Torch
    can only map paths, but Lightning opens the file by itself and doesn't expose the option, so torch.load is patched.

    This was implemented and tested by Claude. Loading the ~500 MB Chronos 2 checkpoint with this doesn't duplicate
    the required memory resp. it still kind of is there, but it's reclaimable so on a tight memory budget, it will not OOM.
    It feels a bit hacky, especially using unittest.mock for this, but it works and the implementation is simple and readable.
    """
    original_load = torch.load

    def load(f: Any, *args: Any, **kwargs: Any) -> Any:
        path = getattr(f, "name", None)  # only open files have it, paths as strings are passed through
        # the legacy format isn't a zip and can't be mapped
        if hasattr(f, "read") and isinstance(path, str) and zipfile.is_zipfile(path):
            return original_load(path, *args, **{**kwargs, "mmap": True})
        return original_load(f, *args, **kwargs)

    with patch.object(torch, "load", load):
        yield
