"""Part II biologically grounded splicing and isoform forecasting package (M07-M10).

Uses PEP 562 lazy submodule loading so importing any individual `read2iso.forecast`
submodule during M07-M09 task execution never eagerly imports unimplemented sibling
submodules.
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["baselines", "cellstate", "evaluate", "features", "fiveday", "layerb", "model"]


def __getattr__(name: str) -> ModuleType:
    """Lazily import `read2iso.forecast` submodules on attribute access."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
