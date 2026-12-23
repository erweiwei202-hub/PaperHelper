"""论文检索、重排与原文回查。"""

from __future__ import annotations

from . import base as _base


def __getattr__(name: str) -> object:
    if name == "StrategyRetriever":
        from .strategy import StrategyRetriever

        return StrategyRetriever
    return getattr(_base, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_base)) | {"StrategyRetriever"})
