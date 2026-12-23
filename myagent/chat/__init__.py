"""固定流程论文问答基线。"""

from __future__ import annotations

from . import pipeline as _pipeline


def __getattr__(name: str) -> object:
    return getattr(_pipeline, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_pipeline)))
